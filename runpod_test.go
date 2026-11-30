package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func newTestRunPodProvider(t *testing.T, handler http.HandlerFunc) (*runPodProvider, *httptest.Server) {
	t.Helper()
	origDir, origCredentials := snapshotCredentials()
	t.Cleanup(func() { restoreCredentials(origDir, origCredentials) })
	restoreCredentials(t.TempDir(), map[string]string{providerRunPod: "rp-test-key"})

	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	p := &runPodProvider{
		baseURL:      server.URL,
		proxyPattern: server.URL + "/proxy/%s/%d",
		do:           testHTTPDo,
	}
	return p, server
}

func TestRunPodNoHTTPWithoutCredential(t *testing.T) {
	var hits atomic.Int32
	p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	})
	restoreCredentials(t.TempDir(), map[string]string{})

	const want = "RunPod API key not configured"
	check := func(name string, err error) {
		t.Helper()
		if err == nil || err.Error() != want {
			t.Errorf("%s err=%v want %q", name, err, want)
		}
	}

	_, err := p.status("", []*Model{{ID: "m1", DeployID: "pod-1"}})
	check("status", err)
	_, err = p.create("", &Model{ID: "m1", HFRepo: "O/M", DiskGB: 100}, "1xNVIDIA B300 SXM6 AC")
	check("create", err)
	check("start", p.start("", &Model{ID: "m1"}, &deployment{ID: "pod-1"}))
	check("stop persistent", p.stop("", &Model{ID: "m1"}, &deployment{ID: "pod-1"}))
	check("stop volume", p.stop("", &Model{ID: "m1", Volume: "vol-1"}, &deployment{ID: "pod-1"}))
	check("remove", p.remove("", &Model{ID: "m1"}, "pod-1"))
	_, err = p.gpus("", nil, true)
	check("gpus", err)

	if hits.Load() != 0 {
		t.Fatalf("made %d HTTP calls without credential", hits.Load())
	}
}

func TestRunPodCreate(t *testing.T) {
	allowedTopKeys := map[string]bool{
		"name": true, "image": true, "entrypoint": true, "cmd": true,
		"disk": true, "ports": true, "env": true, "cloud": true,
		"dataCenterIds": true, "gpu": true, "mounts": true,
	}
	allowedGPUKeys := map[string]bool{"id": true, "count": true, "minCudaVersion": true}
	allowedMountKeys := map[string]bool{"persistent": true, "network": true}

	cases := []struct {
		name              string
		model             *Model
		gpu               string
		wantImage         string
		wantEntrypoint    []string
		wantCmdPrefix     []string
		wantDisk          int
		wantCacheDir      string
		wantDataCenters   []string
		wantPersistentGB  int
		wantVolumeID      string
		wantVolumeLookups int
	}{
		{
			name: "persistent disk with vllm",
			model: &Model{
				ID:          "red-snow",
				Provider:    providerRunPod,
				Runtime:     runtimeVLLM,
				HFRepo:      "Owner/Model",
				Context:     131072,
				DiskGB:      300,
				DeployName:  "red-snow-abc",
				EndpointKey: "ep-secret-vllm",
				ExtraArgs:   []string{"--tokenizer-mode", "auto"},
			},
			gpu:              "2xNVIDIA B200",
			wantImage:        defaultVLLMImage,
			wantEntrypoint:   []string{"vllm", "serve"},
			wantCmdPrefix:    []string{"Owner/Model", "--tensor-parallel-size", "2"},
			wantDisk:         runPodContainerDiskGB,
			wantCacheDir:     "/workspace/.cache/huggingface",
			wantPersistentGB: 300,
		},
		{
			name: "persistent disk clamps below RunPod 10 GB minimum",
			model: &Model{
				ID:          "tiny",
				Provider:    providerRunPod,
				Runtime:     runtimeVLLM,
				HFRepo:      "Owner/Tiny",
				Context:     8192,
				DiskGB:      5,
				DeployName:  "tiny-abc",
				EndpointKey: "ep-secret-tiny",
			},
			gpu:              "1xNVIDIA B300 SXM6 AC",
			wantImage:        defaultVLLMImage,
			wantEntrypoint:   []string{"vllm", "serve"},
			wantCmdPrefix:    []string{"Owner/Tiny", "--tensor-parallel-size", "1"},
			wantDisk:         runPodContainerDiskGB,
			wantCacheDir:     "/workspace/.cache/huggingface",
			wantPersistentGB: 10,
		},
		{
			name: "network volume with sglang",
			model: &Model{
				ID:          "red-snow",
				Provider:    providerRunPod,
				Runtime:     runtimeSGLang,
				HFRepo:      "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop",
				Context:     1048576,
				DiskGB:      80,
				Volume:      "vol-eu1",
				DeployName:  "red-snow-nv",
				EndpointKey: "ep-secret-sglang",
				ExtraArgs:   []string{"--disable-cuda-graph"},
			},
			gpu:               "1xNVIDIA B300 SXM6 AC",
			wantImage:         defaultSGLangImage,
			wantEntrypoint:    []string{"python3", "-m", "sglang.launch_server"},
			wantCmdPrefix:     []string{"--model-path", "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop", "--tp-size", "1"},
			wantDisk:          80,
			wantCacheDir:      "/runpod-volume/.cache/huggingface",
			wantDataCenters:   []string{"EU-NL-1"},
			wantVolumeID:      "vol-eu1",
			wantVolumeLookups: 1,
		},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			var (
				mu             sync.Mutex
				volumeLookups  int
				gotMethod      string
				gotPath        string
				gotAuth        string
				gotContentType string
				gotBody        map[string]any
			)
			p, server := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "Bearer rp-test-key" {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				switch {
				case r.Method == "GET" && r.URL.Path == "/network-volumes/vol-eu1":
					mu.Lock()
					volumeLookups++
					mu.Unlock()
					_ = json.NewEncoder(w).Encode(map[string]any{
						"id":         "vol-eu1",
						"name":       "weights",
						"size":       300,
						"dataCenter": "EU-NL-1",
						"type":       "STANDARD",
					})
				case r.Method == "POST" && r.URL.Path == "/pods":
					var body map[string]any
					if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
						t.Errorf("decode create body: %v", err)
					}
					mu.Lock()
					gotMethod, gotPath = r.Method, r.URL.Path
					gotAuth, gotContentType = r.Header.Get("Authorization"), r.Header.Get("Content-Type")
					gotBody = body
					mu.Unlock()

					gpuObj := body["gpu"].(map[string]any)
					w.WriteHeader(http.StatusCreated)
					_ = json.NewEncoder(w).Encode(map[string]any{
						"id":        "pod-created-1",
						"name":      body["name"],
						"status":    "PROVISIONING",
						"gpu":       map[string]any{"id": gpuObj["id"], "count": gpuObj["count"]},
						"createdAt": "2026-11-30T12:00:00Z",
						"startedAt": nil,
					})
				default:
					t.Errorf("unexpected request %s %s", r.Method, r.URL.String())
					w.WriteHeader(http.StatusNotFound)
				}
			})

			dep, err := p.create("", testCase.model, testCase.gpu)
			if err != nil {
				t.Fatalf("create: %v", err)
			}
			if gotMethod != "POST" || gotPath != "/pods" || gotAuth != "Bearer rp-test-key" || gotContentType != "application/json" {
				t.Fatalf("request=(%s %s auth=%q content-type=%q)", gotMethod, gotPath, gotAuth, gotContentType)
			}
			if volumeLookups != testCase.wantVolumeLookups {
				t.Errorf("volumeLookups=%d want %d", volumeLookups, testCase.wantVolumeLookups)
			}

			for k := range gotBody {
				if !allowedTopKeys[k] {
					t.Errorf("unexpected top-level key %q (RunPod v2 rejects unknown fields with 422)", k)
				}
			}
			if _, hasArgs := gotBody["args"]; hasArgs {
				t.Error("create must not send raw args alongside entrypoint/cmd")
			}

			if gotBody["name"] != testCase.model.DeployName || gotBody["image"] != testCase.wantImage || gotBody["cloud"] != "SECURE" {
				t.Errorf("core fields wrong: name=%v image=%v cloud=%v", gotBody["name"], gotBody["image"], gotBody["cloud"])
			}
			if int(gotBody["disk"].(float64)) != testCase.wantDisk {
				t.Errorf("disk=%v want %d", gotBody["disk"], testCase.wantDisk)
			}
			if ports := toStrings(gotBody["ports"]); !slices.Equal(ports, []string{"8000/http"}) {
				t.Errorf("ports=%v want [8000/http]", ports)
			}

			if entrypoint := toStrings(gotBody["entrypoint"]); !slices.Equal(entrypoint, testCase.wantEntrypoint) {
				t.Errorf("entrypoint=%v want %v", entrypoint, testCase.wantEntrypoint)
			}
			cmd := toStrings(gotBody["cmd"])
			if len(cmd) < len(testCase.wantCmdPrefix) || !slices.Equal(cmd[:len(testCase.wantCmdPrefix)], testCase.wantCmdPrefix) {
				t.Errorf("cmd=%v want prefix %v", cmd, testCase.wantCmdPrefix)
			}
			if !slices.Contains(cmd, "--api-key") || !slices.Contains(cmd, testCase.model.EndpointKey) {
				t.Errorf("cmd missing endpoint api-key: %v", cmd)
			}

			env := gotBody["env"].(map[string]any)
			if env["HF_HOME"] != testCase.wantCacheDir {
				t.Errorf("HF_HOME=%v want %q", env["HF_HOME"], testCase.wantCacheDir)
			}

			gpuObj := gotBody["gpu"].(map[string]any)
			for k := range gpuObj {
				if !allowedGPUKeys[k] {
					t.Errorf("unexpected gpu key %q", k)
				}
			}
			wantGPUID, wantCount, _ := parseGPU(testCase.gpu)
			if gpuObj["id"] != wantGPUID || int(gpuObj["count"].(float64)) != wantCount || gpuObj["minCudaVersion"] != "13.0" {
				t.Errorf("gpu=%+v want id=%q count=%d minCudaVersion=13.0", gpuObj, wantGPUID, wantCount)
			}

			mounts := gotBody["mounts"].(map[string]any)
			for k := range mounts {
				if !allowedMountKeys[k] {
					t.Errorf("unexpected mounts key %q", k)
				}
			}
			if testCase.wantVolumeID != "" {
				if _, hasPersistent := mounts["persistent"]; hasPersistent {
					t.Error("network volume pod must not set mounts.persistent")
				}
				network := mounts["network"].([]any)
				if len(network) != 1 {
					t.Fatalf("mounts.network=%v want 1 entry", network)
				}
				mount := network[0].(map[string]any)
				if mount["volumeId"] != testCase.wantVolumeID || mount["path"] != "/runpod-volume" || len(mount) != 2 {
					t.Errorf("network mount=%+v", mount)
				}
				if dataCenters := toStrings(gotBody["dataCenterIds"]); !slices.Equal(dataCenters, testCase.wantDataCenters) {
					t.Errorf("dataCenterIds=%v want %v", dataCenters, testCase.wantDataCenters)
				}
			} else {
				if _, hasNetwork := mounts["network"]; hasNetwork {
					t.Error("persistent pod must not set mounts.network")
				}
				if _, hasDataCenter := gotBody["dataCenterIds"]; hasDataCenter {
					t.Error("persistent pod must not pin dataCenterIds")
				}
				persistent := mounts["persistent"].(map[string]any)
				if int(persistent["size"].(float64)) != testCase.wantPersistentGB || persistent["path"] != "/workspace" || len(persistent) != 2 {
					t.Errorf("persistent mount=%+v want size=%d path=/workspace", persistent, testCase.wantPersistentGB)
				}
			}

			wantEndpoint := server.URL + "/proxy/pod-created-1/8000"
			if dep.ID != "pod-created-1" || dep.Name != testCase.model.DeployName || dep.Status != "deploying" || dep.Endpoint != wantEndpoint || dep.GPU != testCase.gpu {
				t.Errorf("dep=%+v want id=pod-created-1 status=deploying endpoint=%q gpu=%q", dep, wantEndpoint, testCase.gpu)
			}
		})
	}
}

func TestRunPodStatus(t *testing.T) {
	t.Run("status mapping and readiness probe", func(t *testing.T) {
		var (
			mu          sync.Mutex
			podResp     map[string]any
			podCode     = http.StatusOK
			readyCode   = http.StatusServiceUnavailable
			probeHits   int
			listHits    int
			lastAuthKey string
		)
		p, server := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			if strings.HasPrefix(r.URL.Path, "/proxy/") {
				mu.Lock()
				probeHits++
				lastAuthKey = r.Header.Get("Authorization")
				code := readyCode
				mu.Unlock()
				if r.URL.Path != "/proxy/pod-1/8000/v1/models" {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				w.WriteHeader(code)
				return
			}
			if r.Header.Get("Authorization") != "Bearer rp-test-key" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			switch r.URL.Path {
			case "/pods/pod-1":
				mu.Lock()
				code, resp := podCode, podResp
				mu.Unlock()
				w.WriteHeader(code)
				if code == http.StatusOK {
					_ = json.NewEncoder(w).Encode(resp)
				}
			case "/pods":
				mu.Lock()
				listHits++
				mu.Unlock()
				w.WriteHeader(http.StatusOK)
				_ = json.NewEncoder(w).Encode(map[string]any{"pods": []any{}, "pagination": map[string]any{"hasNextPage": false}})
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		})

		m := &Model{ID: "m1", DeployID: "pod-1", DeployName: "m1-abc", GPU: "1xNVIDIA B300 SXM6 AC", EndpointKey: "ep-tok-1"}
		unprovisioned := &Model{ID: "unprovisioned"}

		t.Run("unprovisioned model makes zero HTTP calls", func(t *testing.T) {
			deps, err := p.status("", []*Model{unprovisioned})
			if err != nil || len(deps) != 0 || listHits != 0 {
				t.Fatalf("unprovisioned status=(%v,%v) listHits=%d", deps, err, listHits)
			}
		})

		cases := []struct {
			name        string
			podStatus   string
			httpCode    int
			readyStatus int
			dropCache   bool
			wantStatus  string
			wantNil     bool
			wantFail    bool
			wantProbed  bool
		}{
			{"provisioning", "PROVISIONING", http.StatusOK, http.StatusOK, false, "deploying", false, false, false},
			{"starting", "STARTING", http.StatusOK, http.StatusOK, false, "deploying", false, false, false},
			{"running not ready", "RUNNING", http.StatusOK, http.StatusBadGateway, false, "initializing", false, false, true},
			{"running ready", "RUNNING", http.StatusOK, http.StatusOK, true, "running", false, false, true},
			{"exited", "EXITED", http.StatusOK, http.StatusOK, true, "stopped", false, false, false},
			{"running after exited re-probes", "RUNNING", http.StatusOK, http.StatusBadGateway, false, "initializing", false, false, true},
			{"error", "ERROR", http.StatusOK, http.StatusOK, false, "failed", false, true, false},
			{"terminated", "TERMINATED", http.StatusOK, http.StatusOK, false, "", true, false, false},
			{"404 gone", "", http.StatusNotFound, http.StatusOK, false, "", true, false, false},
		}

		for _, testCase := range cases {
			t.Run(testCase.name, func(t *testing.T) {
				if testCase.dropCache {
					p.ready.drop("pod-1")
				}
				mu.Lock()
				podCode = testCase.httpCode
				readyCode = testCase.readyStatus
				podResp = map[string]any{
					"id":        "pod-1",
					"name":      "m1-abc",
					"status":    testCase.podStatus,
					"gpu":       map[string]any{"id": "NVIDIA B300 SXM6 AC", "count": 1},
					"createdAt": "2026-11-30T10:00:00Z",
					"startedAt": "2026-11-30T10:02:00Z",
				}
				beforeProbes := probeHits
				mu.Unlock()

				deps, err := p.status("", []*Model{m})
				if err != nil {
					t.Fatalf("status: %v", err)
				}
				dep := deps["m1"]
				if testCase.wantNil {
					if dep != nil {
						t.Fatalf("got %+v want nil", dep)
					}
					return
				}
				if dep == nil {
					t.Fatalf("got nil want status %q", testCase.wantStatus)
				}
				wantEndpoint := server.URL + "/proxy/pod-1/8000"
				if dep.Status != testCase.wantStatus || dep.Endpoint != wantEndpoint || dep.GPU != "1xNVIDIA B300 SXM6 AC" {
					t.Errorf("dep=%+v want status=%q endpoint=%q", dep, testCase.wantStatus, wantEndpoint)
				}
				if testCase.wantFail && dep.FailReason == "" {
					t.Error("ERROR pod must report non-empty FailReason")
				}
				if !testCase.wantFail && dep.FailReason != "" {
					t.Errorf("unexpected FailReason=%q", dep.FailReason)
				}
				probed := probeHits > beforeProbes
				if probed != testCase.wantProbed {
					t.Errorf("probed=%v want %v", probed, testCase.wantProbed)
				}
				if testCase.wantProbed && lastAuthKey != "Bearer ep-tok-1" {
					t.Errorf("probe auth=%q want Bearer ep-tok-1", lastAuthKey)
				}
			})
		}

		t.Run("positive readiness cache skips re-probe and 404 skips listPods", func(t *testing.T) {
			mu.Lock()
			podCode = http.StatusOK
			readyCode = http.StatusOK
			podResp = map[string]any{"id": "pod-1", "name": "m1-abc", "status": "RUNNING"}
			beforeProbes := probeHits
			mu.Unlock()
			if deps, err := p.status("", []*Model{m}); err != nil || deps["m1"] == nil || deps["m1"].Status != "running" {
				t.Fatalf("first ready status=(%v,%v)", deps, err)
			}
			if deps, err := p.status("", []*Model{m}); err != nil || deps["m1"] == nil || deps["m1"].Status != "running" {
				t.Fatalf("second ready status=(%v,%v)", deps, err)
			}
			if got := probeHits - beforeProbes; got != 1 {
				t.Errorf("readiness probe hits=%d want 1 (cached)", got)
			}
			if listHits != 0 {
				t.Errorf("listPods called %d times when DeployID was set", listHits)
			}
		})
	})

	t.Run("name fallback paginates and matches exact non-terminated name", func(t *testing.T) {
		var cursors []string
		p, server := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/proxy/pod-p2/8000/v1/models" {
				if r.Header.Get("Authorization") != "Bearer tok-p2" {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				w.WriteHeader(http.StatusOK)
				return
			}
			if r.Method != "GET" || r.URL.Path != "/pods" {
				t.Errorf("unexpected request %s %s", r.Method, r.URL.String())
				w.WriteHeader(http.StatusNotFound)
				return
			}
			cursor := r.URL.Query().Get("cursor")
			cursors = append(cursors, cursor)
			if cursor == "" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"pods": []map[string]any{
						{"id": "pod-foreign", "name": "other/red-snow-xyz", "status": "RUNNING"},
						{"id": "pod-term", "name": "red-snow-xyz", "status": "TERMINATED"},
					},
					"pagination": map[string]any{"nextCursor": "cur-2", "hasNextPage": true},
				})
				return
			}
			if cursor == "cur-2" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"pods": []map[string]any{
						{"id": "pod-p2", "name": "red-snow-xyz", "status": "RUNNING", "gpu": map[string]any{"id": "NVIDIA B200", "count": 2}},
					},
					"pagination": map[string]any{"nextCursor": nil, "hasNextPage": false},
				})
				return
			}
			w.WriteHeader(http.StatusUnprocessableEntity)
		})

		deps, err := p.status("", []*Model{
			{ID: "red-snow", DeployName: "red-snow-xyz", EndpointKey: "tok-p2"},
			{ID: "missing", DeployName: "no-such-pod"},
		})
		if err != nil {
			t.Fatalf("status: %v", err)
		}
		if !slices.Equal(cursors, []string{"", "cur-2"}) {
			t.Errorf("cursors=%v want [\"\" \"cur-2\"]", cursors)
		}
		dep := deps["red-snow"]
		wantEndpoint := server.URL + "/proxy/pod-p2/8000"
		if dep == nil || dep.ID != "pod-p2" || dep.Status != "running" || dep.Endpoint != wantEndpoint || dep.GPU != "2xNVIDIA B200" {
			t.Fatalf("matched dep=%+v", dep)
		}
		if deps["missing"] != nil {
			t.Errorf("missing model matched %+v", deps["missing"])
		}
	})
}

func TestRunPodLifecycle(t *testing.T) {
	t.Run("stop switches between stop action and terminate by volume", func(t *testing.T) {
		var (
			mu       sync.Mutex
			requests []string
			actions  []map[string]any
		)
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer rp-test-key" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			mu.Lock()
			requests = append(requests, r.Method+" "+r.URL.Path)
			mu.Unlock()
			switch {
			case r.Method == "POST" && r.URL.Path == "/pods/pod-persist/action":
				var body map[string]any
				_ = json.NewDecoder(r.Body).Decode(&body)
				mu.Lock()
				actions = append(actions, body)
				mu.Unlock()
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"id":"pod-persist","status":"EXITED"}`))
			case r.Method == "DELETE" && r.URL.Path == "/pods/pod-vol":
				w.WriteHeader(http.StatusNoContent)
			default:
				t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
			}
		})

		if err := p.stop("", &Model{ID: "m1"}, &deployment{ID: "pod-persist"}); err != nil {
			t.Fatalf("stop persistent: %v", err)
		}
		if err := p.stop("", &Model{ID: "m2", Volume: "vol-keep-me"}, &deployment{ID: "pod-vol"}); err != nil {
			t.Fatalf("stop volume: %v", err)
		}

		wantRequests := []string{"POST /pods/pod-persist/action", "DELETE /pods/pod-vol"}
		if !slices.Equal(requests, wantRequests) {
			t.Errorf("requests=%v want %v", requests, wantRequests)
		}
		if len(actions) != 1 || actions[0]["action"] != "stop" || len(actions[0]) != 1 {
			t.Errorf("stop action body=%+v want {action:stop}", actions)
		}
	})

	t.Run("start maps 400 to errReplace and 409/429/5xx to errKeepDeployment", func(t *testing.T) {
		var (
			mu         sync.Mutex
			statusCode int
			respBody   string
			actionBody map[string]any
		)
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			if r.Method != "POST" || r.URL.Path != "/pods/pod-1/action" || r.Header.Get("Authorization") != "Bearer rp-test-key" {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			actionBody = body
			code, out := statusCode, respBody
			mu.Unlock()
			w.WriteHeader(code)
			_, _ = w.Write([]byte(out))
		})

		cases := []struct {
			name        string
			code        int
			body        string
			wantErr     bool
			wantReplace bool
			wantKeep    bool
		}{
			{"200 ok", http.StatusOK, `{"id":"pod-1","status":"STARTING"}`, false, false, false},
			{"400 host GPUs taken", http.StatusBadRequest, `{"detail":"not enough free GPUs on host"}`, true, true, false},
			{"401 unauthorized", http.StatusUnauthorized, `{"detail":"invalid token"}`, true, false, false},
			{"402 insufficient balance", http.StatusPaymentRequired, `{"detail":"insufficient balance"}`, true, false, false},
			{"409 quota conflict", http.StatusConflict, `{"code":"GPU_CONCURRENCY_EXCEEDED"}`, true, false, true},
			{"429 rate limited", http.StatusTooManyRequests, `{"detail":"rate limit"}`, true, false, true},
			{"500 server error", http.StatusInternalServerError, `{"detail":"internal error"}`, true, false, true},
			{"503 unavailable", http.StatusServiceUnavailable, `{"detail":"unavailable"}`, true, false, true},
		}
		for _, testCase := range cases {
			t.Run(testCase.name, func(t *testing.T) {
				mu.Lock()
				statusCode, respBody = testCase.code, testCase.body
				mu.Unlock()

				err := p.start("", &Model{ID: "m1"}, &deployment{ID: "pod-1"})
				if !testCase.wantErr {
					if err != nil {
						t.Fatalf("unexpected error: %v", err)
					}
					if actionBody["action"] != "start" || len(actionBody) != 1 {
						t.Errorf("start body=%+v want {action:start}", actionBody)
					}
					return
				}
				if err == nil {
					t.Fatalf("expected error for HTTP %d", testCase.code)
				}
				if errors.Is(err, errReplace) != testCase.wantReplace {
					t.Errorf("HTTP %d: errors.Is(err, errReplace)=%v want %v (err=%v)", testCase.code, errors.Is(err, errReplace), testCase.wantReplace, err)
				}
				if errors.Is(err, errKeepDeployment) != testCase.wantKeep {
					t.Errorf("HTTP %d: errors.Is(err, errKeepDeployment)=%v want %v (err=%v)", testCase.code, errors.Is(err, errKeepDeployment), testCase.wantKeep, err)
				}
				wantPrefix := "runpod " + strconv.Itoa(testCase.code) + ": "
				if !strings.HasPrefix(err.Error(), wantPrefix) {
					t.Errorf("err=%q want prefix %q", err.Error(), wantPrefix)
				}
			})
		}
	})

	t.Run("remove succeeds on 204 and 404 without touching volumes", func(t *testing.T) {
		var paths []string
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			if r.Method != "DELETE" || r.Header.Get("Authorization") != "Bearer rp-test-key" {
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			paths = append(paths, r.URL.Path)
			switch r.URL.Path {
			case "/pods/pod-live":
				w.WriteHeader(http.StatusNoContent)
			case "/pods/pod-gone":
				w.WriteHeader(http.StatusNotFound)
			case "/pods/pod-err":
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte("boom"))
			default:
				w.WriteHeader(http.StatusForbidden)
			}
		})

		m := &Model{ID: "m1", Volume: "vol-never-delete"}
		if err := p.remove("", m, "pod-live"); err != nil {
			t.Errorf("remove 204: %v", err)
		}
		if err := p.remove("", m, "pod-gone"); err != nil {
			t.Errorf("remove 404: %v", err)
		}
		if err := p.remove("", m, "pod-err"); err == nil || err.Error() != "runpod 500: boom" {
			t.Errorf("remove 500 err=%v", err)
		}
		for _, path := range paths {
			if strings.Contains(path, "network-volume") {
				t.Fatalf("remove touched network volume path %q", path)
			}
		}
	})
}

func TestRunPodCatalogAndErrorFormat(t *testing.T) {
	var (
		mu            sync.Mutex
		countsHit     []int
		volumeLookups int
		failStatus    int
		b200Available = "HIGH"
	)

	p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer rp-test-key" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		mu.Lock()
		failCode := failStatus
		failStatus = 0
		mu.Unlock()
		if failCode != 0 {
			w.WriteHeader(failCode)
			_, _ = w.Write([]byte("  " + strings.Repeat("e", 350) + "  "))
			return
		}

		switch r.URL.Path {
		case "/network-volumes/vol-nl":
			mu.Lock()
			volumeLookups++
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "vol-nl", "name": "weights", "size": 300, "dataCenter": "EU-NL-1", "type": "STANDARD",
			})
		case "/catalog/gpus":
			query := r.URL.Query()
			if query.Get("include") != "AVAILABILITY" || query.Get("product") != "POD" || query.Get("cloud") != "SECURE" || query.Get("minCudaVersion") != "13.0" {
				t.Errorf("unexpected catalog query: %s", r.URL.RawQuery)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			n, err := strconv.Atoi(query.Get("count"))
			if err != nil || n < 1 {
				t.Errorf("bad count=%q", query.Get("count"))
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			mu.Lock()
			countsHit = append(countsHit, n)
			availableB200 := b200Available
			mu.Unlock()

			_ = json.NewEncoder(w).Encode(map[string]any{
				"gpus": []map[string]any{
					{
						"id": "NVIDIA B300 SXM6 AC", "name": "B300", "manufacturer": "NVIDIA",
						"memory": 288, "secure": true, "price": map[string]any{"secure": 10.49},
						"maxCount": map[string]any{"secure": 4}, "availability": "LOW",
						"dataCenters": []map[string]any{
							{"id": "EU-NL-1", "availability": "LOW"},
							{"id": "US-NC-3", "availability": "HIGH"},
						},
					},
					{
						"id": "NVIDIA B200", "name": "B200", "manufacturer": "NVIDIA",
						"memory": 180, "secure": true, "price": map[string]any{"secure": 8.99},
						"maxCount": map[string]any{"secure": 8}, "availability": availableB200,
						"dataCenters": []map[string]any{
							{"id": "US-CA-2", "availability": availableB200},
							{"id": "EU-NL-1", "availability": "NONE"},
						},
					},
					{
						"id": "NVIDIA A100-SXM4-40GB", "name": "A100 40GB", "manufacturer": "NVIDIA",
						"memory": 40, "secure": false, "price": map[string]any{"secure": 0},
						"maxCount": map[string]any{"secure": 0}, "availability": "NONE",
					},
					{
						"id": "AMD Instinct MI300X", "name": "MI300X", "manufacturer": "AMD",
						"memory": 192, "secure": true, "price": map[string]any{"secure": 2.49},
						"maxCount": map[string]any{"secure": 8}, "availability": "HIGH",
					},
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	})

	t.Run("dashboard catalog fetches counts 1 2 4 8 and filters non-Secure or AMD", func(t *testing.T) {
		dashboard, err := p.gpus("", nil, false)
		if err != nil {
			t.Fatalf("dashboard gpus: %v", err)
		}
		if !slices.Equal(countsHit, []int{1, 2, 4, 8}) {
			t.Fatalf("dashboard countsHit=%v want [1 2 4 8]", countsHit)
		}
		byName := map[string]gpuOption{}
		for _, g := range dashboard {
			byName[g.Name] = g
		}
		if g := byName["1xNVIDIA B300 SXM6 AC"]; g.Label != "1x B300" || g.MemoryGB != 288 || g.USDPerHour != 10.49 || !g.Available {
			t.Errorf("1xB300=%+v", g)
		}
		if g := byName["2xNVIDIA B200"]; g.Label != "2x B200" || g.MemoryGB != 360 || g.USDPerHour != 17.98 || !g.Available {
			t.Errorf("2xB200=%+v", g)
		}
		if _, ok := byName["8xNVIDIA B300 SXM6 AC"]; ok {
			t.Error("8xB300 exceeds maxCount.secure=4 and should be excluded")
		}
		if g := byName["8xNVIDIA B200"]; g.MemoryGB != 1440 || g.USDPerHour != 71.92 {
			t.Errorf("8xB200=%+v", g)
		}
		for _, excluded := range []string{"1xNVIDIA A100-SXM4-40GB", "1xAMD Instinct MI300X"} {
			if _, ok := byName[excluded]; ok {
				t.Errorf("%s should be excluded from Secure NVIDIA catalog", excluded)
			}
		}
	})

	t.Run("cached dashboard call makes zero HTTP calls", func(t *testing.T) {
		countsHit = nil
		if _, err := p.gpus("", nil, false); err != nil {
			t.Fatal(err)
		}
		if len(countsHit) != 0 {
			t.Errorf("cached gpus made calls for counts %v", countsHit)
		}
	})

	m := &Model{
		ID:     "red-snow",
		Volume: "vol-nl",
		GPUs:   []string{"2xNVIDIA B200", "1xNVIDIA B300 SXM6 AC"},
	}

	t.Run("volume scopes availability to volume data center", func(t *testing.T) {
		scoped, err := p.gpus("", m, false)
		if err != nil {
			t.Fatalf("scoped cached gpus: %v", err)
		}
		if len(countsHit) != 0 || volumeLookups != 1 {
			t.Errorf("scoped cached: countsHit=%v volumeLookups=%d want [], 1", countsHit, volumeLookups)
		}
		scopedByName := map[string]gpuOption{}
		for _, g := range scoped {
			scopedByName[g.Name] = g
		}
		if !scopedByName["1xNVIDIA B300 SXM6 AC"].Available {
			t.Error("1xB300 should be available in EU-NL-1")
		}
		if scopedByName["2xNVIDIA B200"].Available {
			t.Error("2xB200 is NONE in EU-NL-1 and must be unavailable for vol-nl")
		}
	})

	t.Run("fresh bypasses catalog cache and updates cached availability", func(t *testing.T) {
		mu.Lock()
		b200Available = "NONE"
		mu.Unlock()
		freshList, err := p.gpus("", m, true)
		if err != nil {
			t.Fatalf("fresh gpus: %v", err)
		}
		if !slices.Equal(countsHit, []int{1, 2}) || volumeLookups != 1 {
			t.Errorf("fresh scoped: countsHit=%v volumeLookups=%d want [1 2], 1", countsHit, volumeLookups)
		}
		if len(freshList) == 0 {
			t.Fatal("fresh list empty")
		}

		countsHit = nil
		updated, err := p.gpus("", &Model{ID: "no-vol", GPUs: []string{"2xNVIDIA B200"}}, false)
		if err != nil {
			t.Fatalf("post-fresh cached gpus: %v", err)
		}
		if len(countsHit) != 0 {
			t.Errorf("post-fresh cached made HTTP calls: %v", countsHit)
		}
		for _, g := range updated {
			if g.Name == "2xNVIDIA B200" && g.Available {
				t.Error("2xB200 should now be unavailable after fresh refresh")
			}
		}
	})

	t.Run("resetCache clears catalog and volume data center caches", func(t *testing.T) {
		p.resetCache()
		countsHit = nil
		if _, err := p.gpus("", m, false); err != nil {
			t.Fatalf("after resetCache: %v", err)
		}
		if !slices.Equal(countsHit, []int{1, 2}) || volumeLookups != 2 {
			t.Errorf("after resetCache: countsHit=%v volumeLookups=%d want [1 2], 2", countsHit, volumeLookups)
		}
	})

	t.Run("error body is trimmed and capped at 300 bytes", func(t *testing.T) {
		mu.Lock()
		failStatus = http.StatusTooManyRequests
		mu.Unlock()
		_, err := p.gpus("", nil, true)
		if err == nil || !strings.HasPrefix(err.Error(), "runpod 429: ") || len(err.Error()) != len("runpod 429: ")+300 {
			t.Errorf("error format wrong (len=%d): %v", len(err.Error()), err)
		}
	})
}

func TestRunPodCorrectnessRegressions(t *testing.T) {
	t.Run("R1 5xx on create keeps linkage and does not create duplicate pod on next GPU", func(t *testing.T) {
		isolateTestGlobals(t)

		var createHits atomic.Int32
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/catalog/gpus":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"gpus": []map[string]any{
						{"id": "NVIDIA B300 SXM6 AC", "name": "B300", "manufacturer": "NVIDIA", "memory": 288, "secure": true, "price": map[string]any{"secure": 10.49}, "maxCount": map[string]any{"secure": 8}, "availability": "HIGH"},
						{"id": "NVIDIA B200", "name": "B200", "manufacturer": "NVIDIA", "memory": 180, "secure": true, "price": map[string]any{"secure": 8.99}, "maxCount": map[string]any{"secure": 8}, "availability": "HIGH"},
					},
				})
			case r.Method == "POST" && r.URL.Path == "/pods":
				createHits.Add(1)
				w.WriteHeader(http.StatusBadGateway)
				_, _ = w.Write([]byte("upstream timeout after pod created"))
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		})
		registerProvider(p)

		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: providerRunPod, HFRepo: "O/M", GPUs: []string{"1xNVIDIA B300 SXM6 AC", "2xNVIDIA B200"}, Context: 32768, DiskGB: 100}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		_, err := ensureRunning("", "m1")
		if err == nil || !strings.HasPrefix(err.Error(), "runpod 502: ") {
			t.Fatalf("ensureRunning err=%v want runpod 502", err)
		}
		var httpErr *providerHTTPError
		if errors.As(err, &httpErr) {
			t.Errorf("502 create must not return providerHTTPError (unknown outcome)")
		}
		if createHits.Load() != 1 {
			t.Fatalf("POST /pods hits=%d want 1", createHits.Load())
		}
		saved, _ := s.get("m1")
		if saved.DeployName == "" || saved.EndpointKey == "" {
			t.Fatalf("linkage dropped on 502 create: %+v", saved)
		}
	})

	t.Run("R2 cached readiness skips pod GET across repeated ensureRunning calls", func(t *testing.T) {
		isolateTestGlobals(t)

		var podGets, probeHits atomic.Int32
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/pods/pod-1":
				podGets.Add(1)
				_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-1", "name": "m1-a", "status": "RUNNING"})
			case "/proxy/pod-1/8000/v1/models":
				probeHits.Add(1)
				w.WriteHeader(http.StatusOK)
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		})
		registerProvider(p)

		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: providerRunPod, HFRepo: "O/M", GPUs: []string{"1xNVIDIA B300 SXM6 AC"}, Context: 32768, DiskGB: 100, DeployID: "pod-1", DeployName: "m1-a", EndpointKey: "ep-key"}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		for i := 0; i < 20; i++ {
			if status, err := ensureRunning("", "m1"); err != nil || status != "running" {
				t.Fatalf("call %d ensureRunning=(%q,%v) want (running,nil)", i, status, err)
			}
		}
		if podGets.Load() != 1 || probeHits.Load() != 1 {
			t.Errorf("podGets=%d probeHits=%d want 1, 1", podGets.Load(), probeHits.Load())
		}
	})

	t.Run("R3 RunPod sends empty callback id on every control-plane and probe call", func(t *testing.T) {
		var (
			mu          sync.Mutex
			callbackIDs []string
		)
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.URL.Path == "/pods/pod-1" && r.Method == "GET":
				_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-1", "name": "m1-a", "status": "RUNNING"})
			case r.URL.Path == "/proxy/pod-1/8000/v1/models":
				w.WriteHeader(http.StatusOK)
			case r.URL.Path == "/pods" && r.Method == "POST":
				w.WriteHeader(http.StatusCreated)
				_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-2", "name": "m1-b", "status": "PROVISIONING"})
			case r.URL.Path == "/pods/pod-1/action" && r.Method == "POST":
				_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-1", "status": "STARTING"})
			case r.URL.Path == "/pods/pod-1" && r.Method == "DELETE":
				w.WriteHeader(http.StatusNoContent)
			case r.URL.Path == "/catalog/gpus":
				_ = json.NewEncoder(w).Encode(map[string]any{"gpus": []any{}})
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		})
		p.do = func(ctx context.Context, callbackID, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
			mu.Lock()
			callbackIDs = append(callbackIDs, callbackID)
			mu.Unlock()
			return testHTTPDo(ctx, callbackID, method, rawURL, headers, body)
		}

		m := &Model{ID: "m1", Provider: providerRunPod, HFRepo: "O/M", DiskGB: 100, DeployID: "pod-1", DeployName: "m1-a", EndpointKey: "ep-secret-cb"}
		_, _ = p.status("cb-inbound-1", []*Model{m})
		_, _ = p.create("cb-inbound-1", m, "1xNVIDIA B300 SXM6 AC")
		_ = p.start("cb-inbound-1", m, &deployment{ID: "pod-1"})
		_ = p.stop("cb-inbound-1", m, &deployment{ID: "pod-1"})
		_ = p.remove("cb-inbound-1", m, "pod-1")
		_, _ = p.gpus("cb-inbound-1", nil, true)

		if len(callbackIDs) == 0 {
			t.Fatal("expected HTTP calls")
		}
		for i, id := range callbackIDs {
			if id != "" {
				t.Errorf("call %d leaked inbound callbackID %q", i, id)
			}
		}
	})

	t.Run("R4 409, 429, and 5xx on start keep stopped pod and mark no GPU failed", func(t *testing.T) {
		isolateTestGlobals(t)

		for _, code := range []int{http.StatusConflict, http.StatusTooManyRequests, http.StatusServiceUnavailable} {
			t.Run(strconv.Itoa(code), func(t *testing.T) {
				var deleted, created atomic.Int32
				p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/pods/pod-1":
						_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-1", "name": "m1-a", "status": "EXITED", "gpu": map[string]any{"id": "NVIDIA B300 SXM6 AC", "count": 1}})
					case r.Method == "GET" && r.URL.Path == "/catalog/gpus":
						_ = json.NewEncoder(w).Encode(map[string]any{
							"gpus": []map[string]any{
								{"id": "NVIDIA B300 SXM6 AC", "name": "B300", "manufacturer": "NVIDIA", "memory": 288, "secure": true, "price": map[string]any{"secure": 10.49}, "maxCount": map[string]any{"secure": 8}, "availability": "HIGH"},
								{"id": "NVIDIA B200", "name": "B200", "manufacturer": "NVIDIA", "memory": 180, "secure": true, "price": map[string]any{"secure": 8.99}, "maxCount": map[string]any{"secure": 8}, "availability": "HIGH"},
							},
						})
					case r.Method == "POST" && r.URL.Path == "/pods/pod-1/action":
						w.WriteHeader(code)
						_, _ = w.Write([]byte("temporary start error"))
					case r.Method == "DELETE":
						deleted.Add(1)
						w.WriteHeader(http.StatusNoContent)
					case r.Method == "POST" && r.URL.Path == "/pods":
						created.Add(1)
						w.WriteHeader(http.StatusCreated)
						_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-2", "name": "m1-b", "status": "PROVISIONING"})
					default:
						w.WriteHeader(http.StatusNotFound)
					}
				})
				registerProvider(p)

				s := newTestStore(t)
				modelStore = s
				m := &Model{
					ID: "m1", Provider: providerRunPod, HFRepo: "O/M",
					GPUs: []string{"1xNVIDIA B300 SXM6 AC", "2xNVIDIA B200"}, Context: 32768, DiskGB: 100,
					DeployID: "pod-1", DeployName: "m1-a", GPU: "1xNVIDIA B300 SXM6 AC",
				}
				m.normalize()
				if err := s.add(m); err != nil {
					t.Fatal(err)
				}

				_, err := ensureRunning("", "m1")
				wantPrefix := "runpod " + strconv.Itoa(code) + ": "
				if err == nil || !strings.HasPrefix(err.Error(), wantPrefix) {
					t.Fatalf("ensureRunning err=%v want prefix %q", err, wantPrefix)
				}
				if deleted.Load() != 0 || created.Load() != 0 {
					t.Errorf("deleted=%d created=%d want 0, 0", deleted.Load(), created.Load())
				}
				if s.recentlyFailed("m1", time.Now().Unix())["1xNVIDIA B300 SXM6 AC"] {
					t.Error("GPU should not be marked failed")
				}
			})
		}
	})

	t.Run("R5 ensureRunning probes a warming pod at most once across fast and locked paths", func(t *testing.T) {
		isolateTestGlobals(t)

		var probeHits atomic.Int32
		p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/pods/pod-1":
				_ = json.NewEncoder(w).Encode(map[string]any{"id": "pod-1", "name": "m1-a", "status": "RUNNING"})
			case "/proxy/pod-1/8000/v1/models":
				probeHits.Add(1)
				w.WriteHeader(http.StatusBadGateway)
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		})
		registerProvider(p)

		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: providerRunPod, HFRepo: "O/M", GPUs: []string{"1xNVIDIA B300 SXM6 AC"}, Context: 32768, DiskGB: 100, DeployID: "pod-1", DeployName: "m1-a", EndpointKey: "ep-key"}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		if status, err := ensureRunning("", "m1"); err != nil || status != "initializing" {
			t.Fatalf("ensureRunning=(%q,%v) want (initializing,nil)", status, err)
		}
		if probeHits.Load() != 1 {
			t.Errorf("probeHits=%d want 1 across fast and locked paths", probeHits.Load())
		}
	})
}

func toStrings(v any) []string {
	arr, _ := v.([]any)
	out := make([]string, 0, len(arr))
	for _, x := range arr {
		if s, ok := x.(string); ok {
			out = append(out, s)
		}
	}
	return out
}
