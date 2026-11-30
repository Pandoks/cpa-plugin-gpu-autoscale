package main

import (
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
)

func newTestRunPodProvider(t *testing.T, handler http.HandlerFunc) (*runPodProvider, *httptest.Server) {
	t.Helper()
	origDir, origCreds := snapshotCredentials()
	t.Cleanup(func() { restoreCredentials(origDir, origCreds) })
	restoreCredentials(t.TempDir(), map[string]string{providerRunPod: "rp-test-key"})

	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	p := &runPodProvider{
		baseURL:      srv.URL,
		proxyPattern: srv.URL + "/proxy/%s/%d",
		do:           testHTTPDo,
	}
	return p, srv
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
		name           string
		model          *Model
		gpu            string
		wantImage      string
		wantEntrypoint []string
		wantCmdPrefix  []string
		wantDisk       int
		wantCacheDir   string
		wantDCs        []string
		wantPersistGB  int
		wantVolumeID   string
		wantVolLookups int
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
			gpu:            "2xNVIDIA B200",
			wantImage:      defaultVLLMImage,
			wantEntrypoint: []string{"vllm", "serve"},
			wantCmdPrefix:  []string{"Owner/Model", "--tensor-parallel-size", "2"},
			wantDisk:       runPodContainerDiskGB,
			wantCacheDir:   "/workspace/.cache/huggingface",
			wantPersistGB:  300,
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
			gpu:            "1xNVIDIA B300 SXM6 AC",
			wantImage:      defaultVLLMImage,
			wantEntrypoint: []string{"vllm", "serve"},
			wantCmdPrefix:  []string{"Owner/Tiny", "--tensor-parallel-size", "1"},
			wantDisk:       runPodContainerDiskGB,
			wantCacheDir:   "/workspace/.cache/huggingface",
			wantPersistGB:  10,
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
			gpu:            "1xNVIDIA B300 SXM6 AC",
			wantImage:      defaultSGLangImage,
			wantEntrypoint: []string{"python3", "-m", "sglang.launch_server"},
			wantCmdPrefix:  []string{"--model-path", "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop", "--tp-size", "1"},
			wantDisk:       80,
			wantCacheDir:   "/runpod-volume/.cache/huggingface",
			wantDCs:        []string{"EU-NL-1"},
			wantVolumeID:   "vol-eu1",
			wantVolLookups: 1,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu         sync.Mutex
				volLookups int
				gotMethod  string
				gotPath    string
				gotAuth    string
				gotCT      string
				gotBody    map[string]any
			)
			p, srv := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "Bearer rp-test-key" {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				switch {
				case r.Method == "GET" && r.URL.Path == "/network-volumes/vol-eu1":
					mu.Lock()
					volLookups++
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
					gotAuth, gotCT = r.Header.Get("Authorization"), r.Header.Get("Content-Type")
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

			dep, err := p.create("", tc.model, tc.gpu)
			if err != nil {
				t.Fatalf("create: %v", err)
			}
			if gotMethod != "POST" || gotPath != "/pods" || gotAuth != "Bearer rp-test-key" || gotCT != "application/json" {
				t.Fatalf("request=(%s %s auth=%q ct=%q)", gotMethod, gotPath, gotAuth, gotCT)
			}
			if volLookups != tc.wantVolLookups {
				t.Errorf("volLookups=%d want %d", volLookups, tc.wantVolLookups)
			}

			for k := range gotBody {
				if !allowedTopKeys[k] {
					t.Errorf("unexpected top-level key %q (RunPod v2 rejects unknown fields with 422)", k)
				}
			}
			if _, hasArgs := gotBody["args"]; hasArgs {
				t.Error("create must not send raw args alongside entrypoint/cmd")
			}

			if gotBody["name"] != tc.model.DeployName || gotBody["image"] != tc.wantImage || gotBody["cloud"] != "SECURE" {
				t.Errorf("core fields wrong: name=%v image=%v cloud=%v", gotBody["name"], gotBody["image"], gotBody["cloud"])
			}
			if int(gotBody["disk"].(float64)) != tc.wantDisk {
				t.Errorf("disk=%v want %d", gotBody["disk"], tc.wantDisk)
			}
			if ports := toStrings(gotBody["ports"]); !slices.Equal(ports, []string{"8000/http"}) {
				t.Errorf("ports=%v want [8000/http]", ports)
			}

			if ep := toStrings(gotBody["entrypoint"]); !slices.Equal(ep, tc.wantEntrypoint) {
				t.Errorf("entrypoint=%v want %v", ep, tc.wantEntrypoint)
			}
			cmd := toStrings(gotBody["cmd"])
			if len(cmd) < len(tc.wantCmdPrefix) || !slices.Equal(cmd[:len(tc.wantCmdPrefix)], tc.wantCmdPrefix) {
				t.Errorf("cmd=%v want prefix %v", cmd, tc.wantCmdPrefix)
			}
			if !slices.Contains(cmd, "--api-key") || !slices.Contains(cmd, tc.model.EndpointKey) {
				t.Errorf("cmd missing endpoint api-key: %v", cmd)
			}

			env := gotBody["env"].(map[string]any)
			if env["HF_HOME"] != tc.wantCacheDir {
				t.Errorf("HF_HOME=%v want %q", env["HF_HOME"], tc.wantCacheDir)
			}

			gpuObj := gotBody["gpu"].(map[string]any)
			for k := range gpuObj {
				if !allowedGPUKeys[k] {
					t.Errorf("unexpected gpu key %q", k)
				}
			}
			wantGPUID, wantCount, _ := parseGPU(tc.gpu)
			if gpuObj["id"] != wantGPUID || int(gpuObj["count"].(float64)) != wantCount || gpuObj["minCudaVersion"] != "13.0" {
				t.Errorf("gpu=%+v want id=%q count=%d minCudaVersion=13.0", gpuObj, wantGPUID, wantCount)
			}

			mounts := gotBody["mounts"].(map[string]any)
			for k := range mounts {
				if !allowedMountKeys[k] {
					t.Errorf("unexpected mounts key %q", k)
				}
			}
			if tc.wantVolumeID != "" {
				if _, hasPersist := mounts["persistent"]; hasPersist {
					t.Error("network volume pod must not set mounts.persistent")
				}
				net := mounts["network"].([]any)
				if len(net) != 1 {
					t.Fatalf("mounts.network=%v want 1 entry", net)
				}
				m0 := net[0].(map[string]any)
				if m0["volumeId"] != tc.wantVolumeID || m0["path"] != "/runpod-volume" || len(m0) != 2 {
					t.Errorf("network mount=%+v", m0)
				}
				if dcs := toStrings(gotBody["dataCenterIds"]); !slices.Equal(dcs, tc.wantDCs) {
					t.Errorf("dataCenterIds=%v want %v", dcs, tc.wantDCs)
				}
			} else {
				if _, hasNet := mounts["network"]; hasNet {
					t.Error("persistent pod must not set mounts.network")
				}
				if _, hasDC := gotBody["dataCenterIds"]; hasDC {
					t.Error("persistent pod must not pin dataCenterIds")
				}
				pers := mounts["persistent"].(map[string]any)
				if int(pers["size"].(float64)) != tc.wantPersistGB || pers["path"] != "/workspace" || len(pers) != 2 {
					t.Errorf("persistent mount=%+v want size=%d path=/workspace", pers, tc.wantPersistGB)
				}
			}

			wantEndpoint := srv.URL + "/proxy/pod-created-1/8000"
			if dep.ID != "pod-created-1" || dep.Name != tc.model.DeployName || dep.Status != "deploying" || dep.Endpoint != wantEndpoint || dep.GPU != tc.gpu {
				t.Errorf("dep=%+v want id=pod-created-1 status=deploying endpoint=%q gpu=%q", dep, wantEndpoint, tc.gpu)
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
		p, srv := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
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

		m := &Model{ID: "m1", DeployID: "pod-1", DeployName: "m1-abc", EndpointKey: "ep-tok-1"}
		unprov := &Model{ID: "unprov"}

		// Unprovisioned model makes zero HTTP calls.
		deps, err := p.status("", []*Model{unprov})
		if err != nil || len(deps) != 0 || listHits != 0 {
			t.Fatalf("unprovisioned status=(%v,%v) listHits=%d", deps, err, listHits)
		}

		cases := []struct {
			name        string
			podStatus   string
			httpCode    int
			readyStatus int
			wantStatus  string
			wantNil     bool
			wantFail    bool
			wantProbed  bool
		}{
			{"provisioning", "PROVISIONING", http.StatusOK, http.StatusOK, "deploying", false, false, false},
			{"starting", "STARTING", http.StatusOK, http.StatusOK, "deploying", false, false, false},
			{"running not ready", "RUNNING", http.StatusOK, http.StatusBadGateway, "initializing", false, false, true},
			{"running ready", "RUNNING", http.StatusOK, http.StatusOK, "running", false, false, true},
			{"exited", "EXITED", http.StatusOK, http.StatusOK, "stopped", false, false, false},
			{"running after exited re-probes", "RUNNING", http.StatusOK, http.StatusBadGateway, "initializing", false, false, true},
			{"error", "ERROR", http.StatusOK, http.StatusOK, "failed", false, true, false},
			{"terminated", "TERMINATED", http.StatusOK, http.StatusOK, "", true, false, false},
			{"404 gone", "", http.StatusNotFound, http.StatusOK, "", true, false, false},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				mu.Lock()
				podCode = tc.httpCode
				readyCode = tc.readyStatus
				podResp = map[string]any{
					"id":        "pod-1",
					"name":      "m1-abc",
					"status":    tc.podStatus,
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
				if tc.wantNil {
					if dep != nil {
						t.Fatalf("got %+v want nil", dep)
					}
					return
				}
				if dep == nil {
					t.Fatalf("got nil want status %q", tc.wantStatus)
				}
				wantEndpoint := srv.URL + "/proxy/pod-1/8000"
				if dep.Status != tc.wantStatus || dep.Endpoint != wantEndpoint || dep.GPU != "1xNVIDIA B300 SXM6 AC" {
					t.Errorf("dep=%+v want status=%q endpoint=%q", dep, tc.wantStatus, wantEndpoint)
				}
				if tc.wantFail && dep.FailReason == "" {
					t.Error("ERROR pod must report non-empty FailReason")
				}
				if !tc.wantFail && dep.FailReason != "" {
					t.Errorf("unexpected FailReason=%q", dep.FailReason)
				}
				probed := probeHits > beforeProbes
				if probed != tc.wantProbed {
					t.Errorf("probed=%v want %v", probed, tc.wantProbed)
				}
				if tc.wantProbed && lastAuthKey != "Bearer ep-tok-1" {
					t.Errorf("probe auth=%q want Bearer ep-tok-1", lastAuthKey)
				}
			})
		}

		// Positive readiness result is cached across immediate status calls; 404 did not trigger listPods.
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

	t.Run("name fallback paginates and matches exact non-terminated name", func(t *testing.T) {
		var cursors []string
		p, srv := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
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
			cur := r.URL.Query().Get("cursor")
			cursors = append(cursors, cur)
			if cur == "" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"pods": []map[string]any{
						{"id": "pod-foreign", "name": "other/red-snow-xyz", "status": "RUNNING"},
						{"id": "pod-term", "name": "red-snow-xyz", "status": "TERMINATED"},
					},
					"pagination": map[string]any{"nextCursor": "cur-2", "hasNextPage": true},
				})
				return
			}
			if cur == "cur-2" {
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
		wantEndpoint := srv.URL + "/proxy/pod-p2/8000"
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

		wantReqs := []string{"POST /pods/pod-persist/action", "DELETE /pods/pod-vol"}
		if !slices.Equal(requests, wantReqs) {
			t.Errorf("requests=%v want %v", requests, wantReqs)
		}
		if len(actions) != 1 || actions[0]["action"] != "stop" || len(actions[0]) != 1 {
			t.Errorf("stop action body=%+v want {action:stop}", actions)
		}
	})

	t.Run("start wraps errReplace only on 400", func(t *testing.T) {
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
		}{
			{"200 ok", http.StatusOK, `{"id":"pod-1","status":"STARTING"}`, false, false},
			{"400 host GPUs taken", http.StatusBadRequest, `{"detail":"not enough free GPUs on host"}`, true, true},
			{"401 unauthorized", http.StatusUnauthorized, `{"detail":"invalid token"}`, true, false},
			{"402 insufficient balance", http.StatusPaymentRequired, `{"detail":"insufficient balance"}`, true, false},
			{"409 quota conflict", http.StatusConflict, `{"code":"GPU_CONCURRENCY_EXCEEDED"}`, true, false},
			{"429 rate limited", http.StatusTooManyRequests, `{"detail":"rate limit"}`, true, false},
			{"500 server error", http.StatusInternalServerError, `{"detail":"internal error"}`, true, false},
			{"503 unavailable", http.StatusServiceUnavailable, `{"detail":"unavailable"}`, true, false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				mu.Lock()
				statusCode, respBody = tc.code, tc.body
				mu.Unlock()

				err := p.start("", &Model{ID: "m1"}, &deployment{ID: "pod-1"})
				if !tc.wantErr {
					if err != nil {
						t.Fatalf("unexpected error: %v", err)
					}
					if actionBody["action"] != "start" || len(actionBody) != 1 {
						t.Errorf("start body=%+v want {action:start}", actionBody)
					}
					return
				}
				if err == nil {
					t.Fatalf("expected error for HTTP %d", tc.code)
				}
				if errors.Is(err, errReplace) != tc.wantReplace {
					t.Errorf("HTTP %d: errors.Is(err, errReplace)=%v want %v (err=%v)", tc.code, errors.Is(err, errReplace), tc.wantReplace, err)
				}
				wantPrefix := "runpod " + strconv.Itoa(tc.code) + ": "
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
		for _, pth := range paths {
			if strings.Contains(pth, "network-volume") {
				t.Fatalf("remove touched network volume path %q", pth)
			}
		}
	})
}

func TestRunPodCatalogAndErrorFormat(t *testing.T) {
	var (
		mu         sync.Mutex
		countsHit  []int
		volLookups int
		failStatus int
		b200Avail  = "HIGH"
	)

	p, _ := newTestRunPodProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer rp-test-key" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		mu.Lock()
		fs := failStatus
		failStatus = 0
		mu.Unlock()
		if fs != 0 {
			w.WriteHeader(fs)
			_, _ = w.Write([]byte("  " + strings.Repeat("e", 350) + "  "))
			return
		}

		switch r.URL.Path {
		case "/network-volumes/vol-nl":
			mu.Lock()
			volLookups++
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "vol-nl", "name": "weights", "size": 300, "dataCenter": "EU-NL-1", "type": "STANDARD",
			})
		case "/catalog/gpus":
			q := r.URL.Query()
			if q.Get("include") != "AVAILABILITY" || q.Get("product") != "POD" || q.Get("cloud") != "SECURE" || q.Get("minCudaVersion") != "13.0" {
				t.Errorf("unexpected catalog query: %s", r.URL.RawQuery)
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			n, err := strconv.Atoi(q.Get("count"))
			if err != nil || n < 1 {
				t.Errorf("bad count=%q", q.Get("count"))
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			mu.Lock()
			countsHit = append(countsHit, n)
			availB200 := b200Avail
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
						"maxCount": map[string]any{"secure": 8}, "availability": availB200,
						"dataCenters": []map[string]any{
							{"id": "US-CA-2", "availability": availB200},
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

	// Dashboard catalog fetches counts 1,2,4,8, multiplies price & VRAM, sets Label, filters non-Secure/AMD/over-maxCount.
	dash, err := p.gpus("", nil, false)
	if err != nil {
		t.Fatalf("dashboard gpus: %v", err)
	}
	if !slices.Equal(countsHit, []int{1, 2, 4, 8}) {
		t.Fatalf("dashboard countsHit=%v want [1 2 4 8]", countsHit)
	}
	byName := map[string]gpuOption{}
	for _, g := range dash {
		byName[g.Name] = g
	}
	if g := byName["1xNVIDIA B300 SXM6 AC"]; g.Label != "1x B300" || g.MemoryGB != 288 || g.USDPerHour != 10.49 || !g.Available {
		t.Errorf("1xB300=%+v", g)
	}
	if g := byName["2xNVIDIA B200"]; g.Label != "2x B200" || g.MemoryGB != 360 || g.USDPerHour != 17.98 || !g.Available {
		t.Errorf("2xB200=%+v", g)
	}
	// B300 has maxCount.secure=4 so 8xB300 must be omitted, while 8xB200 is present.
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

	// Second non-fresh dashboard call hits cache (0 new HTTP calls).
	countsHit = nil
	if _, err := p.gpus("", nil, false); err != nil {
		t.Fatal(err)
	}
	if len(countsHit) != 0 {
		t.Errorf("cached gpus made calls for counts %v", countsHit)
	}

	// Provisioning for a model with a volume scopes availability to the volume's data center and only queries needed counts.
	m := &Model{
		ID:     "red-snow",
		Volume: "vol-nl",
		GPUs:   []string{"2xNVIDIA B200", "1xNVIDIA B300 SXM6 AC"},
	}
	scoped, err := p.gpus("", m, false)
	if err != nil {
		t.Fatalf("scoped cached gpus: %v", err)
	}
	if len(countsHit) != 0 || volLookups != 1 {
		t.Errorf("scoped cached: countsHit=%v volLookups=%d want [], 1", countsHit, volLookups)
	}
	scopedByName := map[string]gpuOption{}
	for _, g := range scoped {
		scopedByName[g.Name] = g
	}
	if !scopedByName["1xNVIDIA B300 SXM6 AC"].Available {
		t.Error("1xB300 should be available in EU-NL-1")
	}
	if scopedByName["2xNVIDIA B200"].Available {
		t.Error("2xB200 is NONE in EU-NL-1 (only HIGH in US-CA-2) and must be unavailable for vol-nl")
	}

	// fresh=true bypasses catalog cache and fetches only distinct counts in m.GPUs ([1, 2]), keeping cached volume DC.
	mu.Lock()
	b200Avail = "NONE"
	mu.Unlock()
	freshList, err := p.gpus("", m, true)
	if err != nil {
		t.Fatalf("fresh gpus: %v", err)
	}
	if !slices.Equal(countsHit, []int{1, 2}) || volLookups != 1 {
		t.Errorf("fresh scoped: countsHit=%v volLookups=%d want [1 2], 1", countsHit, volLookups)
	}
	if len(freshList) == 0 {
		t.Fatal("fresh list empty")
	}

	// The fresh fetch updated the cache: a subsequent non-fresh unscoped call observes B200 now NONE without re-fetching.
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

	// resetCache clears both catalog and volume DC caches.
	p.resetCache()
	countsHit = nil
	if _, err := p.gpus("", m, false); err != nil {
		t.Fatalf("after resetCache: %v", err)
	}
	if !slices.Equal(countsHit, []int{1, 2}) || volLookups != 2 {
		t.Errorf("after resetCache: countsHit=%v volLookups=%d want [1 2], 2", countsHit, volLookups)
	}

	// Error format trims and caps body at 300 bytes.
	mu.Lock()
	failStatus = http.StatusTooManyRequests
	mu.Unlock()
	_, err = p.gpus("", nil, true)
	if err == nil || !strings.HasPrefix(err.Error(), "runpod 429: ") || len(err.Error()) != len("runpod 429: ")+300 {
		t.Errorf("error format wrong (len=%d): %v", len(err.Error()), err)
	}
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
