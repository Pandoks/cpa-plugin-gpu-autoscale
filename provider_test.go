package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

// testHTTPDo is the shared test HTTP function (real net/http against an httptest.Server) matching
// the httpDoFunc signature providers carry, reusable by provider test files.
func testHTTPDo(ctx context.Context, _, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	req, err := http.NewRequestWithContext(ctx, method, rawURL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	for k, vals := range headers {
		for _, v := range vals {
			req.Header.Add(k, v)
		}
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	return &pluginapi.HTTPResponse{
		StatusCode: resp.StatusCode,
		Headers:    resp.Header,
		Body:       respBody,
	}, nil
}

func snapshotCredentials() (string, map[string]string) {
	credMu.RLock()
	defer credMu.RUnlock()
	cp := make(map[string]string, len(credVals))
	for k, v := range credVals {
		cp[k] = v
	}
	return credDir, cp
}

func restoreCredentials(dir string, vals map[string]string) {
	credMu.Lock()
	credDir = dir
	credVals = vals
	credMu.Unlock()
}

func snapshotProviders() (map[string]provider, []string) {
	providersMu.RLock()
	defer providersMu.RUnlock()
	byID := make(map[string]provider, len(providersByID))
	for k, v := range providersByID {
		byID[k] = v
	}
	return byID, slices.Clone(providerOrder)
}

func restoreProviders(byID map[string]provider, order []string) {
	providersMu.Lock()
	providersByID = byID
	providerOrder = order
	providersMu.Unlock()
}

type fakeProvider struct {
	pid        string
	plabel     string
	pcoldStart string

	mu          sync.Mutex
	depByModel  map[string]*deployment
	catalog     []gpuOption
	createFn    func(m *Model, gpu string) (*deployment, error)
	startFn     func(m *Model, dep *deployment) error
	stopFn      func(m *Model, dep *deployment) error
	removeFn    func(m *Model, deployID string) error
	starts      int
	stops       int
	removes     []string
	creates     []string
	lastCreated *Model
}

func (f *fakeProvider) id() string                          { return f.pid }
func (f *fakeProvider) label() string                       { return f.plabel }
func (f *fakeProvider) coldStart() string                   { return f.pcoldStart }
func (f *fakeProvider) validateCredential(raw string) error { return validateBearerKey(raw) }
func (f *fakeProvider) resetCache()                         {}

func (f *fakeProvider) status(_ string, models []*Model) (map[string]*deployment, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := map[string]*deployment{}
	for _, m := range models {
		if dep := f.depByModel[m.ID]; dep != nil {
			cp := *dep
			out[m.ID] = &cp
		}
	}
	return out, nil
}

func (f *fakeProvider) create(_ string, m *Model, gpu string) (*deployment, error) {
	f.mu.Lock()
	cp := *m
	f.lastCreated = &cp
	f.creates = append(f.creates, gpu)
	fn := f.createFn
	f.mu.Unlock()
	if fn != nil {
		return fn(m, gpu)
	}
	dep := &deployment{
		ID:       "dep-" + fmt.Sprintf("%d", len(f.creates)),
		Name:     m.DeployName,
		Status:   "deploying",
		Endpoint: "https://fake.example",
		GPU:      gpu,
	}
	f.mu.Lock()
	if f.depByModel == nil {
		f.depByModel = map[string]*deployment{}
	}
	f.depByModel[m.ID] = dep
	f.mu.Unlock()
	return dep, nil
}

func (f *fakeProvider) start(_ string, m *Model, dep *deployment) error {
	f.mu.Lock()
	f.starts++
	fn := f.startFn
	f.mu.Unlock()
	if fn != nil {
		return fn(m, dep)
	}
	f.mu.Lock()
	if cur := f.depByModel[m.ID]; cur != nil {
		cur.Status = "deploying"
	}
	f.mu.Unlock()
	return nil
}

func (f *fakeProvider) stop(_ string, m *Model, dep *deployment) error {
	f.mu.Lock()
	f.stops++
	fn := f.stopFn
	f.mu.Unlock()
	if fn != nil {
		return fn(m, dep)
	}
	return nil
}

func (f *fakeProvider) remove(_ string, m *Model, deployID string) error {
	f.mu.Lock()
	f.removes = append(f.removes, deployID)
	fn := f.removeFn
	if f.depByModel != nil {
		delete(f.depByModel, m.ID)
	}
	f.mu.Unlock()
	if fn != nil {
		return fn(m, deployID)
	}
	return nil
}

func (f *fakeProvider) gpus(_ string, _ *Model, _ bool) ([]gpuOption, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.catalog), nil
}

func (f *fakeProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	return selfHostedUpstream(m, anthropic)
}

func TestAutoscaleTransitions(t *testing.T) {
	origStore := modelStore
	origProvs, origOrder := snapshotProviders()
	origDir, origCreds := snapshotCredentials()
	t.Cleanup(func() {
		modelStore = origStore
		restoreProviders(origProvs, origOrder)
		restoreCredentials(origDir, origCreds)
	})

	setup := func(t *testing.T, fp *fakeProvider, m *Model) *store {
		t.Helper()
		s := newTestStore(t)
		s.idLocks = map[string]*sync.Mutex{}
		modelStore = s
		registerProvider(fp)
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}
		return s
	}

	t.Run("create on first use persists name key and gpu before provider create", func(t *testing.T) {
		var diskBeforeCreate []*Model
		var s *store
		fp := &fakeProvider{
			pid:        "fake-cloud",
			plabel:     "FakeCloud",
			pcoldStart: "~3 min",
			catalog: []gpuOption{
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
			},
		}
		fp.createFn = func(m *Model, gpu string) (*deployment, error) {
			raw, err := os.ReadFile(s.path)
			if err != nil {
				t.Fatalf("read state during create: %v", err)
			}
			if err := json.Unmarshal(raw, &diskBeforeCreate); err != nil {
				t.Fatalf("unmarshal state during create: %v", err)
			}
			return &deployment{
				ID:       "pod-99",
				Name:     m.DeployName,
				Status:   "deploying",
				Endpoint: "https://pod-99.fake.example",
				GPU:      gpu,
			}, nil
		}
		s = setup(t, fp, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"2xB200", "1xB300"}, Context: 32768, DiskGB: 300})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		// Picked cheapest GPU first.
		if len(fp.creates) != 1 || fp.creates[0] != "1xB300" {
			t.Fatalf("creates=%v want [1xB300]", fp.creates)
		}
		// Persisted before create was called.
		if len(diskBeforeCreate) != 1 || diskBeforeCreate[0].DeployName == "" || len(diskBeforeCreate[0].EndpointKey) != 64 || diskBeforeCreate[0].GPU != "1xB300" || diskBeforeCreate[0].DeployID != "" {
			t.Fatalf("pre-create state wrong: %+v", diskBeforeCreate)
		}
		// Post-create persisted deploy id and endpoint, keeping the same endpoint key.
		after, _ := s.get("m1")
		if after.DeployID != "pod-99" || after.Endpoint != "https://pod-99.fake.example" || after.EndpointKey != diskBeforeCreate[0].EndpointKey {
			t.Fatalf("post-create model wrong: %+v", after)
		}

		// Warming-up error uses provider-specific cold-start string.
		fp.depByModel = map[string]*deployment{"m1": {ID: "pod-99", Name: after.DeployName, Status: "initializing", GPU: "1xB300"}}
		_, _, _, _, _, errResp := prepareUpstream(&executorRequest{ExecutorRequest: pluginapi.ExecutorRequest{Model: "m1", SourceFormat: "openai", Payload: []byte(`{"messages":[]}`)}})
		var env pluginabi.Envelope
		_ = json.Unmarshal(errResp, &env)
		if env.Error == nil || env.Error.Code != "warming_up" || !strings.Contains(env.Error.Message, "~3 min") {
			t.Fatalf("warming_up envelope=%+v want cold start ~3 min", env.Error)
		}
	})

	t.Run("restart when stopped on cheapest GPU", func(t *testing.T) {
		fp := &fakeProvider{
			pid:        "fake-cloud",
			plabel:     "FakeCloud",
			pcoldStart: "~3 min",
			catalog:    []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
			depByModel: map[string]*deployment{"m1": {ID: "pod-1", Name: "m1-abc", Status: "stopped", GPU: "1xB300"}},
		}
		setup(t, fp, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "pod-1", DeployName: "m1-abc", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if fp.starts != 1 || len(fp.removes) != 0 || len(fp.creates) != 0 {
			t.Errorf("expected in-place restart: starts=%d removes=%v creates=%v", fp.starts, fp.removes, fp.creates)
		}
	})

	t.Run("errReplace removes and recreates without marking GPU failed", func(t *testing.T) {
		fp := &fakeProvider{
			pid:        "fake-cloud",
			plabel:     "FakeCloud",
			pcoldStart: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-old", Name: "m1-old", Status: "stopped", GPU: "1xB300"}},
			startFn: func(*Model, *deployment) error {
				return fmt.Errorf("host GPUs taken: %w", errReplace)
			},
		}
		s := setup(t, fp, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-old", DeployName: "m1-old", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fp.removes) != 1 || fp.removes[0] != "pod-old" {
			t.Errorf("removes=%v want [pod-old]", fp.removes)
		}
		if len(fp.creates) != 1 || fp.creates[0] != "1xB300" {
			t.Errorf("creates=%v want [1xB300] (same GPU type retried on fresh host)", fp.creates)
		}
		if s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("errReplace must NOT mark the GPU as failed")
		}
	})

	t.Run("failed deployment marks GPU failed and moves to next GPU", func(t *testing.T) {
		fp := &fakeProvider{
			pid:        "fake-cloud",
			plabel:     "FakeCloud",
			pcoldStart: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-bad", Name: "m1-bad", Status: "failed", FailReason: "OOM", GPU: "1xB300"}},
		}
		s := setup(t, fp, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-bad", DeployName: "m1-bad", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fp.removes) != 1 || fp.removes[0] != "pod-bad" {
			t.Errorf("removes=%v want [pod-bad]", fp.removes)
		}
		if len(fp.creates) != 1 || fp.creates[0] != "2xB200" {
			t.Errorf("creates=%v want [2xB200]", fp.creates)
		}
		if !s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("failed GPU should be marked recently failed")
		}
	})

	t.Run("changing provider deletes old deployment via old provider", func(t *testing.T) {
		oldProv := &fakeProvider{pid: "fake-old", plabel: "FakeOld", pcoldStart: "~1 min"}
		newProv := &fakeProvider{pid: "fake-new", plabel: "FakeNew", pcoldStart: "~2 min"}
		registerProvider(newProv)
		setup(t, oldProv, &Model{ID: "m1", Provider: "fake-old", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "old-dep-1", DeployName: "m1-old", GPU: "1xB300"})

		editBody := `{"id":"m1","provider":"fake-new","hf_repo":"O/M","gpus":["1xB300"],"context":32768,"disk_gb":300}`
		resp := updateModelResponse("", []byte(editBody))
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("update failed: %d %s", resp.StatusCode, resp.Body)
		}
		if len(oldProv.removes) != 1 || oldProv.removes[0] != "old-dep-1" {
			t.Errorf("old provider removes=%v want [old-dep-1]", oldProv.removes)
		}
		if len(newProv.removes) != 0 {
			t.Errorf("new provider should not be called for delete: %v", newProv.removes)
		}
	})
}

func TestBuildRuntimeVLLMAndSGLang(t *testing.T) {
	vllmModel := &Model{
		ID:                "red-snow",
		Provider:          providerRunPod,
		Runtime:           runtimeVLLM,
		HFRepo:            "Pandoks/Model",
		Revision:          "rev123",
		Context:           131072,
		MaxBatchSize:      32,
		Quantization:      "modelopt_fp4",
		ToolParser:        "glm47",
		ReasoningParser:   "glm45",
		EnableThinking:    true,
		GenerationConfig:  map[string]any{"presence_penalty": 1.5},
		SpeculativeConfig: map[string]any{"method": "dflash", "num_speculative_tokens": 8},
		ExtraArgs:         []string{"--tokenizer-mode", "auto"},
		EndpointKey:       "tok-vllm",
	}
	vllm := buildRuntime(vllmModel, 2, "/workspace/.cache")
	if vllm.Image != defaultVLLMImage {
		t.Errorf("vllm image=%q want %q", vllm.Image, defaultVLLMImage)
	}
	if !slices.Equal(vllm.Entrypoint, []string{"vllm", "serve"}) {
		t.Errorf("vllm entrypoint=%v", vllm.Entrypoint)
	}
	if vllm.Env["HF_HOME"] != "/workspace/.cache/huggingface" {
		t.Errorf("vllm env=%v", vllm.Env)
	}
	wantVLLMArgs := []string{
		"Pandoks/Model",
		"--revision", "rev123",
		"--tensor-parallel-size", "2",
		"--max-model-len", "131072",
		"--max-num-seqs", "32",
		"--quantization", "modelopt_fp4",
		"--enable-auto-tool-choice", "--tool-call-parser", "glm47",
		"--reasoning-parser", "glm45",
		"--default-chat-template-kwargs", `{"enable_thinking":true}`,
		"--override-generation-config", `{"presence_penalty":1.5}`,
		"--speculative-config", `{"method":"dflash","num_speculative_tokens":8}`,
		"--host", "0.0.0.0",
		"--port", "8000",
		"--served-model-name", "red-snow",
		"--api-key", "tok-vllm",
		"--tokenizer-mode", "auto",
	}
	if !slices.Equal(vllm.Args, wantVLLMArgs) {
		t.Errorf("vllm args:\ngot:  %q\nwant: %q", vllm.Args, wantVLLMArgs)
	}
	if slices.Contains(vllm.Args, "--kv-cache-dtype") {
		t.Error("vllm should not set a default --kv-cache-dtype")
	}

	sglangModel := &Model{
		ID:              "red-snow",
		Provider:        providerNebius,
		Runtime:         runtimeSGLang,
		Image:           "lmsysorg/sglang:v0.5.20-cu130",
		HFRepo:          "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop",
		Revision:        "c79c32",
		Context:         1048576,
		MaxBatchSize:    16,
		Quantization:    "modelopt_fp4",
		ToolParser:      "glm47",
		ReasoningParser: "glm45",
		EnableThinking:  true,
		ExtraArgs:       []string{"--attention-backend", "dsa", "--disable-cuda-graph"},
		EndpointKey:     "tok-sglang",
	}
	sglang := buildRuntime(sglangModel, 1, "/mnt/cache")
	if sglang.Image != "lmsysorg/sglang:v0.5.20-cu130" {
		t.Errorf("sglang image override=%q", sglang.Image)
	}
	if !slices.Equal(sglang.Entrypoint, []string{"python3", "-m", "sglang.launch_server"}) {
		t.Errorf("sglang entrypoint=%v", sglang.Entrypoint)
	}
	if sglang.Env["HF_HOME"] != "/mnt/cache/huggingface" {
		t.Errorf("sglang env=%v", sglang.Env)
	}
	wantSGLangArgs := []string{
		"--model-path", "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop",
		"--revision", "c79c32",
		"--tp-size", "1",
		"--context-length", "1048576",
		"--max-running-requests", "16",
		"--quantization", "modelopt_fp4",
		"--tool-call-parser", "glm47",
		"--reasoning-parser", "glm45",
		"--default-chat-template-kwargs", `{"enable_thinking":true}`,
		"--host", "0.0.0.0",
		"--port", "8000",
		"--served-model-name", "red-snow",
		"--api-key", "tok-sglang",
		"--attention-backend", "dsa", "--disable-cuda-graph",
	}
	if !slices.Equal(sglang.Args, wantSGLangArgs) {
		t.Errorf("sglang args:\ngot:  %q\nwant: %q", sglang.Args, wantSGLangArgs)
	}
	for _, forbidden := range []string{"--enable-auto-tool-choice", "--override-generation-config", "--speculative-config", "--kv-cache-dtype"} {
		if slices.Contains(sglang.Args, forbidden) {
			t.Errorf("sglang args must not contain %s", forbidden)
		}
	}

	// Self-hosted upstream uses endpoint + /v1/chat/completions or /v1/messages, Bearer endpoint_key, and model ID.
	sglangModel.Endpoint = "https://pod-1-8000.proxy.runpod.net/"
	uOAI, hOAI, mOAI := selfHostedUpstream(sglangModel, false)
	if uOAI != "https://pod-1-8000.proxy.runpod.net/v1/chat/completions" || mOAI != "red-snow" || hOAI["Authorization"][0] != "Bearer tok-sglang" {
		t.Errorf("self-hosted openai upstream=(%q,%v,%q)", uOAI, hOAI, mOAI)
	}
	uAnth, hAnth, mAnth := selfHostedUpstream(sglangModel, true)
	if uAnth != "https://pod-1-8000.proxy.runpod.net/v1/messages" || mAnth != "red-snow" || hAnth["Authorization"][0] != "Bearer tok-sglang" || hAnth["anthropic-version"][0] != "2023-06-01" {
		t.Errorf("self-hosted anthropic upstream=(%q,%v,%q)", uAnth, hAnth, mAnth)
	}
}

func TestProbeReadyAndCache(t *testing.T) {
	var hits atomic.Int32
	var status atomic.Int32
	var hang atomic.Bool
	status.Store(http.StatusServiceUnavailable)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if r.URL.Path != "/v1/models" || r.Header.Get("Authorization") != "Bearer secret-tok" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		if hang.Load() {
			<-r.Context().Done()
			return
		}
		w.WriteHeader(int(status.Load()))
	}))
	defer srv.Close()

	if probeReady(testHTTPDo, "", srv.URL, "secret-tok", 200*time.Millisecond) {
		t.Fatal("503 should not be ready")
	}

	hang.Store(true)
	start := time.Now()
	if probeReady(testHTTPDo, "", srv.URL, "secret-tok", 80*time.Millisecond) {
		t.Fatal("hanging probe should return false on timeout")
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("probe took %v, expected bounded timeout near 80ms", elapsed)
	}

	hang.Store(false)
	status.Store(http.StatusOK)
	var cache readinessCache
	cache.ttl = 5 * time.Second
	before := hits.Load()
	if !cache.check(testHTTPDo, "", "dep-1", srv.URL, "secret-tok") {
		t.Fatal("200 should be ready")
	}
	if !cache.check(testHTTPDo, "", "dep-1", srv.URL, "secret-tok") {
		t.Fatal("cached check should stay ready")
	}
	if got := hits.Load() - before; got != 1 {
		t.Errorf("cache made %d probes, want 1", got)
	}

	// Dropping cache forces a fresh probe.
	status.Store(http.StatusServiceUnavailable)
	cache.drop("dep-1")
	if cache.check(testHTTPDo, "", "dep-1", srv.URL, "secret-tok") {
		t.Fatal("dropped cache should re-probe and observe 503")
	}
}

func TestDeepInfraProviderHTTP(t *testing.T) {
	origDir, origCreds := snapshotCredentials()
	t.Cleanup(func() { restoreCredentials(origDir, origCreds) })

	var (
		mu             sync.Mutex
		gpuFetches     int
		lastCreateBody map[string]any
		requests       []string
		failNext       int
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requests = append(requests, r.Method+" "+r.URL.Path)
		errStatus := failNext
		failNext = 0
		mu.Unlock()

		if r.Header.Get("Authorization") != "Bearer di-test-key" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte("invalid token"))
			return
		}
		if errStatus != 0 {
			w.WriteHeader(errStatus)
			_, _ = w.Write([]byte("  " + strings.Repeat("x", 350) + "  "))
			return
		}

		switch {
		case r.Method == "GET" && r.URL.Path == "/deploy/list":
			_ = json.NewEncoder(w).Encode([]map[string]any{
				{"deploy_id": "dep-1", "model_name": "Pandoks/flash-1", "status": "running", "updated_at": "2026-11-06T19:56:00Z"},
				{"deploy_id": "dep-gone", "model_name": "Pandoks/gone-1", "status": "deleting"},
				{"deploy_id": "dep-foreign", "model_name": "other/flash", "status": "running"},
			})
		case r.Method == "POST" && r.URL.Path == "/deploy/llm":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			lastCreateBody = body
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"deploy_id":  "dep-new",
				"model_name": "Pandoks/" + body["model_name"].(string),
				"status":     "deploying",
			})
		case r.Method == "POST" && (r.URL.Path == "/deploy/dep-1/start" || r.URL.Path == "/deploy/dep-1/stop"):
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		case r.Method == "DELETE" && r.URL.Path == "/deploy/dep-1":
			w.WriteHeader(http.StatusOK)
		case r.Method == "DELETE" && r.URL.Path == "/deploy/dep-missing":
			w.WriteHeader(http.StatusNotFound)
		case r.Method == "GET" && r.URL.Path == "/deploy/llm/gpu_availability":
			mu.Lock()
			gpuFetches++
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"gpus": []map[string]any{
					{"gpu_config": "1xH200-141GB", "usd_per_hour": 2.69, "available": true},
					{"gpu_config": "1xB300-270GB", "usd_per_hour": 4.89, "available": false},
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	p := &deepInfraProvider{baseURL: srv.URL, do: testHTTPDo}

	// Missing credential makes zero HTTP calls and returns the exact missing-key message.
	restoreCredentials(t.TempDir(), map[string]string{})
	if _, err := p.status("", []*Model{{ID: "flash", DeployID: "dep-1"}}); err == nil || err.Error() != "DeepInfra API key not configured" {
		t.Fatalf("missing-key status err=%v", err)
	}
	if _, err := p.gpus("", nil, true); err == nil || err.Error() != "DeepInfra API key not configured" {
		t.Fatalf("missing-key gpus err=%v", err)
	}
	if len(requests) != 0 {
		t.Fatalf("made HTTP calls with no key: %v", requests)
	}

	restoreCredentials(t.TempDir(), map[string]string{providerDeepInfra: "di-test-key"})

	// Status matches exact deploy id/name, ignores deleting and foreign suffix.
	deps, err := p.status("", []*Model{
		{ID: "flash", DeployID: "dep-1", DeployName: "Pandoks/flash-1"},
		{ID: "by-name", DeployName: "Pandoks/flash-1"},
		{ID: "gone", DeployID: "dep-gone"},
		{ID: "unprovisioned"},
	})
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if deps["flash"] == nil || deps["flash"].ID != "dep-1" || deps["flash"].Status != "running" {
		t.Errorf("flash dep=%+v", deps["flash"])
	}
	if deps["by-name"] == nil || deps["by-name"].ID != "dep-1" {
		t.Errorf("by-name dep=%+v", deps["by-name"])
	}
	if deps["gone"] != nil || deps["unprovisioned"] != nil {
		t.Errorf("gone/unprovisioned should not match: %+v", deps)
	}

	// Create payload includes extra_args and returns normalized deployment.
	m := &Model{
		ID: "flash", Provider: providerDeepInfra, HFRepo: "O/M", Context: 32768,
		MaxBatchSize: 64, DeployName: "flash-xyz", ExtraArgs: []string{"--enable-prefix-caching"},
	}
	created, err := p.create("", m, "1xH200-141GB")
	if err != nil || created.ID != "dep-new" || created.Name != "Pandoks/flash-xyz" || created.Status != "deploying" {
		t.Fatalf("create=(%+v,%v)", created, err)
	}
	if lastCreateBody["model_name"] != "flash-xyz" || lastCreateBody["gpu"] != "H200-141GB" {
		t.Errorf("create body=%+v", lastCreateBody)
	}
	if ea, _ := lastCreateBody["extra_args"].([]any); len(ea) != 1 || ea[0] != "--enable-prefix-caching" {
		t.Errorf("create extra_args=%v", lastCreateBody["extra_args"])
	}

	// Start, stop, remove (including 404 = already gone success).
	if err := p.start("", m, &deployment{ID: "dep-1"}); err != nil {
		t.Errorf("start: %v", err)
	}
	if err := p.stop("", m, &deployment{ID: "dep-1"}); err != nil {
		t.Errorf("stop: %v", err)
	}
	if err := p.remove("", m, "dep-1"); err != nil {
		t.Errorf("remove: %v", err)
	}
	if err := p.remove("", m, "dep-missing"); err != nil {
		t.Errorf("remove 404 should succeed: %v", err)
	}

	// GPU catalog caches when fresh=false and bypasses cache when fresh=true.
	gpus, err := p.gpus("", nil, false)
	if err != nil || len(gpus) != 2 || gpus[0].Name != "1xH200-141GB" || gpus[0].USDPerHour != 2.69 || !gpus[0].Available {
		t.Fatalf("gpus=(%+v,%v)", gpus, err)
	}
	if _, err := p.gpus("", nil, false); err != nil {
		t.Fatal(err)
	}
	if gpuFetches != 1 {
		t.Errorf("gpuFetches=%d want 1 (cached)", gpuFetches)
	}
	if _, err := p.gpus("", nil, true); err != nil {
		t.Fatal(err)
	}
	if gpuFetches != 2 {
		t.Errorf("gpuFetches=%d want 2 (fresh)", gpuFetches)
	}

	// Error format trims and caps body at 300 bytes.
	mu.Lock()
	failNext = http.StatusTooManyRequests
	mu.Unlock()
	_, err = p.gpus("", nil, true)
	if err == nil || !strings.HasPrefix(err.Error(), "deepinfra 429: ") || len(err.Error()) != len("deepinfra 429: ")+300 {
		t.Errorf("unexpected error format (len=%d): %v", len(err.Error()), err)
	}

	// Upstream URLs, headers, and model name.
	m.DeployName = "Pandoks/flash-xyz"
	uOpenAI, hOpenAI, modelOpenAI := p.upstream(m, false)
	if uOpenAI != srv.URL+"/v1/openai/chat/completions" || modelOpenAI != "Pandoks/flash-xyz" || hOpenAI["Authorization"][0] != "Bearer di-test-key" {
		t.Errorf("openai upstream=(%q,%v,%q)", uOpenAI, hOpenAI, modelOpenAI)
	}
	uClaude, hClaude, modelClaude := p.upstream(m, true)
	if uClaude != srv.URL+"/anthropic/v1/messages" || modelClaude != "Pandoks/flash-xyz" || hClaude["anthropic-version"][0] != "2023-06-01" {
		t.Errorf("claude upstream=(%q,%v,%q)", uClaude, hClaude, modelClaude)
	}
}

func TestPluginProviderIdentityAndModelOwnedBy(t *testing.T) {
	origStore := modelStore
	t.Cleanup(func() { modelStore = origStore })

	s := newTestStore(t)
	modelStore = s
	_ = s.add(&Model{ID: "di-m", Provider: providerDeepInfra, HFRepo: "O/A", GPUs: []string{"1xH200-141GB"}, Context: 1024})
	_ = s.add(&Model{ID: "rp-m", Provider: providerRunPod, HFRepo: "O/B", GPUs: []string{"1xNVIDIA B300 SXM6 AC"}, Context: 1024, DiskGB: 300})

	var idEnv pluginabi.Envelope
	_ = json.Unmarshal(handleExecutorIdentifier(), &idEnv)
	var idRes map[string]string
	_ = json.Unmarshal(idEnv.Result, &idRes)
	if idRes["identifier"] != "gpu-autoscale" {
		t.Errorf("executor identifier=%q want gpu-autoscale", idRes["identifier"])
	}

	var staticEnv pluginabi.Envelope
	_ = json.Unmarshal(handleModelStatic(), &staticEnv)
	var staticRes pluginapi.ModelResponse
	_ = json.Unmarshal(staticEnv.Result, &staticRes)
	if staticRes.Provider != "gpu-autoscale" {
		t.Errorf("model.static provider=%q want gpu-autoscale", staticRes.Provider)
	}
	ownedBy := map[string]string{}
	for _, info := range staticRes.Models {
		ownedBy[info.ID] = info.OwnedBy
	}
	if ownedBy["di-m"] != providerDeepInfra || ownedBy["rp-m"] != providerRunPod {
		t.Errorf("ownedBy=%v want deepinfra/runpod", ownedBy)
	}
	for _, id := range []string{providerDeepInfra, providerRunPod, providerNebius} {
		if _, err := lookupProvider(id); err != nil {
			t.Errorf("provider %s not registered: %v", id, err)
		}
	}
}
