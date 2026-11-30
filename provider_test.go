package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func testClientHTTPDo(client *http.Client, ctx context.Context, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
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
	resp, err := client.Do(req)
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

func testHTTPDo(ctx context.Context, _, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
	return testClientHTTPDo(http.DefaultClient, ctx, method, rawURL, headers, body)
}

func snapshotCredentials() (string, map[string]string) {
	credentialsMu.RLock()
	defer credentialsMu.RUnlock()
	copied := make(map[string]string, len(credentials))
	for k, v := range credentials {
		copied[k] = v
	}
	return credentialsDir, copied
}

func restoreCredentials(dir string, saved map[string]string) {
	credentialsMu.Lock()
	credentialsDir = dir
	credentials = saved
	credentialsMu.Unlock()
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

func isolateTestGlobals(t *testing.T) {
	t.Helper()
	origStore := modelStore
	origConfig := getConfig()
	origProviders, origOrder := snapshotProviders()
	origDir, origCredentials := snapshotCredentials()
	t.Cleanup(func() {
		modelStore = origStore
		restoreConfig(origConfig)
		restoreProviders(origProviders, origOrder)
		restoreCredentials(origDir, origCredentials)
	})
}

type fakeProvider struct {
	providerID    string
	providerLabel string
	coldStartText string

	mu         sync.Mutex
	depByModel map[string]*deployment
	catalog    []gpuOption
	statusFn   func(models []*Model) (map[string]*deployment, error)
	createFn   func(m *Model, gpu string) (*deployment, error)
	startFn    func(m *Model, dep *deployment) error
	removeFn   func(m *Model, deployID string) error
	starts     int
	stopped    []string
	removes    []string
	creates    []string
}

func (f *fakeProvider) id() string                          { return f.providerID }
func (f *fakeProvider) label() string                       { return f.providerLabel }
func (f *fakeProvider) coldStart() string                   { return f.coldStartText }
func (f *fakeProvider) validateCredential(raw string) error { return validateBearerKey(raw) }
func (f *fakeProvider) resetCache()                         {}

func (f *fakeProvider) status(_ string, models []*Model) (map[string]*deployment, error) {
	f.mu.Lock()
	fn := f.statusFn
	f.mu.Unlock()
	if fn != nil {
		return fn(models)
	}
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
	f.creates = append(f.creates, gpu)
	count := len(f.creates)
	fn := f.createFn
	f.mu.Unlock()
	if fn != nil {
		return fn(m, gpu)
	}
	dep := &deployment{
		ID:       fmt.Sprintf("dep-%d", count),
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
	f.stopped = append(f.stopped, dep.ID)
	if cur := f.depByModel[m.ID]; cur != nil {
		cur.Status = "stopped"
	}
	f.mu.Unlock()
	return nil
}

func (f *fakeProvider) remove(_ string, m *Model, deployID string) error {
	f.mu.Lock()
	f.removes = append(f.removes, deployID)
	fn := f.removeFn
	f.mu.Unlock()
	if fn != nil {
		return fn(m, deployID)
	}
	f.mu.Lock()
	if f.depByModel != nil {
		delete(f.depByModel, m.ID)
	}
	f.mu.Unlock()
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
	isolateTestGlobals(t)

	setup := func(t *testing.T, fake *fakeProvider, m *Model) *store {
		t.Helper()
		s := newTestStore(t)
		modelStore = s
		registerProvider(fake)
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}
		return s
	}

	t.Run("create on first use persists name key and gpu before provider create", func(t *testing.T) {
		var diskBeforeCreate []*Model
		var s *store
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
			},
		}
		fake.createFn = func(m *Model, gpu string) (*deployment, error) {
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
		s = setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"2xB200", "1xB300"}, Context: 32768, DiskGB: 300})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fake.creates) != 1 || fake.creates[0] != "1xB300" {
			t.Fatalf("creates=%v want [1xB300]", fake.creates)
		}
		if len(diskBeforeCreate) != 1 || diskBeforeCreate[0].DeployName == "" || len(diskBeforeCreate[0].EndpointKey) != 64 || diskBeforeCreate[0].GPU != "1xB300" || diskBeforeCreate[0].DeployID != "" {
			t.Fatalf("pre-create state wrong: %+v", diskBeforeCreate)
		}
		after, _ := s.get("m1")
		if after.DeployID != "pod-99" || after.Endpoint != "https://pod-99.fake.example" || after.EndpointKey != diskBeforeCreate[0].EndpointKey {
			t.Fatalf("post-create model wrong: %+v", after)
		}

		fake.depByModel = map[string]*deployment{"m1": {ID: "pod-99", Name: after.DeployName, Status: "initializing", GPU: "1xB300"}}
		_, _, _, _, _, errResp := prepareUpstream(&executorRequest{ExecutorRequest: pluginapi.ExecutorRequest{Model: "m1", SourceFormat: "openai", Payload: []byte(`{"messages":[]}`)}})
		var env pluginabi.Envelope
		_ = json.Unmarshal(errResp, &env)
		if env.Error == nil || env.Error.Code != "warming_up" || !strings.Contains(env.Error.Message, "~3 min") {
			t.Fatalf("warming_up envelope=%+v want cold start ~3 min", env.Error)
		}
	})

	t.Run("restart when stopped on cheapest GPU", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
			depByModel:    map[string]*deployment{"m1": {ID: "pod-1", Name: "m1-abc", Status: "stopped", GPU: "1xB300"}},
		}
		setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "pod-1", DeployName: "m1-abc", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if fake.starts != 1 || len(fake.removes) != 0 || len(fake.creates) != 0 {
			t.Errorf("expected in-place restart: starts=%d removes=%v creates=%v", fake.starts, fake.removes, fake.creates)
		}
	})

	t.Run("errReplace removes and recreates without marking GPU failed", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-old", Name: "m1-old", Status: "stopped", GPU: "1xB300"}},
			startFn: func(*Model, *deployment) error {
				return &startDispositionError{err: errors.New("host GPUs taken"), target: errReplace}
			},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-old", DeployName: "m1-old", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fake.removes) != 1 || fake.removes[0] != "pod-old" {
			t.Errorf("removes=%v want [pod-old]", fake.removes)
		}
		if len(fake.creates) != 1 || fake.creates[0] != "1xB300" {
			t.Errorf("creates=%v want [1xB300] (same GPU type retried on fresh host)", fake.creates)
		}
		if s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("errReplace must NOT mark the GPU as failed")
		}
	})

	t.Run("errKeepDeployment keeps stopped deployment and reports error without marking GPU failed", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-old", Name: "m1-old", Status: "stopped", GPU: "1xB300"}},
			startFn: func(*Model, *deployment) error {
				return &startDispositionError{
					err:    providerError("fake-cloud", http.StatusTooManyRequests, []byte("rate limit")),
					target: errKeepDeployment,
				}
			},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-old", DeployName: "m1-old", GPU: "1xB300"})

		_, err := ensureRunning("", "m1")
		if err == nil || err.Error() != "fake-cloud 429: rate limit" {
			t.Fatalf("ensureRunning err=%v want fake-cloud 429: rate limit", err)
		}
		if len(fake.removes) != 0 || len(fake.creates) != 0 {
			t.Errorf("removes=%v creates=%v want none", fake.removes, fake.creates)
		}
		if s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("errKeepDeployment must not mark GPU failed")
		}
	})

	t.Run("non-errReplace start failure marks GPU failed and moves to next GPU", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-old", Name: "m1-old", Status: "stopped", GPU: "1xB300"}},
			startFn: func(*Model, *deployment) error {
				return providerError("fake-cloud", http.StatusServiceUnavailable, []byte("no capacity"))
			},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-old", DeployName: "m1-old", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if !slices.Equal(fake.removes, []string{"pod-old"}) {
			t.Errorf("removes=%v want [pod-old]", fake.removes)
		}
		if !slices.Equal(fake.creates, []string{"2xB200"}) {
			t.Errorf("creates=%v want [2xB200]", fake.creates)
		}
		if !s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("failed GPU should be marked recently failed")
		}
	})

	t.Run("non-errReplace start failure keeps stopped deployment when no GPU remains", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
			depByModel:    map[string]*deployment{"m1": {ID: "pod-old", Name: "m1-old", Status: "stopped", GPU: "1xB300"}},
			startFn: func(*Model, *deployment) error {
				return providerError("fake-cloud", http.StatusServiceUnavailable, []byte("no capacity"))
			},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "pod-old", DeployName: "m1-old", GPU: "1xB300"})

		_, err := ensureRunning("", "m1")
		if !errors.Is(err, errNoGPU) {
			t.Fatalf("ensureRunning err=%v want errNoGPU", err)
		}
		if len(fake.removes) != 0 || len(fake.creates) != 0 {
			t.Errorf("expected stopped deployment kept: removes=%v creates=%v", fake.removes, fake.creates)
		}
		if !s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("failed GPU should be marked recently failed")
		}
	})

	t.Run("async start failure marks GPU failed and replaces onto next GPU", func(t *testing.T) {
		now := time.Now().Unix()
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{
				"m1": {ID: "pod-old", Name: "m1-old", Status: "stopped", FailReason: "no capacity", UpdatedAt: now, GPU: "1xB300"},
			},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-old", DeployName: "m1-old", GPU: "1xB300"})
		s.markRunning("m1", now-30)

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if fake.starts != 0 {
			t.Errorf("starts=%d want 0 after async start failure", fake.starts)
		}
		if !slices.Equal(fake.removes, []string{"pod-old"}) || !slices.Equal(fake.creates, []string{"2xB200"}) {
			t.Errorf("removes=%v creates=%v want [pod-old]/[2xB200]", fake.removes, fake.creates)
		}
		if !s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("async-failed GPU should be marked recently failed")
		}
	})

	t.Run("stopped deployment on pricier GPU is replaced onto cheaper available GPU", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-pricy", Name: "m1-pricy", Status: "stopped", GPU: "2xB200"}},
		}
		setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-pricy", DeployName: "m1-pricy", GPU: "2xB200"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if fake.starts != 0 {
			t.Errorf("starts=%d want 0 when cheaper GPU is available", fake.starts)
		}
		if !slices.Equal(fake.removes, []string{"pod-pricy"}) || !slices.Equal(fake.creates, []string{"1xB300"}) {
			t.Errorf("removes=%v creates=%v want [pod-pricy]/[1xB300]", fake.removes, fake.creates)
		}
	})

	t.Run("createOn unlinks when every GPU fails with HTTP error", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			createFn: func(_ *Model, gpu string) (*deployment, error) {
				return nil, providerError("fake-cloud", http.StatusServiceUnavailable, []byte("out of "+gpu))
			},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300})

		if _, err := ensureRunning("", "m1"); err == nil {
			t.Fatal("expected error when every GPU fails")
		}
		if !slices.Equal(fake.creates, []string{"1xB300", "2xB200"}) {
			t.Errorf("creates=%v want [1xB300 2xB200]", fake.creates)
		}
		stored, _ := s.get("m1")
		if stored.DeployID != "" || stored.DeployName != "" || stored.GPU != "" || stored.Endpoint != "" || stored.EndpointKey != "" {
			t.Fatalf("model linkage not cleared after all creates rejected: %+v", stored)
		}
		reloaded := newTestStore(t)
		reloaded.load(s.path)
		diskModel, _ := reloaded.get("m1")
		if diskModel.DeployName != "" || diskModel.GPU != "" || diskModel.EndpointKey != "" {
			t.Fatalf("disk linkage not cleared after all creates rejected: %+v", diskModel)
		}
	})

	t.Run("failed deployment marks GPU failed and moves to next GPU", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
			depByModel: map[string]*deployment{"m1": {ID: "pod-bad", Name: "m1-bad", Status: "failed", FailReason: "OOM", GPU: "1xB300"}},
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300, DeployID: "pod-bad", DeployName: "m1-bad", GPU: "1xB300"})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fake.removes) != 1 || fake.removes[0] != "pod-bad" {
			t.Errorf("removes=%v want [pod-bad]", fake.removes)
		}
		if len(fake.creates) != 1 || fake.creates[0] != "2xB200" {
			t.Errorf("creates=%v want [2xB200]", fake.creates)
		}
		if !s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("failed GPU should be marked recently failed")
		}
	})

	t.Run("changing provider deletes old deployment via old provider and clears linkage", func(t *testing.T) {
		oldProvider := &fakeProvider{providerID: "fake-old", providerLabel: "FakeOld", coldStartText: "~1 min"}
		newProvider := &fakeProvider{providerID: "fake-new", providerLabel: "FakeNew", coldStartText: "~2 min"}
		registerProvider(newProvider)
		s := setup(t, oldProvider, &Model{
			ID: "m1", Provider: "fake-old", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300,
			DeployID: "old-dep-1", DeployName: "m1-old", GPU: "1xB300",
			Endpoint: "https://old.fake.example", EndpointKey: "old-secret-endpoint-key",
		})

		editBody := `{"id":"m1","provider":"fake-new","hf_repo":"O/M","gpus":["1xB300"],"context":32768,"disk_gb":300}`
		resp := updateModelResponse("", []byte(editBody))
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("update failed: %d %s", resp.StatusCode, resp.Body)
		}
		if strings.Contains(string(resp.Body), "old-secret-endpoint-key") || strings.Contains(string(resp.Body), "endpoint_key") {
			t.Fatalf("update response leaked endpoint_key: %s", resp.Body)
		}
		var out struct {
			Redeployed bool `json:"redeployed"`
		}
		if err := json.Unmarshal(resp.Body, &out); err != nil || !out.Redeployed {
			t.Fatalf("expected redeployed=true, got %s", resp.Body)
		}
		if len(oldProvider.removes) != 1 || oldProvider.removes[0] != "old-dep-1" {
			t.Errorf("old provider removes=%v want [old-dep-1]", oldProvider.removes)
		}
		if len(newProvider.removes) != 0 {
			t.Errorf("new provider should not be called for delete: %v", newProvider.removes)
		}
		stored, _ := s.get("m1")
		if stored.Provider != "fake-new" || stored.DeployID != "" || stored.DeployName != "" || stored.GPU != "" || stored.Endpoint != "" || stored.EndpointKey != "" {
			t.Fatalf("linkage not cleared after provider change: %+v", stored)
		}
	})

	t.Run("definite create rejection adopts existing deployment found by status", func(t *testing.T) {
		var savedName string
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
		}
		fake.createFn = func(m *Model, gpu string) (*deployment, error) {
			savedName = m.DeployName
			fake.mu.Lock()
			fake.depByModel = map[string]*deployment{
				"m1": {ID: "dep-adopted", Name: savedName, Status: "deploying", GPU: gpu},
			}
			fake.mu.Unlock()
			return nil, providerError("fake-cloud", http.StatusConflict, []byte("name already exists"))
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300})

		status, err := ensureRunning("", "m1")
		if err != nil || status != "deploying" {
			t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
		}
		if !slices.Equal(fake.creates, []string{"1xB300"}) {
			t.Errorf("creates=%v want [1xB300]", fake.creates)
		}
		stored, _ := s.get("m1")
		if stored.DeployID != "dep-adopted" || stored.DeployName != savedName {
			t.Errorf("stored=%+v want dep-adopted / %s", stored, savedName)
		}
	})

	t.Run("unknown create outcome keeps linkage, waits out grace period, adopts or recreates", func(t *testing.T) {
		var failCreate atomic.Bool
		failCreate.Store(true)
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog: []gpuOption{
				{Name: "1xB300", USDPerHour: 10.5, Available: true},
				{Name: "2xB200", USDPerHour: 18.0, Available: true},
			},
		}
		fake.createFn = func(m *Model, gpu string) (*deployment, error) {
			if failCreate.Load() {
				return nil, errors.New("fake-cloud 504: gateway timeout")
			}
			dep := &deployment{ID: "dep-retry", Name: m.DeployName, Status: "deploying", GPU: gpu}
			fake.mu.Lock()
			fake.depByModel = map[string]*deployment{"m1": dep}
			fake.mu.Unlock()
			return dep, nil
		}
		s := setup(t, fake, &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300})

		if _, err := ensureRunning("", "m1"); err == nil || !strings.Contains(err.Error(), "504") {
			t.Fatalf("first ensureRunning err=%v want 504", err)
		}
		if !slices.Equal(fake.creates, []string{"1xB300"}) {
			t.Fatalf("creates=%v want [1xB300]", fake.creates)
		}
		if s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("unknown create outcome must not mark GPU failed")
		}
		saved, _ := s.get("m1")
		if saved.DeployName == "" || saved.EndpointKey == "" || saved.DeployID != "" {
			t.Fatalf("linkage after unknown outcome wrong: %+v", saved)
		}

		_, _, _, _, _, warmingResp := prepareUpstream(&executorRequest{
			ExecutorRequest: pluginapi.ExecutorRequest{Model: "m1", SourceFormat: "openai", Payload: []byte(`{"messages":[]}`)},
		})
		var env pluginabi.Envelope
		_ = json.Unmarshal(warmingResp, &env)
		if env.Error == nil || env.Error.Code != "warming_up" || env.Error.HTTPStatus != http.StatusServiceUnavailable {
			t.Fatalf("during grace period prepareUpstream=%+v want 503 warming_up", env.Error)
		}
		if len(fake.creates) != 1 {
			t.Fatalf("creates=%v want no new create during grace period", fake.creates)
		}

		reloaded := newTestStore(t)
		reloaded.load(s.path)
		modelStore = reloaded
		if status, err := ensureRunning("", "m1"); err != nil || status != "deploying" {
			t.Fatalf("after restart first sight=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fake.creates) != 1 {
			t.Fatalf("creates=%v want no new create on first sight after restart", fake.creates)
		}

		fake.mu.Lock()
		fake.depByModel = map[string]*deployment{"m1": {ID: "dep-appeared", Name: saved.DeployName, Status: "initializing", GPU: "1xB300"}}
		fake.mu.Unlock()
		if status, err := ensureRunning("", "m1"); err != nil || status != "initializing" {
			t.Fatalf("adoption=(%q,%v) want (initializing,nil)", status, err)
		}
		adopted, _ := reloaded.get("m1")
		if adopted.DeployID != "dep-appeared" || adopted.EndpointKey != saved.EndpointKey {
			t.Fatalf("adopted=%+v want dep-appeared keeping endpoint key", adopted)
		}

		fake.mu.Lock()
		fake.depByModel = nil
		fake.mu.Unlock()
		failCreate.Store(false)
		modelStore = s
		s.markCreateUncertain("m1", time.Now().Unix()-createGracePeriod-1)
		if status, err := ensureRunning("", "m1"); err != nil || status != "deploying" {
			t.Fatalf("after grace period=(%q,%v) want (deploying,nil)", status, err)
		}
		if len(fake.creates) != 2 {
			t.Fatalf("creates=%v want second create after grace period", fake.creates)
		}
		recreated, _ := s.get("m1")
		if recreated.DeployID != "dep-retry" {
			t.Fatalf("recreated=%+v want dep-retry", recreated)
		}
	})

	t.Run("fast path does not overwrite newer linkage written while status is in flight", func(t *testing.T) {
		statusEntered := make(chan struct{})
		releaseStatus := make(chan struct{})
		var statusCalls atomic.Int32
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
		}
		fake.statusFn = func([]*Model) (map[string]*deployment, error) {
			if statusCalls.Add(1) == 1 {
				close(statusEntered)
				<-releaseStatus
				return map[string]*deployment{
					"m1": {ID: "dep-old", Name: "m1-old", Status: "running", Endpoint: "https://old.example", GPU: "1xB300"},
				}, nil
			}
			return map[string]*deployment{
				"m1": {ID: "dep-new", Name: "m1-new", Status: "deploying", Endpoint: "https://new.example", GPU: "1xB300"},
			}, nil
		}
		s := setup(t, fake, &Model{
			ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300,
			DeployID: "dep-old", DeployName: "m1-old", GPU: "1xB300", Endpoint: "https://old.example", EndpointKey: "old-key",
		})

		done := make(chan struct{})
		go func() {
			defer close(done)
			_, _ = ensureRunning("", "m1")
		}()

		<-statusEntered
		if err := s.setDeployment("m1", "dep-new", "m1-new", "1xB300", "https://new.example", "new-key"); err != nil {
			t.Fatal(err)
		}
		close(releaseStatus)
		<-done

		got, _ := s.get("m1")
		if got.DeployID != "dep-new" || got.DeployName != "m1-new" || got.Endpoint != "https://new.example" || got.EndpointKey != "new-key" {
			t.Fatalf("fast path clobbered newer linkage: %+v", got)
		}
	})

	t.Run("stopping deployment skips start and sleep without marking GPU failed", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
			depByModel:    map[string]*deployment{"m1": {ID: "dep-1", Name: "m1-1", Status: "stopping", GPU: "1xB300"}},
		}
		s := setup(t, fake, &Model{
			ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300,
			DeployID: "dep-1", DeployName: "m1-1", GPU: "1xB300",
		})

		_, _, _, _, _, errResp := prepareUpstream(&executorRequest{
			ExecutorRequest: pluginapi.ExecutorRequest{Model: "m1", SourceFormat: "openai", Payload: []byte(`{"messages":[]}`)},
		})
		var env pluginabi.Envelope
		_ = json.Unmarshal(errResp, &env)
		if env.Error == nil || env.Error.Code != "warming_up" || env.Error.HTTPStatus != http.StatusServiceUnavailable {
			t.Fatalf("stopping prepareUpstream=%+v want 503 warming_up", env.Error)
		}
		if fake.starts != 0 || len(fake.removes) != 0 || len(fake.creates) != 0 {
			t.Errorf("stopping triggered lifecycle calls: starts=%d removes=%v creates=%v", fake.starts, fake.removes, fake.creates)
		}
		if s.recentlyFailed("m1", time.Now().Unix())["1xB300"] {
			t.Error("stopping must not mark GPU failed")
		}

		if err := sleepModel("", "m1"); err != nil {
			t.Fatalf("sleepModel on stopping: %v", err)
		}
		if len(fake.stopped) != 0 {
			t.Errorf("sleepModel called stop on stopping deployment: %v", fake.stopped)
		}
	})

	t.Run("concurrent edit response and fast path linkage sync have no data race", func(t *testing.T) {
		var seq atomic.Int32
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			statusFn: func([]*Model) (map[string]*deployment, error) {
				n := seq.Add(1)
				return map[string]*deployment{
					"m1": {ID: "dep-1", Name: "m1-1", Status: "running", Endpoint: fmt.Sprintf("https://ep-%d.example", n), GPU: "1xB300"},
				}, nil
			},
		}
		setup(t, fake, &Model{
			ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300,
			DeployID: "dep-1", DeployName: "m1-1", GPU: "1xB300", EndpointKey: "secret-key",
		})

		stop := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_, _ = ensureRunning("", "m1")
				}
			}
		}()

		for i := 0; i < 40; i++ {
			body := fmt.Sprintf(`{"id":"m1","provider":"fake-cloud","display_name":"Name %d","hf_repo":"O/M","gpus":["1xB300"],"context":32768,"disk_gb":300}`, i)
			if resp := updateModelResponse("", []byte(body)); resp.StatusCode != http.StatusOK {
				close(stop)
				wg.Wait()
				t.Fatalf("edit %d failed: %d %s", i, resp.StatusCode, resp.Body)
			}
		}
		close(stop)
		wg.Wait()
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
	vllm := buildRuntime(vllmModel, 2, "/workspace/.cache", vllmModel.EndpointKey)
	if vllm.Image != "vllm/vllm-openai:v0.34.0" {
		t.Errorf("vllm image=%q want vllm/vllm-openai:v0.34.0", vllm.Image)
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

	sglangModel := &Model{
		ID:              "red-snow",
		Provider:        providerNebius,
		Runtime:         runtimeSGLang,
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
	sglang := buildRuntime(sglangModel, 1, "/mnt/cache", "")
	if sglang.Image != "lmsysorg/sglang:v0.5.23-cu130" {
		t.Errorf("sglang default image=%q want lmsysorg/sglang:v0.5.23-cu130", sglang.Image)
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
		"--attention-backend", "dsa", "--disable-cuda-graph",
	}
	if !slices.Equal(sglang.Args, wantSGLangArgs) {
		t.Errorf("sglang args:\ngot:  %q\nwant: %q", sglang.Args, wantSGLangArgs)
	}

	minimal := buildRuntime(&Model{ID: "min", HFRepo: "O/M", Image: "custom/vllm:1"}, 0, "", "")
	if minimal.Image != "custom/vllm:1" || !slices.Equal(minimal.Entrypoint, []string{"vllm", "serve"}) || minimal.Env != nil {
		t.Errorf("minimal runtime wrong: %+v", minimal)
	}
	wantMinimalArgs := []string{"O/M", "--host", "0.0.0.0", "--port", "8000", "--served-model-name", "min"}
	if !slices.Equal(minimal.Args, wantMinimalArgs) {
		t.Errorf("minimal args=%q want %q", minimal.Args, wantMinimalArgs)
	}

	sglangModel.Endpoint = "https://pod-1-8000.proxy.runpod.net/"
	openaiURL, openaiHeaders, openaiModel := selfHostedUpstream(sglangModel, false)
	if openaiURL != "https://pod-1-8000.proxy.runpod.net/v1/chat/completions" || openaiModel != "red-snow" || openaiHeaders["Authorization"][0] != "Bearer tok-sglang" {
		t.Errorf("self-hosted openai upstream=(%q,%v,%q)", openaiURL, openaiHeaders, openaiModel)
	}
	anthropicURL, anthropicHeaders, anthropicModel := selfHostedUpstream(sglangModel, true)
	if anthropicURL != "https://pod-1-8000.proxy.runpod.net/v1/messages" || anthropicModel != "red-snow" || anthropicHeaders["Authorization"][0] != "Bearer tok-sglang" || anthropicHeaders["anthropic-version"][0] != "2023-06-01" {
		t.Errorf("self-hosted anthropic upstream=(%q,%v,%q)", anthropicURL, anthropicHeaders, anthropicModel)
	}
}

func TestProbeReadyAndCache(t *testing.T) {
	var hits atomic.Int32
	var status atomic.Int32
	var hang atomic.Bool
	status.Store(http.StatusServiceUnavailable)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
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
	defer server.Close()

	if probeReady(testHTTPDo, server.URL, "secret-tok", 200*time.Millisecond) {
		t.Fatal("503 should not be ready")
	}

	hang.Store(true)
	start := time.Now()
	if probeReady(testHTTPDo, server.URL, "secret-tok", 80*time.Millisecond) {
		t.Fatal("hanging probe should return false on timeout")
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("probe took %v, expected bounded timeout near 80ms", elapsed)
	}

	hang.Store(false)
	status.Store(http.StatusOK)
	var cache readinessCache
	before := hits.Load()
	if !cache.check(testHTTPDo, "dep-1", server.URL, "secret-tok") {
		t.Fatal("200 should be ready")
	}
	if !cache.check(testHTTPDo, "dep-1", server.URL, "secret-tok") {
		t.Fatal("cached check should stay ready")
	}
	if got := hits.Load() - before; got != 1 {
		t.Errorf("cache made %d probes, want 1", got)
	}

	cache.mu.Lock()
	cache.entries["dep-1"] = readinessEntry{ready: true, at: time.Now().Add(-readinessCacheTTL - time.Second)}
	cache.mu.Unlock()
	if !cache.check(testHTTPDo, "dep-1", server.URL, "secret-tok") {
		t.Fatal("expired cache re-probe should succeed on 200")
	}
	if got := hits.Load() - before; got != 2 {
		t.Errorf("expired cache made %d total probes, want 2", got)
	}

	status.Store(http.StatusServiceUnavailable)
	cache.drop("dep-1")
	failBefore := hits.Load()
	if cache.check(testHTTPDo, "dep-1", server.URL, "secret-tok") {
		t.Fatal("dropped cache should re-probe and observe 503")
	}
	if cache.check(testHTTPDo, "dep-1", server.URL, "secret-tok") {
		t.Fatal("cached failed probe should still report not ready")
	}
	if got := hits.Load() - failBefore; got != 1 {
		t.Errorf("failed probe made %d probes across immediate checks, want 1", got)
	}

	status.Store(http.StatusOK)
	cache.mu.Lock()
	cache.entries["dep-1"] = readinessEntry{ready: false, at: time.Now().Add(-readinessFailCacheTTL - time.Second)}
	cache.mu.Unlock()
	if !cache.check(testHTTPDo, "dep-1", server.URL, "secret-tok") {
		t.Fatal("expired failed cache should re-probe and observe 200")
	}
}

func TestDeepInfraProviderHTTP(t *testing.T) {
	isolateTestGlobals(t)

	var (
		mu             sync.Mutex
		gpuFetches     int
		lastCreateBody map[string]any
		requests       []string
		callbackIDs    []string
		failNext       int
		listEntries    = []map[string]any{
			{"deploy_id": "dep-1", "model_name": "Pandoks/flash-1", "status": "running", "updated_at": "2026-11-06T19:56:00Z"},
			{"deploy_id": "dep-deleting", "model_name": "Pandoks/deleting-1", "status": "deleting"},
			{"deploy_id": "dep-deleted", "model_name": "Pandoks/deleted-1", "status": "deleted"},
			{"deploy_id": "dep-foreign", "model_name": "other/flash", "status": "running"},
		}
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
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
			mu.Lock()
			entries := slices.Clone(listEntries)
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(entries)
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
			t.Errorf("unexpected DeepInfra request: %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusInternalServerError)
		}
	}))
	defer server.Close()

	do := func(ctx context.Context, callbackID, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
		mu.Lock()
		callbackIDs = append(callbackIDs, callbackID)
		mu.Unlock()
		return testHTTPDo(ctx, callbackID, method, rawURL, headers, body)
	}
	p := &deepInfraProvider{baseURL: server.URL, do: do}
	registerProvider(p)

	restoreCredentials(t.TempDir(), map[string]string{})
	if _, err := p.status("", []*Model{{ID: "flash", DeployID: "dep-1"}}); err == nil || err.Error() != "DeepInfra API key not configured" {
		t.Fatalf("missing-key status err=%v", err)
	}
	if deps, err := p.status("", []*Model{{ID: "unprovisioned"}}); err != nil || len(deps) != 0 {
		t.Fatalf("unprovisioned status with no key=(%v,%v) want empty,nil", deps, err)
	}
	if _, err := p.gpus("", nil, true); err == nil || err.Error() != "DeepInfra API key not configured" {
		t.Fatalf("missing-key gpus err=%v", err)
	}
	if len(requests) != 0 {
		t.Fatalf("made HTTP calls with no key: %v", requests)
	}

	restoreCredentials(t.TempDir(), map[string]string{providerDeepInfra: "di-test-key"})

	deps, err := p.status("cb-di-1", []*Model{
		{ID: "by-id", DeployID: "dep-1", DeployName: "Pandoks/flash-1"},
		{ID: "by-name", DeployName: "Pandoks/flash-1"},
		{ID: "deleting", DeployID: "dep-deleting"},
		{ID: "deleted", DeployID: "dep-deleted"},
		{ID: "flash"},
		{ID: "stale-flash", DeployID: "stale-id", DeployName: "Pandoks/flash"},
	})
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if len(callbackIDs) == 0 || callbackIDs[len(callbackIDs)-1] != "cb-di-1" {
		t.Errorf("DeepInfra should keep forwarding inbound callbackID, got %v", callbackIDs)
	}
	if deps["by-id"] == nil || deps["by-id"].ID != "dep-1" || deps["by-id"].Status != "running" {
		t.Errorf("by-id dep=%+v", deps["by-id"])
	}
	if deps["by-name"] == nil || deps["by-name"].ID != "dep-1" {
		t.Errorf("by-name dep=%+v", deps["by-name"])
	}
	for _, absent := range []string{"deleting", "deleted", "flash", "stale-flash"} {
		if deps[absent] != nil {
			t.Errorf("%s should not match: %+v", absent, deps[absent])
		}
	}

	m := &Model{
		ID: "flash", Provider: providerDeepInfra, HFRepo: "O/M", Context: 32768,
		MaxBatchSize: 64, DeployName: "flash-xyz", ExtraArgs: []string{"--enable-prefix-caching"},
	}
	created, err := p.create("cb-di-create", m, "1xH200-141GB")
	if err != nil || created.ID != "dep-new" || created.Name != "Pandoks/flash-xyz" || created.Status != "deploying" {
		t.Fatalf("create=(%+v,%v)", created, err)
	}
	if callbackIDs[len(callbackIDs)-1] != "cb-di-create" {
		t.Errorf("DeepInfra create dropped callbackID: %v", callbackIDs)
	}
	if lastCreateBody["model_name"] != "flash-xyz" || lastCreateBody["gpu"] != "H200-141GB" || lastCreateBody["max_batch_size"] != float64(64) {
		t.Errorf("create body=%+v", lastCreateBody)
	}
	if standardArgs, _ := lastCreateBody["standard_args"].(map[string]any); standardArgs["kv_cache_dtype"] != "fp8" {
		t.Errorf("create standard_args=%+v", lastCreateBody["standard_args"])
	}
	if settings, _ := lastCreateBody["settings"].(map[string]any); settings["min_instances"] != float64(1) || settings["max_instances"] != float64(1) {
		t.Errorf("create settings=%+v", lastCreateBody["settings"])
	}
	if extraArgs, _ := lastCreateBody["extra_args"].([]any); len(extraArgs) != 1 || extraArgs[0] != "--enable-prefix-caching" {
		t.Errorf("create extra_args=%v", lastCreateBody["extra_args"])
	}

	mu.Lock()
	failNext = http.StatusBadGateway
	mu.Unlock()
	absentModel := &Model{ID: "absent", Provider: providerDeepInfra, HFRepo: "O/M", Context: 32768, MaxBatchSize: 64, DeployName: "not-in-list"}
	_, err = p.create("", absentModel, "1xH200-141GB")
	var httpErr *providerHTTPError
	if err == nil || !errors.As(err, &httpErr) || !strings.HasPrefix(err.Error(), "deepinfra 502: ") {
		t.Fatalf("non-2xx DeepInfra create err=%v want providerHTTPError deepinfra 502", err)
	}

	mu.Lock()
	requests = nil
	mu.Unlock()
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
	wantLifecycle := []string{
		"POST /deploy/dep-1/start",
		"POST /deploy/dep-1/stop",
		"DELETE /deploy/dep-1",
		"DELETE /deploy/dep-missing",
	}
	if !slices.Equal(requests, wantLifecycle) {
		t.Errorf("lifecycle requests=%v want %v", requests, wantLifecycle)
	}

	mu.Lock()
	failNext = http.StatusInternalServerError
	mu.Unlock()
	if err := p.remove("", m, "dep-1"); err == nil || !strings.HasPrefix(err.Error(), "deepinfra 500: ") {
		t.Errorf("remove 500 err=%v want deepinfra 500", err)
	}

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
	if err := saveProviderCredential(providerDeepInfra, "di-test-key"); err != nil {
		t.Fatalf("saveProviderCredential: %v", err)
	}
	if _, err := p.gpus("", nil, false); err != nil {
		t.Fatal(err)
	}
	if gpuFetches != 2 {
		t.Errorf("gpuFetches=%d want 2 after credential save reset cache", gpuFetches)
	}
	if _, err := p.gpus("", nil, true); err != nil {
		t.Fatal(err)
	}
	if gpuFetches != 3 {
		t.Errorf("gpuFetches=%d want 3 (fresh)", gpuFetches)
	}

	mu.Lock()
	failNext = http.StatusTooManyRequests
	mu.Unlock()
	_, err = p.gpus("", nil, true)
	if err == nil || !strings.HasPrefix(err.Error(), "deepinfra 429: ") || len(err.Error()) != len("deepinfra 429: ")+300 {
		t.Errorf("unexpected error format (len=%d): %v", len(err.Error()), err)
	}

	m.DeployName = "Pandoks/flash-xyz"
	openaiURL, openaiHeaders, modelOpenAI := p.upstream(m, false)
	if openaiURL != server.URL+"/v1/openai/chat/completions" || modelOpenAI != "Pandoks/flash-xyz" || openaiHeaders["Authorization"][0] != "Bearer di-test-key" {
		t.Errorf("openai upstream=(%q,%v,%q)", openaiURL, openaiHeaders, modelOpenAI)
	}
	claudeURL, claudeHeaders, modelClaude := p.upstream(m, true)
	if claudeURL != server.URL+"/anthropic/v1/messages" || modelClaude != "Pandoks/flash-xyz" || claudeHeaders["anthropic-version"][0] != "2023-06-01" {
		t.Errorf("claude upstream=(%q,%v,%q)", claudeURL, claudeHeaders, modelClaude)
	}
}

func TestPluginProviderIdentityAndModelOwnedBy(t *testing.T) {
	isolateTestGlobals(t)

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

func TestDeepInfraPreCreateNameRecovery(t *testing.T) {
	isolateTestGlobals(t)

	var (
		mu      sync.Mutex
		deleted []string
		listed  = []map[string]any{
			{"deploy_id": "dep-1", "model_name": "Pandoks/flash-tpc43r", "status": "deploying"},
			{"deploy_id": "dep-other", "model_name": "other/flash-owned", "status": "running"},
		}
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/deploy/list":
			mu.Lock()
			_ = json.NewEncoder(w).Encode(listed)
			mu.Unlock()
		case r.Method == "GET" && r.URL.Path == "/deploy/llm/gpu_availability":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"gpus": []map[string]any{{"gpu_config": "1xH200-141GB", "usd_per_hour": 2.69, "available": true}},
			})
		case r.Method == "POST" && r.URL.Path == "/deploy/llm":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			listed = append(listed, map[string]any{
				"deploy_id":  "dep-concurrent",
				"model_name": "Pandoks/" + body["model_name"].(string),
				"status":     "deploying",
			})
			mu.Unlock()
			w.WriteHeader(http.StatusConflict)
			_, _ = w.Write([]byte("Model name already in use"))
		case r.Method == "DELETE" && strings.HasPrefix(r.URL.Path, "/deploy/"):
			mu.Lock()
			deleted = append(deleted, strings.TrimPrefix(r.URL.Path, "/deploy/"))
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
		default:
			t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusInternalServerError)
		}
	}))
	defer server.Close()

	provider := &deepInfraProvider{baseURL: server.URL, do: testHTTPDo}
	registerProvider(provider)
	restoreCredentials(t.TempDir(), map[string]string{providerDeepInfra: "di-key"})

	bareModel := &Model{ID: "flash", Provider: providerDeepInfra, HFRepo: "O/M", GPUs: []string{"1xH200-141GB"}, Context: 32768, DeployName: "flash-tpc43r"}
	ownerModel := &Model{ID: "owned", Provider: providerDeepInfra, HFRepo: "O/M", GPUs: []string{"1xH200-141GB"}, Context: 32768, DeployName: "Pandoks/flash-owned"}

	deps, err := provider.status("", []*Model{bareModel, ownerModel})
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	if deps["flash"] == nil || deps["flash"].ID != "dep-1" {
		t.Fatalf("bare pre-create name did not match owner-prefixed listing: got %+v", deps["flash"])
	}
	if deps["owned"] != nil {
		t.Fatalf("owner-prefixed saved name matched foreign owner: got %+v", deps["owned"])
	}

	s := newTestStore(t)
	modelStore = s
	if err := s.add(bareModel); err != nil {
		t.Fatal(err)
	}
	if resp := removeModelResponse("", "flash"); resp.StatusCode != http.StatusOK {
		t.Fatalf("remove status %d: %s", resp.StatusCode, resp.Body)
	}
	if !slices.Equal(deleted, []string{"dep-1"}) {
		t.Fatalf("deleted=%v want [dep-1]", deleted)
	}

	freshModel := &Model{ID: "adopt", Provider: providerDeepInfra, HFRepo: "O/M", GPUs: []string{"1xH200-141GB"}, Context: 32768}
	freshModel.normalize()
	if err := s.add(freshModel); err != nil {
		t.Fatal(err)
	}
	if status, err := ensureRunning("", "adopt"); err != nil || status != "deploying" {
		t.Fatalf("core adopt on DeepInfra 409=(%q,%v) want (deploying,nil)", status, err)
	}
	adopted, _ := s.get("adopt")
	if adopted.DeployID != "dep-concurrent" {
		t.Fatalf("adopted DeployID=%q want dep-concurrent", adopted.DeployID)
	}
}

func TestStateSaveFailureAndRetry(t *testing.T) {
	isolateTestGlobals(t)

	t.Run("pre-create save failure aborts provider create", func(t *testing.T) {
		dir := t.TempDir()
		t.Cleanup(func() { _ = os.Chmod(dir, 0o700) })

		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
		}
		registerProvider(fake)

		s := newTestStore(t)
		s.path = filepath.Join(dir, "state.json")
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		if err := os.Chmod(dir, 0o500); err != nil {
			t.Fatal(err)
		}
		_, err := ensureRunning("", "m1")
		_ = os.Chmod(dir, 0o700)

		if err == nil {
			t.Fatal("expected ensureRunning to fail when pre-create save fails")
		}
		if len(fake.creates) != 0 {
			t.Fatalf("provider.create called despite pre-create save failure: %v", fake.creates)
		}
		stored, _ := s.get("m1")
		if stored.DeployName != "" || stored.GPU != "" || stored.EndpointKey != "" {
			t.Fatalf("aborted pre-create left linkage in memory: %+v", stored)
		}
	})

	t.Run("failed post-create linkage save is retried after disk recovers", func(t *testing.T) {
		dir := t.TempDir()
		t.Cleanup(func() { _ = os.Chmod(dir, 0o700) })

		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
		}
		fake.createFn = func(m *Model, gpu string) (*deployment, error) {
			if err := os.Chmod(dir, 0o500); err != nil {
				t.Fatal(err)
			}
			dep := &deployment{ID: "dep-1", Name: m.DeployName, Status: "running", Endpoint: "https://dep-1.example", GPU: gpu}
			fake.depByModel = map[string]*deployment{"m1": dep}
			return dep, nil
		}
		registerProvider(fake)

		s := newTestStore(t)
		s.path = filepath.Join(dir, "state.json")
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		if status, err := ensureRunning("", "m1"); err != nil || status != "running" {
			t.Fatalf("first ensureRunning=(%q,%v)", status, err)
		}

		if err := os.Chmod(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		if status, err := ensureRunning("", "m1"); err != nil || status != "running" {
			t.Fatalf("second ensureRunning=(%q,%v)", status, err)
		}

		reloaded := newTestStore(t)
		reloaded.load(s.path)
		got, _ := reloaded.get("m1")
		if got.DeployID != "dep-1" || got.Endpoint != "https://dep-1.example" {
			t.Fatalf("reloaded linkage after disk recovery = %+v, want deploy_id=dep-1 endpoint=https://dep-1.example", got)
		}
	})
}

func TestLostCreateResponseKeepsLinkage(t *testing.T) {
	isolateTestGlobals(t)

	createdByName := map[string]*deployment{}
	fake := &fakeProvider{
		providerID:    "fake-cloud",
		providerLabel: "FakeCloud",
		coldStartText: "~3 min",
		catalog: []gpuOption{
			{Name: "1xB300", USDPerHour: 10.5, Available: true},
			{Name: "2xB200", USDPerHour: 18.0, Available: true},
		},
	}
	fake.createFn = func(m *Model, gpu string) (*deployment, error) {
		dep := &deployment{ID: "dep-1", Name: m.DeployName, Status: "deploying", GPU: gpu}
		createdByName[m.DeployName] = dep
		return nil, context.Canceled
	}
	registerProvider(fake)

	s := newTestStore(t)
	modelStore = s
	m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300", "2xB200"}, Context: 32768, DiskGB: 300}
	m.normalize()
	if err := s.add(m); err != nil {
		t.Fatal(err)
	}

	_, err := ensureRunning("", "m1")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("ensureRunning err=%v want context.Canceled", err)
	}
	if len(fake.creates) != 1 || fake.creates[0] != "1xB300" {
		t.Fatalf("creates=%v want only [1xB300] (must not try next GPU on lost response)", fake.creates)
	}

	stored, _ := s.get("m1")
	if stored.DeployName == "" {
		t.Fatal("DeployName was cleared after lost create response")
	}

	reloaded := newTestStore(t)
	reloaded.load(s.path)
	diskModel, _ := reloaded.get("m1")
	if diskModel.DeployName != stored.DeployName {
		t.Fatalf("disk DeployName=%q want %q", diskModel.DeployName, stored.DeployName)
	}

	fake.depByModel = map[string]*deployment{"m1": createdByName[stored.DeployName]}
	if resp := removeModelResponse("", "m1"); resp.StatusCode != http.StatusOK {
		t.Fatalf("remove status %d: %s", resp.StatusCode, resp.Body)
	}
	if !slices.Equal(fake.removes, []string{"dep-1"}) {
		t.Fatalf("removes=%v want [dep-1]", fake.removes)
	}
}

func TestIdleSweepAndWakeSleep(t *testing.T) {
	isolateTestGlobals(t)
	applyConfigYAML([]byte("idle-minutes: 30\n"))

	t.Run("multi-provider sweep stops idle, adopts running orphan, deletes stuck, and ignores stopping", func(t *testing.T) {
		now := time.Now().Unix()
		providerA := &fakeProvider{
			providerID:    "fake-a",
			providerLabel: "FakeA",
			coldStartText: "~2 min",
			depByModel: map[string]*deployment{
				"idle-a":     {ID: "dep-idle-a", Name: "idle-a-1", Status: "running", GPU: "1xB300"},
				"active-a":   {ID: "dep-active-a", Name: "active-a-1", Status: "running", GPU: "1xB300"},
				"stopping-a": {ID: "dep-stopping-a", Name: "stopping-a-1", Status: "stopping", GPU: "1xB300"},
			},
		}
		providerB := &fakeProvider{
			providerID:    "fake-b",
			providerLabel: "FakeB",
			coldStartText: "~4 min",
			depByModel: map[string]*deployment{
				"orphan-b": {ID: "dep-orphan-b", Name: "orphan-b-1", Status: "running", GPU: "1xB300"},
				"stuck-b":  {ID: "dep-stuck-b", Name: "stuck-b-1", Status: "initializing", GPU: "1xB300"},
			},
		}
		registerProvider(providerA)
		registerProvider(providerB)

		s := newTestStore(t)
		modelStore = s
		for _, m := range []*Model{
			{ID: "idle-a", Provider: "fake-a", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-idle-a", DeployName: "idle-a-1", GPU: "1xB300"},
			{ID: "active-a", Provider: "fake-a", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-active-a", DeployName: "active-a-1", GPU: "1xB300"},
			{ID: "stopping-a", Provider: "fake-a", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-stopping-a", DeployName: "stopping-a-1", GPU: "1xB300"},
			{ID: "orphan-b", Provider: "fake-b", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-orphan-b", DeployName: "orphan-b-1", GPU: "1xB300"},
			{ID: "stuck-b", Provider: "fake-b", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-stuck-b", DeployName: "stuck-b-1", GPU: "1xB300"},
		} {
			m.normalize()
			if err := s.add(m); err != nil {
				t.Fatal(err)
			}
		}

		s.markUsed("idle-a", now-3600)
		s.markRunning("idle-a", now-4000)
		s.markUsed("active-a", now-60)
		s.markRunning("active-a", now-4000)
		s.markUsed("stopping-a", now-3600)
		s.markRunning("stopping-a", now-stuckProvisionLimit-10)
		s.markRunning("stuck-b", now-stuckProvisionLimit-10)

		runIdleSweep()

		if !slices.Equal(providerA.stopped, []string{"dep-idle-a"}) || len(providerA.removes) != 0 {
			t.Errorf("providerA stopped=%v removes=%v want [dep-idle-a], []", providerA.stopped, providerA.removes)
		}
		if _, runStart := s.activity("idle-a"); runStart != 0 {
			t.Errorf("idle-a runStart=%d want 0 after stop", runStart)
		}
		if _, runStart := s.activity("orphan-b"); runStart == 0 {
			t.Error("running orphan did not have its clock started")
		}
		if len(providerB.stopped) != 0 {
			t.Errorf("providerB stopped=%v want none", providerB.stopped)
		}
		if !slices.Equal(providerB.removes, []string{"dep-stuck-b"}) {
			t.Errorf("providerB removes=%v want [dep-stuck-b]", providerB.removes)
		}
		stuckAfter, _ := s.get("stuck-b")
		if stuckAfter.DeployID != "" || stuckAfter.DeployName != "" {
			t.Errorf("stuck deployment not unlinked: %+v", stuckAfter)
		}
	})

	t.Run("recently running model whose probe fails is not deleted until 2h after last running", func(t *testing.T) {
		now := time.Now().Unix()
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			depByModel: map[string]*deployment{
				"m1": {ID: "dep-1", Name: "m1-abc", Status: "running", GPU: "1xB300"},
			},
		}
		registerProvider(fake)

		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-1", DeployName: "m1-abc", GPU: "1xB300"}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}
		s.markRunning("m1", now-stuckProvisionLimit-3600)
		s.markUsed("m1", now-30)

		runIdleSweep()
		fake.depByModel["m1"].Status = "initializing"
		runIdleSweep()
		if len(fake.removes) != 0 {
			t.Fatalf("healthy recently-running model deleted as stuck: removes=%v", fake.removes)
		}

		s.markLastRunning("m1", now-stuckProvisionLimit-10)
		runIdleSweep()
		if !slices.Equal(fake.removes, []string{"dep-1"}) {
			t.Fatalf("model stuck >2h after last running not deleted: removes=%v", fake.removes)
		}
	})

	t.Run("provisioning deployment seen after restart starts clock and is deleted after stuck limit", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			depByModel: map[string]*deployment{
				"m1": {ID: "dep-stuck", Name: "m1-abc", Status: "initializing", GPU: "1xB300"},
			},
		}
		registerProvider(fake)

		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-stuck", DeployName: "m1-abc", GPU: "1xB300"}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		runIdleSweep()
		_, runStart := s.activity("m1")
		if runStart == 0 {
			t.Fatal("sweep did not start clock for provisioning deployment seen after restart")
		}
		if len(fake.removes) != 0 {
			t.Fatalf("deleted prematurely on first sight: %v", fake.removes)
		}

		s.markRunning("m1", time.Now().Unix()-stuckProvisionLimit-10)
		runIdleSweep()
		if !slices.Equal(fake.removes, []string{"dep-stuck"}) {
			t.Fatalf("stuck provisioning deployment not deleted after limit: removes=%v", fake.removes)
		}
		after, _ := s.get("m1")
		if after.DeployID != "" || after.DeployName != "" {
			t.Fatalf("stuck deployment not unlinked: %+v", after)
		}
	})

	t.Run("failing status triggers blind stop for that provider while healthy provider sweeps normally", func(t *testing.T) {
		now := time.Now().Unix()
		failingProvider := &fakeProvider{
			providerID:    "fake-fail",
			providerLabel: "FakeFail",
			coldStartText: "~2 min",
			statusFn: func([]*Model) (map[string]*deployment, error) {
				return nil, errors.New("status unavailable")
			},
		}
		healthyProvider := &fakeProvider{
			providerID:    "fake-ok",
			providerLabel: "FakeOK",
			coldStartText: "~2 min",
			depByModel: map[string]*deployment{
				"ok-idle": {ID: "dep-ok-idle", Name: "ok-idle-1", Status: "running", GPU: "1xB300"},
			},
		}
		registerProvider(failingProvider)
		registerProvider(healthyProvider)

		s := newTestStore(t)
		modelStore = s
		for _, m := range []*Model{
			{ID: "blind-idle", Provider: "fake-fail", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-blind-idle", DeployName: "bi-1", GPU: "1xB300"},
			{ID: "blind-active", Provider: "fake-fail", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-blind-active", DeployName: "ba-1", GPU: "1xB300"},
			{ID: "ok-idle", Provider: "fake-ok", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-ok-idle", DeployName: "oi-1", GPU: "1xB300"},
		} {
			m.normalize()
			if err := s.add(m); err != nil {
				t.Fatal(err)
			}
		}

		s.markUsed("blind-idle", now-3600)
		s.markRunning("blind-idle", now-4000)
		s.markUsed("blind-active", now-60)
		s.markRunning("blind-active", now-4000)
		s.markUsed("ok-idle", now-3600)
		s.markRunning("ok-idle", now-4000)

		runIdleSweep()

		if !slices.Equal(failingProvider.stopped, []string{"dep-blind-idle"}) {
			t.Errorf("failing provider blind-stopped=%v want [dep-blind-idle]", failingProvider.stopped)
		}
		if !slices.Equal(healthyProvider.stopped, []string{"dep-ok-idle"}) {
			t.Errorf("healthy provider stopped=%v want [dep-ok-idle]", healthyProvider.stopped)
		}
	})

	t.Run("wakeModel and sleepModel", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~3 min",
			catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 10.5, Available: true}},
		}
		registerProvider(fake)

		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300}
		m.normalize()
		if err := s.add(m); err != nil {
			t.Fatal(err)
		}

		if err := wakeModel("", "m1"); err != nil {
			t.Fatalf("wakeModel: %v", err)
		}
		if !slices.Equal(fake.creates, []string{"1xB300"}) {
			t.Errorf("wakeModel creates=%v want [1xB300]", fake.creates)
		}
		if lastUsed, _ := s.activity("m1"); lastUsed == 0 {
			t.Error("wakeModel did not stamp lastUsed")
		}

		fake.depByModel["m1"].Status = "running"
		if err := sleepModel("", "m1"); err != nil {
			t.Fatalf("sleepModel: %v", err)
		}
		if !slices.Equal(fake.stopped, []string{"dep-1"}) {
			t.Errorf("sleepModel stopped=%v want [dep-1]", fake.stopped)
		}
		if _, runStart := s.activity("m1"); runStart != 0 {
			t.Errorf("sleepModel runStart=%d want 0", runStart)
		}

		if err := sleepModel("", "m1"); err != nil {
			t.Fatalf("second sleepModel on stopped deployment: %v", err)
		}
		if len(fake.stopped) != 1 {
			t.Errorf("sleepModel called stop again on already stopped deployment: %v", fake.stopped)
		}
	})
}

func TestRemoveModelResponse(t *testing.T) {
	isolateTestGlobals(t)

	t.Run("deletes deployment through model provider and removes from store", func(t *testing.T) {
		fake := &fakeProvider{providerID: "fake-cloud", providerLabel: "FakeCloud", coldStartText: "~2 min"}
		registerProvider(fake)
		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-1", DeployName: "m1-1"}
		m.normalize()
		_ = s.add(m)

		resp := removeModelResponse("", "m1")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("remove status=%d body=%s", resp.StatusCode, resp.Body)
		}
		if !slices.Equal(fake.removes, []string{"dep-1"}) {
			t.Errorf("removes=%v want [dep-1]", fake.removes)
		}
		if s.has("m1") {
			t.Error("model still in store after remove")
		}
	})

	t.Run("provider remove failure returns 502 and keeps model in store", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~2 min",
			removeFn: func(*Model, string) error {
				return providerError("fake-cloud", http.StatusInternalServerError, []byte("delete failed"))
			},
		}
		registerProvider(fake)
		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "dep-1"}
		m.normalize()
		_ = s.add(m)

		resp := removeModelResponse("", "m1")
		if resp.StatusCode != http.StatusBadGateway {
			t.Fatalf("remove status=%d want 502: %s", resp.StatusCode, resp.Body)
		}
		if !s.has("m1") {
			t.Error("model was removed from store despite provider remove failure")
		}
	})

	t.Run("model with only deploy_name finds deployment via status and deletes it", func(t *testing.T) {
		fake := &fakeProvider{
			providerID:    "fake-cloud",
			providerLabel: "FakeCloud",
			coldStartText: "~2 min",
			depByModel:    map[string]*deployment{"m1": {ID: "dep-by-name", Name: "m1-abc", Status: "deploying"}},
		}
		registerProvider(fake)
		s := newTestStore(t)
		modelStore = s
		m := &Model{ID: "m1", Provider: "fake-cloud", HFRepo: "O/M", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployName: "m1-abc"}
		m.normalize()
		_ = s.add(m)

		resp := removeModelResponse("", "m1")
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("remove status=%d body=%s", resp.StatusCode, resp.Body)
		}
		if !slices.Equal(fake.removes, []string{"dep-by-name"}) {
			t.Errorf("removes=%v want [dep-by-name]", fake.removes)
		}
		if s.has("m1") {
			t.Error("model still in store after name-only remove")
		}
	})
}

func TestListModelsContract(t *testing.T) {
	isolateTestGlobals(t)

	applyConfigYAML([]byte("idle-minutes: 15\nnebius-project-id: project-test123\n"))
	restoreProviders(map[string]provider{}, nil)

	okProvider := &fakeProvider{
		providerID:    "cloud-ok",
		providerLabel: "CloudOK",
		coldStartText: "~2 min",
		catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 3.25, Available: true}},
		depByModel:    map[string]*deployment{"m-ok": {ID: "dep-ok", Name: "m-ok-1", Status: "running", Endpoint: "https://ok.example", GPU: "1xB300"}},
	}
	unconfiguredProvider := &fakeProvider{
		providerID:    "cloud-unconf",
		providerLabel: "CloudUnconf",
		coldStartText: "~4 min",
	}
	failingProvider := &fakeProvider{
		providerID:    "cloud-fail",
		providerLabel: "CloudFail",
		coldStartText: "~6 min",
		catalog:       []gpuOption{{Name: "1xB300", USDPerHour: 9.99, Available: true}},
		statusFn: func([]*Model) (map[string]*deployment, error) {
			return nil, errors.New("provider status failed")
		},
	}
	registerProvider(okProvider)
	registerProvider(unconfiguredProvider)
	registerProvider(failingProvider)
	restoreCredentials(t.TempDir(), map[string]string{
		"cloud-ok":   "key-ok",
		"cloud-fail": "key-fail",
	})

	s := newTestStore(t)
	modelStore = s
	for _, m := range []*Model{
		{ID: "m-ok", Provider: "cloud-ok", HFRepo: "O/A", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, GPU: "1xB300"},
		{ID: "m-unconf", Provider: "cloud-unconf", HFRepo: "O/B", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300},
		{ID: "m-fail", Provider: "cloud-fail", HFRepo: "O/C", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, GPU: "1xB300"},
		{ID: "m-unknown", Provider: "ghost-cloud", HFRepo: "O/D", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300},
	} {
		m.normalize()
		_ = s.add(m)
	}

	resp := listModelsResponse("")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("listModels status=%d body=%s", resp.StatusCode, resp.Body)
	}

	var out struct {
		Models          []modelView    `json:"models"`
		Providers       []providerView `json:"providers"`
		IdleMinutes     int            `json:"idle_minutes"`
		NebiusProjectID string         `json:"nebius_project_id"`
	}
	if err := json.Unmarshal(resp.Body, &out); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if out.IdleMinutes != 15 || out.NebiusProjectID != "project-test123" {
		t.Errorf("config fields=(%d,%q) want (15,project-test123)", out.IdleMinutes, out.NebiusProjectID)
	}

	providersByName := map[string]providerView{}
	for _, view := range out.Providers {
		providersByName[view.ID] = view
	}
	if len(providersByName) != 3 {
		t.Fatalf("providers=%+v want 3", out.Providers)
	}
	if !providersByName["cloud-ok"].Configured || len(providersByName["cloud-ok"].GPUs) != 1 || providersByName["cloud-ok"].ColdStart != "~2 min" {
		t.Errorf("cloud-ok view wrong: %+v", providersByName["cloud-ok"])
	}
	if providersByName["cloud-unconf"].Configured || len(providersByName["cloud-unconf"].GPUs) != 0 {
		t.Errorf("cloud-unconf view wrong: %+v", providersByName["cloud-unconf"])
	}
	if !providersByName["cloud-fail"].Configured || providersByName["cloud-fail"].Error != "provider status failed" {
		t.Errorf("cloud-fail view wrong: %+v", providersByName["cloud-fail"])
	}

	modelsByID := map[string]modelView{}
	for _, view := range out.Models {
		modelsByID[view.ID] = view
	}
	if modelsByID["m-ok"].Status != "running" || modelsByID["m-ok"].USDPerHour != 3.25 || modelsByID["m-ok"].Endpoint != "https://ok.example" {
		t.Errorf("m-ok view wrong: %+v", modelsByID["m-ok"])
	}
	if modelsByID["m-unconf"].Status != "unknown" {
		t.Errorf("m-unconf status=%q want unknown", modelsByID["m-unconf"].Status)
	}
	if modelsByID["m-fail"].Status != "unknown" || modelsByID["m-fail"].USDPerHour != 9.99 {
		t.Errorf("m-fail view wrong: %+v", modelsByID["m-fail"])
	}
	if modelsByID["m-unknown"].Status != "unknown" || !strings.Contains(modelsByID["m-unknown"].Error, "unknown provider") {
		t.Errorf("m-unknown view wrong: %+v", modelsByID["m-unknown"])
	}
}

func TestPrepareUpstreamRunningPath(t *testing.T) {
	isolateTestGlobals(t)

	fake := &fakeProvider{
		providerID:    "fake-cloud",
		providerLabel: "FakeCloud",
		coldStartText: "~2 min",
		depByModel: map[string]*deployment{
			"m-ready":       {ID: "pod-1", Name: "m-ready-1", Status: "running", Endpoint: "https://pod-1.fake.example", GPU: "1xB300"},
			"m-no-endpoint": {ID: "pod-2", Name: "m-no-ep-1", Status: "running", Endpoint: "", GPU: "1xB300"},
		},
	}
	registerProvider(fake)

	s := newTestStore(t)
	modelStore = s
	for _, m := range []*Model{
		{ID: "m-ready", Provider: "fake-cloud", HFRepo: "O/A", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, EnableThinking: true, DeployID: "pod-1", EndpointKey: "tok-secret"},
		{ID: "m-no-endpoint", Provider: "fake-cloud", HFRepo: "O/B", GPUs: []string{"1xB300"}, Context: 32768, DiskGB: 300, DeployID: "pod-2", EndpointKey: "tok-secret"},
	} {
		m.normalize()
		_ = s.add(m)
	}

	url, headers, body, _, providerID, errResp := prepareUpstream(&executorRequest{
		ExecutorRequest: pluginapi.ExecutorRequest{
			Model:        "m-ready[1m]",
			SourceFormat: "openai",
			Payload:      []byte(`{"model":"m-ready[1m]","messages":[]}`),
		},
	})
	if errResp != nil {
		t.Fatalf("unexpected error envelope: %s", errResp)
	}
	if url != "https://pod-1.fake.example/v1/chat/completions" || providerID != "fake-cloud" || headers["Authorization"][0] != "Bearer tok-secret" {
		t.Fatalf("running upstream=(%q,%v,%q)", url, headers, providerID)
	}
	var rewritten map[string]any
	if err := json.Unmarshal(body, &rewritten); err != nil || rewritten["model"] != "m-ready" {
		t.Fatalf("rewritten body=%s want model=m-ready", body)
	}

	_, _, _, _, _, missingResp := prepareUpstream(&executorRequest{
		ExecutorRequest: pluginapi.ExecutorRequest{
			Model:        "m-no-endpoint",
			SourceFormat: "openai",
			Payload:      []byte(`{"model":"m-no-endpoint","messages":[]}`),
		},
	})
	var env pluginabi.Envelope
	_ = json.Unmarshal(missingResp, &env)
	if env.Error == nil || env.Error.HTTPStatus != http.StatusBadGateway || env.Error.Code != "fake-cloud_error" {
		t.Fatalf("empty endpoint error=%+v want 502 fake-cloud_error", env.Error)
	}
}
