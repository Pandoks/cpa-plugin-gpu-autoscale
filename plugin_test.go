package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func TestParseGPU(t *testing.T) {
	cases := []struct {
		in      string
		wantGPU string
		wantNum int
		wantErr bool
	}{
		{"2xH200-141GB", "H200-141GB", 2, false},
		{"1xA100-80GB", "A100-80GB", 1, false},
		{"8xB200-180GB", "B200-180GB", 8, false},
		{"1xNVIDIA B300 SXM6 AC", "NVIDIA B300 SXM6 AC", 1, false},
		{"H200-141GB", "", 0, true},
		{"0xH200-141GB", "", 0, true},
		{"", "", 0, true},
	}
	for _, c := range cases {
		gpu, num, err := parseGPU(c.in)
		if (err != nil) != c.wantErr {
			t.Errorf("parseGPU(%q) err=%v wantErr=%v", c.in, err, c.wantErr)
			continue
		}
		if err == nil && (gpu != c.wantGPU || num != c.wantNum) {
			t.Errorf("parseGPU(%q)=(%q,%d) want (%q,%d)", c.in, gpu, num, c.wantGPU, c.wantNum)
		}
	}
}

func TestNormalizeModelID(t *testing.T) {
	cases := map[string]string{
		"red-snow":       "red-snow",
		"red-snow[1m]":   "red-snow",
		"red-snow[200k]": "red-snow",
		"a[1m][x]":       "a[1m]",
		"":               "",
	}
	for in, want := range cases {
		if got := normalizeModelID(in); got != want {
			t.Errorf("normalizeModelID(%q)=%q want %q", in, got, want)
		}
	}
}

func TestModelValidate(t *testing.T) {
	good := []*Model{
		{ID: "red-snow", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB", "1xB300-270GB"}, Context: 1048576, LoopGuard: loopGuardOn, ExtraArgs: []string{"--enable-prefix-caching"}},
		{ID: "rp-vllm", Provider: providerRunPod, HFRepo: "Owner/Model", GPUs: []string{"1xNVIDIA B300 SXM6 AC"}, Context: 131072, DiskGB: 300, GenerationConfig: map[string]any{"temperature": 0.7}},
		{ID: "rp-sglang", Provider: providerRunPod, Runtime: runtimeSGLang, HFRepo: "Owner/Model", GPUs: []string{"2xNVIDIA B200"}, Context: 131072, DiskGB: 80, Volume: "vol-123", Image: "lmsysorg/sglang:v0.5.20-cu130", ExtraArgs: []string{"--disable-cuda-graph"}},
		{ID: "neb-sglang", Provider: providerNebius, Runtime: runtimeSGLang, HFRepo: "Owner/Model", GPUs: []string{"1xgpu-b300-sxm/1gpu-24vcpu-346gb"}, Context: 131072, DiskGB: 350, Volume: "fs-abc"},
	}
	for _, m := range good {
		m.normalize()
		if err := m.validate(); err != nil {
			t.Fatalf("good model %s rejected: %v", m.ID, err)
		}
		if m.MaxBatchSize != defaultMaxBatchSize {
			t.Errorf("%s normalize MaxBatchSize=%d want %d", m.ID, m.MaxBatchSize, defaultMaxBatchSize)
		}
	}
	if good[0].Provider != providerDeepInfra || good[0].Runtime != "" {
		t.Errorf("deepinfra defaults wrong: provider=%q runtime=%q", good[0].Provider, good[0].Runtime)
	}
	if good[1].Runtime != runtimeVLLM {
		t.Errorf("runpod default runtime=%q want %q", good[1].Runtime, runtimeVLLM)
	}

	bad := []struct {
		name string
		m    *Model
	}{
		{"bad id", &Model{ID: "bad id!", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB"}, Context: 1}},
		{"no slash", &Model{ID: "ok", HFRepo: "noslash", GPUs: []string{"2xH200-141GB"}, Context: 1}},
		{"extra slash", &Model{ID: "ok", HFRepo: "a/b/c", GPUs: []string{"2xH200-141GB"}, Context: 1}},
		{"bad gpu", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"H200"}, Context: 1}},
		{"zero context", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB"}, Context: 0}},
		{"bad gen key", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB"}, Context: 1, GenerationConfig: map[string]any{"presence": 1.5}}},
		{"non-numeric gen val", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB"}, Context: 1, GenerationConfig: map[string]any{"top_p": "0.9"}}},
		{"spec without method", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB"}, Context: 1, SpeculativeConfig: map[string]any{"model": "Owner/Draft"}}},
		{"bad loop guard", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"2xH200-141GB"}, Context: 1, LoopGuard: "auto"}},
		{"no gpus", &Model{ID: "ok", HFRepo: "Owner/Model", Context: 1}},
		{"duplicate gpu", &Model{ID: "ok", HFRepo: "Owner/Model", GPUs: []string{"1xA100-80GB", "1xA100-80GB"}, Context: 1}},
		{"unknown provider", &Model{ID: "ok", Provider: "unknown", HFRepo: "Owner/Model", GPUs: []string{"1xA100"}, Context: 1, DiskGB: 100}},
		{"deepinfra runtime", &Model{ID: "ok", Provider: providerDeepInfra, Runtime: runtimeVLLM, HFRepo: "Owner/Model", GPUs: []string{"1xH200-141GB"}, Context: 1}},
		{"deepinfra image", &Model{ID: "ok", Provider: providerDeepInfra, Image: "vllm/vllm-openai:v0.34.0", HFRepo: "Owner/Model", GPUs: []string{"1xH200-141GB"}, Context: 1}},
		{"deepinfra disk_gb", &Model{ID: "ok", Provider: providerDeepInfra, DiskGB: 200, HFRepo: "Owner/Model", GPUs: []string{"1xH200-141GB"}, Context: 1}},
		{"deepinfra volume", &Model{ID: "ok", Provider: providerDeepInfra, Volume: "vol-1", HFRepo: "Owner/Model", GPUs: []string{"1xH200-141GB"}, Context: 1}},
		{"runpod missing disk_gb", &Model{ID: "ok", Provider: providerRunPod, HFRepo: "Owner/Model", GPUs: []string{"1xNVIDIA B200"}, Context: 1}},
		{"nebius negative disk_gb", &Model{ID: "ok", Provider: providerNebius, DiskGB: -10, HFRepo: "Owner/Model", GPUs: []string{"1xgpu-b300-sxm/1gpu-24vcpu-346gb"}, Context: 1}},
		{"invalid runtime", &Model{ID: "ok", Provider: providerRunPod, Runtime: "tgi", DiskGB: 100, HFRepo: "Owner/Model", GPUs: []string{"1xNVIDIA B200"}, Context: 1}},
		{"sglang generation_config", &Model{ID: "ok", Provider: providerRunPod, Runtime: runtimeSGLang, DiskGB: 100, HFRepo: "Owner/Model", GPUs: []string{"1xNVIDIA B200"}, Context: 1, GenerationConfig: map[string]any{"temperature": 0.7}}},
		{"sglang speculative_config", &Model{ID: "ok", Provider: providerNebius, Runtime: runtimeSGLang, DiskGB: 100, HFRepo: "Owner/Model", GPUs: []string{"1xgpu-b300-sxm/1gpu-24vcpu-346gb"}, Context: 1, SpeculativeConfig: map[string]any{"method": "dflash"}}},
		{"nebius gpu without preset", &Model{ID: "ok", Provider: providerNebius, DiskGB: 100, HFRepo: "Owner/Model", GPUs: []string{"1xgpu-b300-sxm"}, Context: 1}},
		{"nebius gpu empty preset", &Model{ID: "ok", Provider: providerNebius, DiskGB: 100, HFRepo: "Owner/Model", GPUs: []string{"1xgpu-b300-sxm/"}, Context: 1}},
		{"nebius gpu empty platform", &Model{ID: "ok", Provider: providerNebius, DiskGB: 100, HFRepo: "Owner/Model", GPUs: []string{"1x/1gpu-24vcpu-346gb"}, Context: 1}},
		{"image with whitespace", &Model{ID: "ok", Provider: providerRunPod, DiskGB: 100, Image: "bad image", HFRepo: "Owner/Model", GPUs: []string{"1xNVIDIA B200"}, Context: 1}},
	}
	for _, c := range bad {
		if err := c.m.validate(); err == nil {
			t.Errorf("bad model %q accepted", c.name)
		}
	}
}

func newTestStore(t *testing.T) *store {
	t.Helper()
	return &store{
		models:          map[string]*Model{},
		lastUsed:        map[string]int64{},
		runStart:        map[string]int64{},
		lastRunning:     map[string]int64{},
		createUncertain: map[string]int64{},
		failedGPUs:      map[string]map[string]int64{},
		provisionErr:    map[string]string{},
		idLocks:         map[string]*sync.Mutex{},
		path:            filepath.Join(t.TempDir(), "state.json"),
	}
}

func TestStoreAddRemovePersist(t *testing.T) {
	s := newTestStore(t)
	m := &Model{ID: "red-snow", HFRepo: "Owner/Model", GPU: "2xH200-141GB", Context: 1048576}
	m.normalize()
	if err := s.add(m); err != nil {
		t.Fatalf("add: %v", err)
	}
	if err := s.add(m); err == nil {
		t.Error("duplicate add should fail")
	}
	if !s.has("red-snow") {
		t.Error("has(red-snow) false after add")
	}

	// get returns a copy (mutation must not leak into the store).
	got, _ := s.get("red-snow")
	got.HFRepo = "Mutated/X"
	again, _ := s.get("red-snow")
	if again.HFRepo != "Owner/Model" {
		t.Error("get did not return an independent copy")
	}

	// Persistence round-trip.
	s2 := &store{models: map[string]*Model{}, lastUsed: map[string]int64{}, runStart: map[string]int64{}}
	s2.load(s.path)
	if !s2.has("red-snow") {
		t.Fatal("reloaded store missing model")
	}
	reloaded, _ := s2.get("red-snow")
	if len(reloaded.GPUs) != 1 || reloaded.GPUs[0] != "2xH200-141GB" || reloaded.Context != 1048576 {
		t.Errorf("reloaded model wrong: %+v", reloaded)
	}

	if _, ok := s.remove("red-snow"); !ok {
		t.Error("remove returned not-ok")
	}
	if s.has("red-snow") {
		t.Error("model still present after remove")
	}
	s3 := &store{models: map[string]*Model{}, lastUsed: map[string]int64{}, runStart: map[string]int64{}}
	s3.load(s.path)
	if s3.has("red-snow") {
		t.Error("removed model persisted")
	}
}

func TestStoreActivity(t *testing.T) {
	s := newTestStore(t)
	m := &Model{ID: "m", HFRepo: "O/M", GPU: "1xA100-80GB", Context: 1024}
	m.normalize()
	_ = s.add(m)
	s.markUsed("m", 100)
	s.markRunning("m", 90)
	last, run := s.activity("m")
	if last != 100 || run != 90 {
		t.Errorf("activity=(%d,%d) want (100,90)", last, run)
	}
	s.clearRunning("m")
	_, run = s.activity("m")
	if run != 0 {
		t.Errorf("runStart=%d after clear want 0", run)
	}
	// markUsed for an unknown model is a no-op.
	s.markUsed("ghost", 500)
	if l, _ := s.activity("ghost"); l != 0 {
		t.Error("markUsed recorded an unknown model")
	}
}

func TestApplyConfigDefaults(t *testing.T) {
	origConfig := getConfig()
	t.Cleanup(func() { restoreConfig(origConfig) })

	cfg := applyConfigYAML(nil)
	if cfg.IdleMinutes != defaultIdleMinutes {
		t.Errorf("defaults not applied: %+v", cfg)
	}
	if !strings.HasSuffix(cfg.StateFile, "gpu-autoscale-state.json") {
		t.Errorf("state file default=%q want gpu-autoscale-state.json suffix", cfg.StateFile)
	}

	cfg = applyConfigYAML([]byte("idle-minutes: 5\nnebius-project-id: project-e00abc\n"))
	if cfg.IdleMinutes != 5 || cfg.NebiusProjectID != "project-e00abc" {
		t.Errorf("parsed config=%+v want idle=5 nebius-project-id=project-e00abc", cfg)
	}
}

// DeepInfra reserves a deleted deployment's name, so re-creating "red-snow" under the same name
// failed with "Model name 'Pandoks/red-snow' is already in use".
func TestDeploymentNameIsFreshAndSafe(t *testing.T) {
	first := deploymentName("Red-Snow_5.3", time.Unix(1_800_000_000, 0))
	second := deploymentName("Red-Snow_5.3", time.Unix(1_800_000_001, 0))
	if first == second {
		t.Errorf("names repeat across creates: %q", first)
	}
	if !regexp.MustCompile(`^red-snow-5-3-[a-z0-9]+$`).MatchString(first) {
		t.Errorf("unsafe deployment name %q", first)
	}
}

func TestDICreateBody(t *testing.T) {
	m := &Model{
		ID: "red-snow", HFRepo: "Owner/Model", Revision: "abc123", GPU: "2xH200-141GB",
		Context: 1048576, ToolParser: "glm47", ReasoningParser: "glm45", EnableThinking: true,
		GenerationConfig:  map[string]any{"presence_penalty": 1.5},
		SpeculativeConfig: map[string]any{"method": "dflash", "model": "Owner/Draft", "num_speculative_tokens": 8},
		ExtraArgs:         []string{"--gpu-memory-utilization", "0.9"},
	}
	m.normalize()
	body := diCreateBody(m, "2xH200-141GB", "red-snow-abc")

	if body["model_name"] != "red-snow-abc" || body["gpu"] != "H200-141GB" || body["num_gpus"] != 2 || body["max_batch_size"] != defaultMaxBatchSize {
		t.Errorf("base fields wrong: %+v", body)
	}
	settings := body["settings"].(map[string]any)
	if settings["min_instances"] != 1 || settings["max_instances"] != 1 {
		t.Errorf("settings wrong: %+v", settings)
	}
	hf := body["hf"].(map[string]any)
	if hf["repo"] != "Owner/Model" || hf["revision"] != "abc123" {
		t.Errorf("hf wrong: %+v", hf)
	}
	sa := body["standard_args"].(map[string]any)
	if sa["max_context_size"] != int64(1048576) || sa["kv_cache_dtype"] != "fp8" {
		t.Errorf("standard_args wrong: %+v", sa)
	}
	if _, ok := sa["quantization"]; ok {
		t.Error("quantization should be absent when unset")
	}
	extraArgs := body["extra_args"].([]string)
	joined := ""
	for _, a := range extraArgs {
		joined += a + " "
	}
	for _, want := range []string{"--enable-auto-tool-choice", "glm47", "--reasoning-parser", "glm45", "enable_thinking",
		`--override-generation-config {"presence_penalty":1.5}`,
		`--speculative-config {"method":"dflash","model":"Owner/Draft","num_speculative_tokens":8}`,
		"--gpu-memory-utilization 0.9"} {
		if !contains(joined, want) {
			t.Errorf("extra_args missing %q: %v", want, extraArgs)
		}
	}

	// With quantization set and no parsers: extra_args omitted, quantization present.
	m2 := &Model{ID: "x", HFRepo: "O/M", GPU: "1xA100-80GB", Context: 4096, Quantization: "fp8"}
	m2.normalize()
	b2 := diCreateBody(m2, "1xA100-80GB", "x-abc")
	if _, ok := b2["extra_args"]; ok {
		t.Error("extra_args should be omitted with no parsers")
	}
	if b2["standard_args"].(map[string]any)["quantization"] != "fp8" {
		t.Error("quantization not set")
	}
}

func TestDashboardStatus(t *testing.T) {
	if dashboardStatus(nil) != "scaled-to-zero" {
		t.Error("nil should be scaled-to-zero")
	}
	if dashboardStatus(&deployment{Status: "stopped"}) != "scaled-to-zero" {
		t.Error("stopped should map to scaled-to-zero")
	}
	if dashboardStatus(&deployment{Status: "running"}) != "running" {
		t.Error("running mismatch")
	}
	if dashboardStatus(&deployment{Status: "failed"}) != "failed" {
		t.Error("failed mismatch")
	}
	if dashboardStatus(&deployment{Status: "downloading"}) != "downloading" {
		t.Error("downloading mismatch")
	}
	if dashboardStatus(&deployment{Status: "stopping"}) != "stopping" {
		t.Error("stopping mismatch")
	}
}

func TestRewriteModel(t *testing.T) {
	out := rewriteModel([]byte(`{"model":"red-snow[1m]","messages":[]}`), "Pandoks/red-snow", false, true)
	var parsed map[string]any
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("output not json: %v", err)
	}
	if parsed["model"] != "Pandoks/red-snow" {
		t.Errorf("model=%v want Pandoks/red-snow", parsed["model"])
	}
	if _, ok := parsed["messages"]; !ok {
		t.Error("messages dropped")
	}
	// Invalid JSON is returned unchanged.
	bad := []byte(`not json`)
	if string(rewriteModel(bad, "x", false, true)) != "not json" {
		t.Error("invalid json should be unchanged")
	}
	if _, ok := parsed["thinking"]; ok {
		t.Error("thinking set for a model with thinking on")
	}

	// A model with thinking off turns it off in each request, in the client's format.
	json.Unmarshal(rewriteModel([]byte(`{"messages":[]}`), "x", true, true), &parsed)
	if thinking, _ := parsed["thinking"].(map[string]any); thinking["type"] != "disabled" {
		t.Errorf("anthropic thinking=%v want disabled", parsed["thinking"])
	}
	parsed = nil
	json.Unmarshal(rewriteModel([]byte(`{"messages":[],"chat_template_kwargs":{"a":1}}`), "x", true, false), &parsed)
	if kwargs, _ := parsed["chat_template_kwargs"].(map[string]any); kwargs["enable_thinking"] != false || kwargs["a"] != float64(1) {
		t.Errorf("openai chat_template_kwargs=%v", parsed["chat_template_kwargs"])
	}
}

func TestShouldStop(t *testing.T) {
	const idle = int64(1800) // 30 min
	now := int64(1_000_000)
	cases := []struct {
		name               string
		lastUsed, runStart int64
		want               bool
	}{
		{"active recently", now - 10, now - 100, false},
		{"idle past window", now - 3600, now - 4000, true},
		{"woken never used, past window", 0, now - 3600, true},
		{"woken never used, within window", 0, now - 10, false},
		{"busy for days stays up", now - 5, now - 999999, false},
		{"no deployment record", 0, 0, false},
	}
	for _, c := range cases {
		if got := shouldStop(c.lastUsed, c.runStart, now, idle); got != c.want {
			t.Errorf("%s: shouldStop=%v want %v", c.name, got, c.want)
		}
	}
}

func TestMatchDeepInfraDeployment(t *testing.T) {
	all := []diDeployment{
		{DeployID: "DEP1", ModelName: "Pandoks/flash", Status: "running"},
		{DeployID: "DEP2", ModelName: "Pandoks/flash-tpc43r", Status: "deploying"},
		{DeployID: "DEP-DEL", ModelName: "Pandoks/deleted-m", Status: "deleted"},
		{DeployID: "DEP-DELING", ModelName: "Pandoks/deleting-m", Status: "deleting"},
		{DeployID: "DEP-FOREIGN", ModelName: "other/flash", Status: "running"},
		{DeployID: "DEP-FOREIGN-ONLY", ModelName: "other/only-foreign", Status: "running"},
	}

	cases := []struct {
		name   string
		model  *Model
		wantID string
	}{
		{"exact deploy id with non-matching name", &Model{ID: "flash", DeployID: "DEP1", DeployName: "Pandoks/unrelated"}, "DEP1"},
		{"exact deploy id with empty name", &Model{ID: "flash", DeployID: "DEP1"}, "DEP1"},
		{"exact owner-prefixed name with stale id", &Model{ID: "flash", DeployID: "stale", DeployName: "Pandoks/flash"}, "DEP1"},
		{"bare pre-create name matches owner-prefixed listing", &Model{ID: "flash", DeployName: "flash-tpc43r"}, "DEP2"},
		{"owner-prefixed name rejects foreign owner with same bare name", &Model{ID: "only-foreign", DeployID: "stale", DeployName: "Pandoks/only-foreign"}, ""},
		{"unprovisioned model rejects foreign suffix", &Model{ID: "flash"}, ""},
		{"stale id and name reject foreign suffix", &Model{ID: "flash", DeployID: "stale", DeployName: "Pandoks/missing"}, ""},
		{"deleted status ignored", &Model{ID: "m", DeployID: "DEP-DEL", DeployName: "Pandoks/deleted-m"}, ""},
		{"deleting status ignored", &Model{ID: "m", DeployID: "DEP-DELING", DeployName: "Pandoks/deleting-m"}, ""},
	}
	for _, c := range cases {
		dep := matchDeepInfraDeployment(all, c.model)
		gotID := ""
		if dep != nil {
			gotID = dep.ID
		}
		if gotID != c.wantID {
			t.Errorf("%s: matched %q want %q", c.name, gotID, c.wantID)
		}
	}
}

func TestAddRollbackOnSaveFailure(t *testing.T) {
	// An unwritable state path makes saveLocked fail; add must roll back so the model isn't left
	// half-added in memory.
	s := &store{models: map[string]*Model{}, lastUsed: map[string]int64{}, runStart: map[string]int64{},
		idLocks: map[string]*sync.Mutex{}, path: filepath.Join(t.TempDir(), "nonexistent-dir\x00bad", "s.json")}
	m := &Model{ID: "x", HFRepo: "O/M", GPU: "1xA100-80GB", Context: 1024}
	m.normalize()
	if err := s.add(m); err == nil {
		t.Error("add should fail when persistence fails")
	}
	if s.has("x") {
		t.Error("add must roll back the in-memory entry on persistence failure")
	}
}

// State saved before GPU lists has one "gpu", which is both the choice and the deployment's GPU.
func TestNormalizeKeepsSingleGPUState(t *testing.T) {
	var m Model
	if err := json.Unmarshal([]byte(`{"id":"m","hf_repo":"O/M","gpu":"1xB300-270GB","context":1024,"deploy_id":"D1"}`), &m); err != nil {
		t.Fatal(err)
	}
	m.normalize()
	if err := m.validate(); err != nil {
		t.Fatalf("old state rejected: %v", err)
	}
	if len(m.GPUs) != 1 || m.GPUs[0] != "1xB300-270GB" || m.GPU != "1xB300-270GB" {
		t.Errorf("GPUs=%v GPU=%q", m.GPUs, m.GPU)
	}
}

func TestRankGPUs(t *testing.T) {
	catalog := []gpuOption{
		{Name: "1xB300-270GB", USDPerHour: 4.89, Available: false},
		{Name: "2xH200-141GB", USDPerHour: 5.38, Available: true},
		{Name: "1xH200-141GB", USDPerHour: 2.69, Available: true},
		{Name: "2xA100-80GB", USDPerHour: 1.78, Available: true},
		{Name: "1xRTXPRO6000-96GB", USDPerHour: 1.78, Available: true},
		{Name: "1xUnpriced-A", USDPerHour: 0, Available: true},
		{Name: "1xUnpriced-B", USDPerHour: 0, Available: true},
	}
	wanted := []string{"1xUnpriced-A", "2xH200-141GB", "1xB300-270GB", "1xRTXPRO6000-96GB", "1xH200-141GB", "2xA100-80GB", "1xUnpriced-B", "8xB200-180GB"}
	got := rankGPUs(wanted, catalog, map[string]bool{"1xH200-141GB": true})
	want := []string{"1xRTXPRO6000-96GB", "2xA100-80GB", "2xH200-141GB", "1xUnpriced-A", "1xUnpriced-B"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("rankGPUs=%v want %v", got, want)
	}
	if got := rankGPUs([]string{"1xB300-270GB"}, catalog, nil); len(got) != 0 {
		t.Errorf("only unavailable GPUs gave %v", got)
	}
}

// A start without capacity is accepted, and DeepInfra later returns the deployment to stopped with a
// fail reason, as with "no capacity for 1xB300-270GB right now, try again later".
func TestStartFailed(t *testing.T) {
	started := time.Date(2026, 11, 6, 19, 50, 0, 0, time.UTC).Unix()
	failed := (&diDeployment{Status: "stopped", FailReason: "no capacity for 1xB300-270GB right now, try again later", UpdatedAt: "2026-11-06T19:56:00+00:00"}).toDeployment()
	if !failed.startFailed(started) {
		t.Error("stopped with a fail reason after the start should count as a failed start")
	}
	if failed.startFailed(0) {
		t.Error("a deployment nobody started has no failed start")
	}
	if failed.startFailed(started + 3600) {
		t.Error("a fail reason from before the start is stale")
	}
	idle := (&diDeployment{Status: "stopped", UpdatedAt: "2026-11-06T19:56:00+00:00"}).toDeployment()
	if idle.startFailed(started) {
		t.Error("stopped without a fail reason is a normal stop")
	}
	starting := *failed
	starting.Status = "deploying"
	if starting.startFailed(started) {
		t.Error("a deployment still starting has not failed")
	}
}

func TestNeedsRedeploy(t *testing.T) {
	old := &Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xH200-141GB", "2xA100-80GB"}, Context: 1024,
		GenerationConfig: map[string]any{"presence_penalty": 1.5}, DeployID: "D1", GPU: "1xH200-141GB",
		Endpoint: "https://old.example", EndpointKey: "secret-key"}
	old.normalize()
	edit := func(change func(*Model)) *Model {
		m := *old
		m.DeployID, m.GPU, m.Endpoint, m.EndpointKey = "", "", "", ""
		m.GenerationConfig = map[string]any{"presence_penalty": 1.5}
		change(&m)
		return &m
	}
	cases := []struct {
		name   string
		change func(*Model)
		want   bool
	}{
		{"nothing", func(m *Model) {}, false},
		{"name in Claude Code", func(m *Model) { m.DisplayName = "New" }, false},
		{"loop guard", func(m *Model) { m.LoopGuard = loopGuardOn }, false},
		{"max input tokens", func(m *Model) { m.MaxInputTokens = 49152 }, false},
		{"GPU added", func(m *Model) { m.GPUs = append([]string{"1xB300-270GB"}, m.GPUs...) }, false},
		{"other GPU removed", func(m *Model) { m.GPUs = []string{"1xH200-141GB"} }, false},
		{"deployed GPU removed", func(m *Model) { m.GPUs = []string{"2xA100-80GB"} }, true},
		{"context", func(m *Model) { m.Context = 2048 }, true},
		{"sampling", func(m *Model) { m.GenerationConfig = map[string]any{"presence_penalty": 1.0} }, true},
		{"repo", func(m *Model) { m.HFRepo = "O/Other" }, true},
		{"provider", func(m *Model) { m.Provider = providerRunPod }, true},
		{"runtime", func(m *Model) { m.Runtime = runtimeSGLang }, true},
		{"image", func(m *Model) { m.Image = "custom/image:1" }, true},
		{"extra_args", func(m *Model) { m.ExtraArgs = []string{"--flag"} }, true},
		{"disk_gb", func(m *Model) { m.DiskGB = 250 }, true},
		{"volume", func(m *Model) { m.Volume = "vol-1" }, true},
	}
	for _, c := range cases {
		if got := edit(c.change).needsRedeploy(old); got != c.want {
			t.Errorf("%s: needsRedeploy=%v want %v", c.name, got, c.want)
		}
	}
}

// An empty config map in state (as the list view can leave it) is unset, not a change to redeploy for.
func TestEmptyConfigMapsAreUnset(t *testing.T) {
	var old Model
	if err := json.Unmarshal([]byte(`{"id":"m","hf_repo":"O/M","gpus":["1xH200-141GB"],"context":1024,"generation_config":{},"speculative_config":{},"deploy_id":"D1","gpu":"1xH200-141GB"}`), &old); err != nil {
		t.Fatal(err)
	}
	old.normalize()
	if old.GenerationConfig != nil || old.SpeculativeConfig != nil {
		t.Errorf("empty maps normalized to %v and %v, want nil", old.GenerationConfig, old.SpeculativeConfig)
	}
	// The dashboard's next edit omits both maps, so it arrives with them nil.
	edit := Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xH200-141GB"}, Context: 1024, GPU: "1xH200-141GB"}
	edit.normalize()
	if edit.needsRedeploy(&old) {
		t.Error("edit with no sampling or speculative config needs a redeploy")
	}
}

func TestRecentlyFailedExpires(t *testing.T) {
	s := newTestStore(t)
	m := &Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xA100-80GB"}, Context: 1024}
	_ = s.add(m)
	s.markGPUFailed("m", "1xA100-80GB", 1000)
	if !s.recentlyFailed("m", 1000+gpuRetryAfter-1)["1xA100-80GB"] {
		t.Error("GPU should be skipped within the retry window")
	}
	if s.recentlyFailed("m", 1000+gpuRetryAfter)["1xA100-80GB"] {
		t.Error("GPU should be retried after the window")
	}
}

func TestClearFailedGPUs(t *testing.T) {
	s := newTestStore(t)
	for _, id := range []string{"m", "other"} {
		_ = s.add(&Model{ID: id, HFRepo: "O/M", GPUs: []string{"1xA100-80GB"}, Context: 1024})
		s.markGPUFailed(id, "1xA100-80GB", 1000)
	}
	s.clearFailedGPUs("m")
	if s.recentlyFailed("m", 1000)["1xA100-80GB"] {
		t.Error("cleared model should not skip its GPU")
	}
	if !s.recentlyFailed("other", 1000)["1xA100-80GB"] {
		t.Error("clearing one model must not forget another model's failed GPU")
	}
}

func TestUpdateModelKeepsFailedGPUsUnlessSettingsChange(t *testing.T) {
	orig := modelStore
	t.Cleanup(func() { modelStore = orig })
	now := time.Now().Unix()
	cases := []struct {
		name     string
		change   func(*Model)
		wantKept bool
	}{
		{"display name only", func(m *Model) { m.DisplayName = "Renamed" }, true},
		{"deployed GPU unchecked", func(m *Model) { m.GPUs = []string{"2xA100-80GB"} }, true},
		{"context", func(m *Model) { m.Context = 2048 }, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := newTestStore(t)
			modelStore = s
			// GPU is set, as after a deployment, so removing it from the list counts as needing a redeploy.
			fixture := &Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xH200-141GB", "2xA100-80GB"}, GPU: "1xH200-141GB", Context: 1024}
			fixture.normalize() // as add and load do, so an edit doesn't look like a MaxBatchSize change
			if err := s.add(fixture); err != nil {
				t.Fatal(err)
			}
			s.markGPUFailed("m", "2xA100-80GB", now)
			m, _ := s.get("m")
			c.change(m)
			body, _ := json.Marshal(m)
			if resp := updateModelResponse("", body); resp.StatusCode != http.StatusOK {
				t.Fatalf("update status %d: %s", resp.StatusCode, resp.Body)
			}
			if got := s.recentlyFailed("m", now)["2xA100-80GB"]; got != c.wantKept {
				t.Errorf("failed GPU kept=%v want %v", got, c.wantKept)
			}
		})
	}
}

// A settings change that fails to persist is rejected, so the failed GPU must stay skipped.
func TestUpdateModelKeepsFailedGPUsWhenPersistFails(t *testing.T) {
	orig := modelStore
	t.Cleanup(func() { modelStore = orig })
	now := time.Now().Unix()
	s := newTestStore(t)
	modelStore = s
	fixture := &Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xH200-141GB", "2xA100-80GB"}, GPU: "1xH200-141GB", Context: 1024}
	fixture.normalize()
	if err := s.add(fixture); err != nil {
		t.Fatal(err)
	}
	s.markGPUFailed("m", "2xA100-80GB", now)
	s.path = filepath.Join(t.TempDir(), "nonexistent-dir\x00bad", "s.json")
	m, _ := s.get("m")
	m.Context = 2048
	body, _ := json.Marshal(m)
	if resp := updateModelResponse("", body); resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("update status %d, want 500: %s", resp.StatusCode, resp.Body)
	}
	if !s.recentlyFailed("m", now)["2xA100-80GB"] {
		t.Error("failed GPU cleared although the update was not persisted")
	}
}

func TestListModelsReturnsMaxBatchSize(t *testing.T) {
	orig := modelStore
	t.Cleanup(func() { modelStore = orig })
	s := newTestStore(t)
	modelStore = s
	fixture := &Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xH200-141GB"}, Context: 1024, MaxBatchSize: 128}
	fixture.normalize()
	if err := s.add(fixture); err != nil {
		t.Fatal(err)
	}
	var out struct {
		Models []modelView `json:"models"`
	}
	if err := json.Unmarshal(listModelsResponse("").Body, &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Models) != 1 || out.Models[0].MaxBatchSize != 128 {
		t.Errorf("listed models %+v, want max_batch_size 128", out.Models)
	}
}

func TestStoreUpdate(t *testing.T) {
	s := newTestStore(t)
	m := &Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xA100-80GB"}, Context: 1024}
	_ = s.add(m)
	if err := s.update(&Model{ID: "ghost", HFRepo: "O/M", GPUs: []string{"1xA100-80GB"}, Context: 1024}); err == nil {
		t.Error("update of an unknown model should fail")
	}
	if err := s.update(&Model{ID: "m", HFRepo: "O/M", GPUs: []string{"2xA100-80GB", "1xA100-80GB"}, Context: 2048}); err != nil {
		t.Fatalf("update: %v", err)
	}
	s2 := newTestStore(t)
	s2.load(s.path)
	if got, _ := s2.get("m"); got.Context != 2048 || len(got.GPUs) != 2 {
		t.Errorf("update not persisted: %+v", got)
	}

	s.path = filepath.Join(t.TempDir(), "nonexistent-dir\x00bad", "s.json")
	if err := s.update(&Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xA100-80GB"}, Context: 4096}); err == nil {
		t.Error("update should fail when persistence fails")
	}
	if got, _ := s.get("m"); got.Context != 2048 {
		t.Errorf("failed update not rolled back: context=%d", got.Context)
	}
}

func contains(s, sub string) bool {
	return len(sub) == 0 || (len(s) >= len(sub) && indexOf(s, sub) >= 0)
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestMaxInputTokens(t *testing.T) {
	old := modelStore
	t.Cleanup(func() { modelStore = old })
	modelStore = newTestStore(t)
	if err := modelStore.add(&Model{ID: "m", HFRepo: "O/M", GPUs: []string{"1xA100-80GB"}, Context: 1 << 20, MaxInputTokens: 1000}); err != nil {
		t.Fatal(err)
	}
	compactedFloors.Lock()
	clear(compactedFloors.m)
	compactedFloors.Unlock()

	// Shaped like Claude Code 2.1.310's requests: text blocks after a reminder, the compaction prompt in
	// the last user message with a system message after it, and the summary in the first message.
	pad := func(n int) string { return strings.Repeat("a", n) }
	user := func(texts ...string) map[string]any {
		var blocks []any
		for _, s := range append([]string{"<system-reminder>context</system-reminder>"}, texts...) {
			blocks = append(blocks, map[string]any{"type": "text", "text": s})
		}
		return map[string]any{"role": "user", "content": blocks}
	}
	reply := map[string]any{"role": "assistant", "content": "ok"}
	attached := map[string]any{"role": "system", "content": "re-read files"}
	compact := user("CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\n\nYour task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests.")
	summary := "This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\n" + pad(4500)
	req := func(msgs ...any) []byte {
		b, _ := json.Marshal(map[string]any{"model": "m", "messages": msgs})
		return b
	}
	afterCompaction := req(user(summary), attached, reply, user("go on"))
	floor := len(afterCompaction) / 3

	cases := []struct {
		name   string
		format string
		body   []byte
		limit  int // 0 when the request should go upstream
	}{
		{"over the cap", "claude", req(user(pad(4000))), 1000},
		{"under the cap", "claude", req(user(pad(2000))), 0},
		{"from an OpenAI client", "openai", req(user(pad(4000))), 0},
		{"compaction prompt in old history only", "claude", req(compact, reply, user(pad(4000))), 1000},
		{"compaction", "claude", req(user(pad(4000)), reply, compact, attached), 0},
		{"first request after a compaction", "claude", afterCompaction, 0},
		{"compacted conversation grown by under a quarter of the cap", "claude", req(user(summary), attached, reply, user("go on", pad(600))), 0},
		{"compacted conversation grown by more", "claude", req(user(summary), attached, reply, user("go on", pad(1200))), floor + 250},
		{"compaction of the compacted conversation", "claude", req(user(summary), attached, reply, user(pad(9000)), reply, compact), 0},
	}
	for _, c := range cases {
		r := &executorRequest{ExecutorRequest: pluginapi.ExecutorRequest{Model: "m", SourceFormat: c.format, Payload: c.body}}
		_, _, _, _, _, errResp := prepareUpstream(r)
		var env pluginabi.Envelope
		_ = json.Unmarshal(errResp, &env)
		e := env.Error
		if c.limit == 0 {
			// It goes on to the deployment, which has no host here, so it fails there instead.
			if e == nil || e.HTTPStatus == 400 {
				t.Errorf("%s: got %+v, want it passed upstream", c.name, e)
			}
			continue
		}
		want := fmt.Sprintf(`^prompt is too long: %d tokens > %d maximum$`, len(c.body)/3, c.limit)
		if e == nil || e.HTTPStatus != 400 || !regexp.MustCompile(want).MatchString(e.Message) {
			t.Errorf("%s: got %+v, want 400 matching %s", c.name, e, want)
		}
	}
}

func TestLegacyMigrationAndCredentials(t *testing.T) {
	dir := t.TempDir()
	newState := filepath.Join(dir, "gpu-autoscale-state.json")
	legacyState := filepath.Join(dir, "deepinfra-autoscale-state.json")
	legacyKey := filepath.Join(dir, "deepinfra-autoscale.key")

	legacyJSON := `[{"id":"red-snow","hf_repo":"Pandoks/Model","gpus":["1xH200-141GB"],"context":131072,"deploy_id":"D1","deepinfra_name":"Pandoks/red-snow-1","gpu":"1xH200-141GB"}]`
	if err := os.WriteFile(legacyState, []byte(legacyJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(legacyKey, []byte("legacy-di-key\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	origDir, origCredentials := snapshotCredentials()
	t.Cleanup(func() { restoreCredentials(origDir, origCredentials) })

	s := newTestStore(t)
	s.load(newState)
	m, ok := s.get("red-snow")
	if !ok {
		t.Fatal("legacy state model not loaded")
	}
	if m.Provider != providerDeepInfra || m.DeployName != "Pandoks/red-snow-1" || m.DeployID != "D1" {
		t.Fatalf("migrated model wrong: %+v", m)
	}

	m.DisplayName = "Renamed"
	if err := s.update(m); err != nil {
		t.Fatal(err)
	}
	stateInfo, err := os.Stat(newState)
	if err != nil {
		t.Fatalf("new state file missing: %v", err)
	}
	if perm := stateInfo.Mode().Perm(); perm != 0o600 {
		t.Errorf("new state file perm=%o want 0600", perm)
	}
	newRaw, err := os.ReadFile(newState)
	if err != nil {
		t.Fatalf("new state file not written: %v", err)
	}
	if !strings.Contains(string(newRaw), `"deploy_name": "Pandoks/red-snow-1"`) || strings.Contains(string(newRaw), "deepinfra_name") {
		t.Errorf("new state JSON should use deploy_name: %s", newRaw)
	}
	legacyAfter, _ := os.ReadFile(legacyState)
	if string(legacyAfter) != legacyJSON {
		t.Error("legacy state file was modified")
	}

	reloadedStore := newTestStore(t)
	reloadedStore.load(newState)
	reloadedModel, _ := reloadedStore.get("red-snow")
	if reloadedModel.DisplayName != "Renamed" {
		t.Errorf("reloaded display_name=%q want Renamed (new state must win over legacy file)", reloadedModel.DisplayName)
	}

	loadCredentials(newState)
	if got := providerCredential(providerDeepInfra); got != "legacy-di-key" {
		t.Fatalf("legacy key=%q want legacy-di-key", got)
	}

	nebiusCredential := testNebiusCredentialJSON(t, testNebiusRSAKey(t), false, "publickey-test123", "serviceaccount-test123", "serviceaccount-test123")
	nebiusBody, _ := json.Marshal(map[string]string{"provider": providerNebius, "api_key": nebiusCredential})

	cases := []struct {
		body       string
		wantCode   int
		providerID string
		wantVal    string
	}{
		{`{"api_key":"di-new-key"}`, http.StatusOK, providerDeepInfra, "di-new-key"},
		{`{"provider":"runpod","api_key":"rp-key-123"}`, http.StatusOK, providerRunPod, "rp-key-123"},
		{string(nebiusBody), http.StatusOK, providerNebius, nebiusCredential},
		{`{"provider":"nebius","api_key":"not json"}`, http.StatusBadRequest, "", ""},
		{`{"provider":"runpod","api_key":"bad key"}`, http.StatusBadRequest, "", ""},
		{`{"provider":"unknown","api_key":"abc"}`, http.StatusBadRequest, "", ""},
	}
	for _, c := range cases {
		resp := setAPIKeyResponse([]byte(c.body))
		if resp.StatusCode != c.wantCode {
			t.Errorf("PUT api-key %s: status=%d want %d (%s)", c.body, resp.StatusCode, c.wantCode, resp.Body)
			continue
		}
		if c.wantCode != http.StatusOK {
			continue
		}
		keyPath := filepath.Join(dir, "gpu-autoscale-"+c.providerID+".key")
		info, err := os.Stat(keyPath)
		if err != nil {
			t.Fatalf("key file missing at %s: %v", keyPath, err)
		}
		if perm := info.Mode().Perm(); perm != 0o600 {
			t.Errorf("%s key file perm=%o want 0600", c.providerID, perm)
		}
		if got := providerCredential(c.providerID); got != c.wantVal {
			t.Errorf("%s credential=%q want %q", c.providerID, got, c.wantVal)
		}
	}

	legacyKeyAfter, _ := os.ReadFile(legacyKey)
	if strings.TrimSpace(string(legacyKeyAfter)) != "legacy-di-key" {
		t.Error("legacy key file was modified")
	}

	loadCredentials(newState)
	if got := providerCredential(providerDeepInfra); got != "di-new-key" {
		t.Errorf("reloaded deepinfra key=%q want di-new-key", got)
	}
	if got := providerCredential(providerRunPod); got != "rp-key-123" {
		t.Errorf("reloaded runpod key=%q want rp-key-123", got)
	}
	if got := providerCredential(providerNebius); got != nebiusCredential {
		t.Errorf("reloaded nebius credential did not survive reload")
	}
}

func TestEndpointKeyAbsentFromManagementResponses(t *testing.T) {
	origStore := modelStore
	origDir, origCredentials := snapshotCredentials()
	t.Cleanup(func() {
		modelStore = origStore
		restoreCredentials(origDir, origCredentials)
	})

	s := newTestStore(t)
	modelStore = s
	loadCredentials(s.path)

	const injectedSecret = "injected-client-secret-should-be-dropped"
	const storedSecret = "super-secret-endpoint-bearer-token-999"

	addBody := `{"id":"rp-m","provider":"runpod","hf_repo":"O/M","gpus":["1xNVIDIA B300 SXM6 AC"],"context":32768,"disk_gb":300,"endpoint_key":"` + injectedSecret + `","deploy_id":"evil-id","deploy_name":"evil-name","gpu":"1xEVIL","endpoint":"https://evil.example"}`
	addResp := addModelResponse([]byte(addBody))
	if addResp.StatusCode != http.StatusOK {
		t.Fatalf("add failed: %d %s", addResp.StatusCode, addResp.Body)
	}
	if strings.Contains(string(addResp.Body), injectedSecret) || strings.Contains(string(addResp.Body), "endpoint_key") || strings.Contains(string(addResp.Body), "evil-id") {
		t.Fatalf("add leaked or accepted linkage fields: %s", addResp.Body)
	}
	added, _ := s.get("rp-m")
	if added.DeployID != "" || added.DeployName != "" || added.GPU != "" || added.Endpoint != "" || added.EndpointKey != "" {
		t.Fatalf("add persisted client-supplied linkage fields: %+v", added)
	}

	if err := s.setDeployment("rp-m", "pod-1", "rp-m-abc", "1xNVIDIA B300 SXM6 AC", "https://pod-1-8000.proxy.runpod.net", storedSecret); err != nil {
		t.Fatal(err)
	}

	listResp := listModelsResponse("")
	if strings.Contains(string(listResp.Body), storedSecret) || strings.Contains(string(listResp.Body), "endpoint_key") {
		t.Fatalf("GET models leaked endpoint_key: %s", listResp.Body)
	}

	editBody := `{"id":"rp-m","provider":"runpod","display_name":"Edited","hf_repo":"O/M","gpus":["1xNVIDIA B300 SXM6 AC"],"context":32768,"disk_gb":300,"endpoint_key":"` + injectedSecret + `"}`
	editResp := updateModelResponse("", []byte(editBody))
	if editResp.StatusCode != http.StatusOK {
		t.Fatalf("edit failed: %d %s", editResp.StatusCode, editResp.Body)
	}
	if strings.Contains(string(editResp.Body), storedSecret) || strings.Contains(string(editResp.Body), injectedSecret) || strings.Contains(string(editResp.Body), "endpoint_key") {
		t.Fatalf("PUT models leaked endpoint_key: %s", editResp.Body)
	}
	got, _ := s.get("rp-m")
	if got.EndpointKey != storedSecret {
		t.Errorf("stored endpoint_key=%q want %q preserved across non-redeploy edit", got.EndpointKey, storedSecret)
	}
}
