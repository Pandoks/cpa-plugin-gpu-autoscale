package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

type Model struct {
	ID                string         `json:"id"`
	Provider          string         `json:"provider,omitempty"`
	DisplayName       string         `json:"display_name,omitempty"`
	HFRepo            string         `json:"hf_repo"`
	Revision          string         `json:"revision,omitempty"`
	GPUs              []string       `json:"gpus"`
	Context           int64          `json:"context"`
	Runtime           string         `json:"runtime,omitempty"`
	Image             string         `json:"image,omitempty"`
	ExtraArgs         []string       `json:"extra_args,omitempty"`
	DiskGB            int            `json:"disk_gb,omitempty"`
	Volume            string         `json:"volume,omitempty"`
	Quantization      string         `json:"quantization,omitempty"`
	ToolParser        string         `json:"tool_parser,omitempty"`
	ReasoningParser   string         `json:"reasoning_parser,omitempty"`
	EnableThinking    bool           `json:"enable_thinking,omitempty"`
	MaxBatchSize      int            `json:"max_batch_size,omitempty"`
	GenerationConfig  map[string]any `json:"generation_config,omitempty"`
	SpeculativeConfig map[string]any `json:"speculative_config,omitempty"`
	LoopGuard         string         `json:"loop_guard,omitempty"`
	MaxInputTokens    int64          `json:"max_input_tokens,omitempty"`

	// Deployment linkage, learned at create/reconcile time and persisted in the 0600 state file.
	DeployID    string `json:"deploy_id,omitempty"`
	DeployName  string `json:"deploy_name,omitempty"`
	GPU         string `json:"gpu,omitempty"`
	Endpoint    string `json:"endpoint,omitempty"`
	EndpointKey string `json:"endpoint_key,omitempty"`
}

func (m *Model) UnmarshalJSON(data []byte) error {
	type modelAlias Model
	var aux struct {
		*modelAlias
		LegacyName string `json:"deepinfra_name"`
	}
	aux.modelAlias = (*modelAlias)(m)
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	if m.DeployName == "" && aux.LegacyName != "" {
		m.DeployName = aux.LegacyName
	}
	return nil
}

func (m Model) public() Model {
	m.EndpointKey = ""
	return m
}

const defaultMaxBatchSize = 64

var modelIDPattern = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`)

func (m *Model) validate() error {
	if !modelIDPattern.MatchString(m.ID) {
		return fmt.Errorf("invalid model id %q (allowed: letters, digits, . _ -, max 64)", m.ID)
	}

	providerID := strings.TrimSpace(m.Provider)
	if providerID == "" {
		providerID = providerDeepInfra
	}
	if _, err := lookupProvider(providerID); err != nil {
		return err
	}

	if strings.Count(m.HFRepo, "/") != 1 || strings.TrimSpace(m.HFRepo) != m.HFRepo || m.HFRepo == "" {
		return fmt.Errorf("invalid hf_repo %q (expected owner/name)", m.HFRepo)
	}
	if len(m.GPUs) == 0 {
		return fmt.Errorf("select at least one GPU")
	}
	seen := map[string]bool{}
	for _, gpu := range m.GPUs {
		if _, _, err := parseGPU(gpu); err != nil {
			return err
		}
		if seen[gpu] {
			return fmt.Errorf("gpu %q is listed twice", gpu)
		}
		seen[gpu] = true
	}

	if m.Context <= 0 {
		return fmt.Errorf("context must be positive")
	}
	if utf8.RuneCountInString(m.DisplayName) > 64 {
		return fmt.Errorf("display name is longer than 64 characters")
	}

	for key, value := range m.GenerationConfig {
		if !generationConfigKeys[key] {
			return fmt.Errorf("unsupported generation_config key %q", key)
		}
		if _, ok := value.(float64); !ok {
			return fmt.Errorf("generation_config %q must be a number", key)
		}
	}
	if m.SpeculativeConfig != nil {
		if method, _ := m.SpeculativeConfig["method"].(string); method == "" {
			return fmt.Errorf("speculative_config needs a method, e.g. dflash")
		}
	}

	switch m.LoopGuard {
	case "", loopGuardOff, loopGuardObserve, loopGuardOn:
	default:
		return fmt.Errorf("loop_guard must be on, observe or off, not %q", m.LoopGuard)
	}
	if m.MaxInputTokens < 0 {
		return fmt.Errorf("max_input_tokens must not be negative")
	}

	if providerID == providerDeepInfra {
		if m.Runtime != "" {
			return fmt.Errorf("runtime is not supported on deepinfra")
		}
		if m.Image != "" {
			return fmt.Errorf("image is not supported on deepinfra")
		}
		if m.DiskGB != 0 {
			return fmt.Errorf("disk_gb is not supported on deepinfra")
		}
		if m.Volume != "" {
			return fmt.Errorf("volume is not supported on deepinfra")
		}
		return nil
	}

	runtime := m.Runtime
	if runtime == "" {
		runtime = runtimeVLLM
	}
	switch runtime {
	case runtimeVLLM, runtimeSGLang:
	default:
		return fmt.Errorf("runtime must be %s or %s, not %q", runtimeVLLM, runtimeSGLang, m.Runtime)
	}
	if m.DiskGB <= 0 {
		return fmt.Errorf("disk_gb must be positive for %s", providerID)
	}
	if m.Image != "" && strings.ContainsAny(m.Image, " \t\r\n") {
		return fmt.Errorf("invalid image %q", m.Image)
	}
	if m.Volume != "" && strings.ContainsAny(m.Volume, " \t\r\n") {
		return fmt.Errorf("invalid volume %q", m.Volume)
	}
	if providerID == providerNebius {
		for _, gpu := range m.GPUs {
			if _, _, _, err := parseNebiusGPU(gpu); err != nil {
				return err
			}
		}
	}

	if runtime == runtimeSGLang {
		if len(m.GenerationConfig) > 0 {
			return fmt.Errorf("generation_config is only supported with runtime vllm (sglang has no server-wide sampling override)")
		}
		if len(m.SpeculativeConfig) > 0 {
			return fmt.Errorf("speculative_config is only supported with runtime vllm (for sglang pass speculative flags in extra_args)")
		}
	}
	return nil
}

// generationConfigKeys are the sampling keys vLLM reads from --override-generation-config; it
// silently drops any other key.
var generationConfigKeys = map[string]bool{
	"repetition_penalty": true, "presence_penalty": true, "frequency_penalty": true, "temperature": true,
	"top_k": true, "top_p": true, "min_p": true, "max_new_tokens": true,
}

func (m *Model) normalize() {
	m.Provider = strings.TrimSpace(m.Provider)
	if m.Provider == "" {
		m.Provider = providerDeepInfra
	}
	m.DisplayName = strings.TrimSpace(m.DisplayName)
	m.Runtime = strings.TrimSpace(m.Runtime)
	m.Image = strings.TrimSpace(m.Image)
	m.Volume = strings.TrimSpace(m.Volume)

	if m.Provider != providerDeepInfra && m.Runtime == "" {
		m.Runtime = runtimeVLLM
	}
	if len(m.GPUs) == 0 && m.GPU != "" {
		m.GPUs = []string{m.GPU} // state from before GPU lists
	}
	if m.MaxBatchSize <= 0 {
		m.MaxBatchSize = defaultMaxBatchSize
	}

	// Empty slices/maps mean "unset": the list view omits them, so keep them nil or an edit looks like a change.
	if len(m.ExtraArgs) == 0 {
		m.ExtraArgs = nil
	}
	if len(m.GenerationConfig) == 0 {
		m.GenerationConfig = nil
	}
	if len(m.SpeculativeConfig) == 0 {
		m.SpeculativeConfig = nil
	}
}

var gpuPattern = regexp.MustCompile(`^(\d+)x(.+)$`)

func (m *Model) needsRedeploy(old *Model) bool {
	if old.GPU != "" && !slices.Contains(m.GPUs, old.GPU) {
		return true
	}
	return m.settingsChanged(old)
}

func (m *Model) settingsChanged(old *Model) bool {
	return !reflect.DeepEqual(old.deploymentSettings(), m.deploymentSettings())
}

func (m Model) deploymentSettings() Model {
	m.DisplayName, m.LoopGuard, m.GPUs, m.MaxInputTokens = "", "", nil, 0
	m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = "", "", "", "", ""
	return m
}

func parseGPU(s string) (gpu string, num int, err error) {
	m := gpuPattern.FindStringSubmatch(strings.TrimSpace(s))
	if m == nil {
		return "", 0, fmt.Errorf("invalid gpu %q (expected like 2xH200-141GB)", s)
	}
	n, convErr := strconv.Atoi(m[1])
	if convErr != nil || n <= 0 {
		return "", 0, fmt.Errorf("invalid gpu count in %q", s)
	}
	return m[2], n, nil
}

func parseNebiusGPU(gpu string) (platform, preset string, count int, err error) {
	rest, count, err := parseGPU(gpu)
	if err != nil {
		return "", "", 0, err
	}
	platform, preset, ok := strings.Cut(rest, "/")
	if !ok || platform == "" || preset == "" {
		return "", "", 0, fmt.Errorf("invalid Nebius gpu %q (expected <count>x<platform>/<preset>)", gpu)
	}
	return platform, preset, count, nil
}

type store struct {
	mu              sync.RWMutex
	models          map[string]*Model
	lastUsed        map[string]int64
	runStart        map[string]int64
	lastRunning     map[string]int64
	createUncertain map[string]int64
	failedGPUs      map[string]map[string]int64
	provisionErr    map[string]string
	path            string
	dirty           bool

	idLocksMu sync.Mutex
	idLocks   map[string]*sync.Mutex
}

var modelStore = &store{
	models:          map[string]*Model{},
	lastUsed:        map[string]int64{},
	runStart:        map[string]int64{},
	lastRunning:     map[string]int64{},
	createUncertain: map[string]int64{},
	failedGPUs:      map[string]map[string]int64{},
	provisionErr:    map[string]string{},
	idLocks:         map[string]*sync.Mutex{},
}

// lock serializes lifecycle operations per model id so they cannot orphan a deployment.
func (s *store) lock(id string) func() {
	s.idLocksMu.Lock()
	l := s.idLocks[id]
	if l == nil {
		l = &sync.Mutex{}
		s.idLocks[id] = l
	}
	s.idLocksMu.Unlock()
	l.Lock()
	return l.Unlock
}

func (s *store) load(path string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.path = path
	s.dirty = false

	readPath := path
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			legacy := filepath.Join(filepath.Dir(path), "deepinfra-autoscale-state.json")
			if legacy != path {
				readPath = legacy
				data, err = os.ReadFile(legacy)
			}
		}
		if err != nil {
			return
		}
	}

	var persisted []*Model
	if err := json.Unmarshal(data, &persisted); err != nil {
		hostLog("warn", fmt.Sprintf("gpu-autoscale: state file %s is corrupt, ignoring: %v", readPath, err))
		return
	}

	s.models = make(map[string]*Model, len(persisted))
	for _, m := range persisted {
		m.normalize()
		s.models[m.ID] = m
	}
}

func (s *store) saveLocked() error {
	if s.path == "" {
		s.dirty = false
		return nil
	}
	list := make([]*Model, 0, len(s.models))
	for _, m := range s.models {
		list = append(list, m)
	}
	data, err := json.MarshalIndent(list, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal state: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return fmt.Errorf("mkdir state dir: %w", err)
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return fmt.Errorf("write state: %w", err)
	}
	if err := os.Rename(tmp, s.path); err != nil {
		return fmt.Errorf("rename state: %w", err)
	}
	s.dirty = false
	return nil
}

func cloneModel(m *Model) *Model {
	cp := *m
	cp.GPUs = slices.Clone(m.GPUs)
	cp.ExtraArgs = slices.Clone(m.ExtraArgs)
	cp.GenerationConfig = maps.Clone(m.GenerationConfig)
	cp.SpeculativeConfig = maps.Clone(m.SpeculativeConfig)
	return &cp
}

func (s *store) get(id string) (*Model, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	m, ok := s.models[id]
	if !ok {
		return nil, false
	}
	return cloneModel(m), true
}

func (s *store) has(id string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	_, ok := s.models[id]
	return ok
}

func (s *store) list() []*Model {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]*Model, 0, len(s.models))
	for _, m := range s.models {
		out = append(out, cloneModel(m))
	}
	return out
}

func (s *store) add(m *Model) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.models[m.ID]; exists {
		return fmt.Errorf("model %q already exists", m.ID)
	}
	s.models[m.ID] = cloneModel(m)
	if err := s.saveLocked(); err != nil {
		delete(s.models, m.ID)
		return err
	}
	return nil
}

func (s *store) update(m *Model) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	old, exists := s.models[m.ID]
	if !exists {
		return fmt.Errorf("model %q not found", m.ID)
	}
	s.models[m.ID] = cloneModel(m)
	if err := s.saveLocked(); err != nil {
		s.models[m.ID] = old
		return err
	}
	return nil
}

func (s *store) remove(id string) (*Model, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, ok := s.models[id]
	if !ok {
		return nil, false
	}
	delete(s.models, id)
	delete(s.lastUsed, id)
	delete(s.runStart, id)
	delete(s.lastRunning, id)
	delete(s.createUncertain, id)
	delete(s.failedGPUs, id)
	delete(s.provisionErr, id)
	if err := s.saveLocked(); err != nil {
		s.dirty = true
		hostLog("error", fmt.Sprintf("gpu-autoscale: persist after remove %s: %v", id, err))
	}
	return m, true
}

func (s *store) setDeployment(id, deployID, deployName, gpu, endpoint, endpointKey string) error {
	_, err := s.writeDeployment(id, false, "", "", deployID, deployName, gpu, endpoint, endpointKey)
	return err
}

func (s *store) setDeploymentIf(id, expectedDeployID, expectedDeployName, deployID, deployName, gpu, endpoint, endpointKey string) (bool, error) {
	return s.writeDeployment(id, true, expectedDeployID, expectedDeployName, deployID, deployName, gpu, endpoint, endpointKey)
}

func (s *store) writeDeployment(id string, checkExpected bool, expectedDeployID, expectedDeployName, deployID, deployName, gpu, endpoint, endpointKey string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, ok := s.models[id]
	if !ok {
		return false, nil
	}
	if checkExpected && (m.DeployID != expectedDeployID || m.DeployName != expectedDeployName) {
		return false, nil
	}

	unchanged := m.DeployID == deployID && m.DeployName == deployName && m.GPU == gpu && m.Endpoint == endpoint && m.EndpointKey == endpointKey
	if unchanged && !s.dirty {
		return true, nil
	}

	m.DeployID = deployID
	m.DeployName = deployName
	m.GPU = gpu
	m.Endpoint = endpoint
	m.EndpointKey = endpointKey
	if err := s.saveLocked(); err != nil {
		s.dirty = true
		hostLog("error", fmt.Sprintf("gpu-autoscale: persist deploy linkage %s: %v", id, err))
		return true, err
	}
	return true, nil
}

func (s *store) markUsed(id string, now int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.models[id]; ok {
		s.lastUsed[id] = now
	}
}

func (s *store) markRunning(id string, now int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.models[id]; ok {
		s.runStart[id] = now
	}
}

func (s *store) markLastRunning(id string, now int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.models[id]; ok {
		s.lastRunning[id] = now
	}
}

func (s *store) lastRunningAt(id string) int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lastRunning[id]
}

func (s *store) clearRunning(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.runStart, id)
	delete(s.lastRunning, id)
}

func (s *store) markCreateUncertain(id string, now int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.models[id]; ok {
		s.createUncertain[id] = now
	}
}

func (s *store) createUncertainAt(id string) int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.createUncertain[id]
}

func (s *store) clearCreateUncertain(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.createUncertain, id)
}

func (s *store) markGPUFailed(id, gpu string, now int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.models[id]; !ok || gpu == "" {
		return
	}
	if s.failedGPUs[id] == nil {
		s.failedGPUs[id] = map[string]int64{}
	}
	s.failedGPUs[id][gpu] = now
}

func (s *store) gpuFailedAt(id, gpu string) int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.failedGPUs[id][gpu]
}

func (s *store) recentlyFailed(id string, now int64) map[string]bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := map[string]bool{}
	for gpu, at := range s.failedGPUs[id] {
		if now-at < gpuRetryAfter {
			out[gpu] = true
		}
	}
	return out
}

func (s *store) clearFailedGPUs(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.failedGPUs, id)
}

func (s *store) setProvisionError(id, msg string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if msg == "" {
		delete(s.provisionErr, id)
	} else if _, ok := s.models[id]; ok {
		s.provisionErr[id] = msg
	}
}

func (s *store) provisionError(id string) string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.provisionErr[id]
}

func (s *store) activity(id string) (lastUsed, runStart int64) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lastUsed[id], s.runStart[id]
}

func (m *Model) toModelInfo() pluginapi.ModelInfo {
	name := m.DeployName
	if name == "" {
		name = m.ID
	}

	displayName := m.DisplayName
	if displayName == "" {
		displayName = m.ID
	}

	providerLabel := m.Provider
	if p, err := lookupProvider(m.Provider); err == nil {
		providerLabel = p.label()
	}

	return pluginapi.ModelInfo{
		ID:                         m.ID,
		Object:                     "model",
		Created:                    time.Now().Unix(),
		OwnedBy:                    m.Provider,
		Type:                       "chat",
		DisplayName:                displayName,
		Name:                       name,
		Description:                fmt.Sprintf("%s %s on %s", providerLabel, m.HFRepo, strings.Join(m.GPUs, " or ")),
		ContextLength:              m.Context,
		InputTokenLimit:            m.Context,
		OutputTokenLimit:           m.Context,
		SupportedGenerationMethods: []string{"generateContent"},
		SupportedInputModalities:   []string{"text"},
		SupportedOutputModalities:  []string{"text"},
		UserDefined:                true,
	}
}
