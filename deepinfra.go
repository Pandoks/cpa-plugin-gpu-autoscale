package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"time"
)

const deepInfraAPI = "https://api.deepinfra.com"

type deepInfraProvider struct {
	baseURL string
	do      httpDoFunc

	gpuMu        sync.Mutex
	gpuCache     []gpuOption
	gpuCacheTime time.Time
}

func init() {
	registerProvider(&deepInfraProvider{baseURL: deepInfraAPI, do: httpDo})
}

func (p *deepInfraProvider) id() string                          { return providerDeepInfra }
func (p *deepInfraProvider) label() string                       { return "DeepInfra" }
func (p *deepInfraProvider) coldStart() string                   { return "~12 min" }
func (p *deepInfraProvider) validateCredential(raw string) error { return validateBearerKey(raw) }

func (p *deepInfraProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	headers := map[string][]string{
		"Authorization": {"Bearer " + providerCredential(providerDeepInfra)},
		"Content-Type":  {"application/json"},
	}
	model := m.DeployName
	if model == "" {
		model = m.ID
	}
	if anthropic {
		headers["anthropic-version"] = []string{"2023-06-01"}
		return p.baseURL + "/anthropic/v1/messages", headers, model
	}
	return p.baseURL + "/v1/openai/chat/completions", headers, model
}

func (p *deepInfraProvider) resetCache() {
	p.gpuMu.Lock()
	p.gpuCache, p.gpuCacheTime = nil, time.Time{}
	p.gpuMu.Unlock()
}

func (p *deepInfraProvider) doJSON(callbackID, method, endpointPath string, body, out any) error {
	headers, err := bearerAuthHeader(p)
	if err != nil {
		return err
	}
	headers["Content-Type"] = []string{"application/json"}
	return doJSON(p.do, providerDeepInfra, callbackID, method, p.baseURL+endpointPath, headers, body, out)
}

type diDeployment struct {
	DeployID   string `json:"deploy_id"`
	ModelName  string `json:"model_name"`
	Status     string `json:"status"`
	FailReason string `json:"fail_reason"`
	CreatedAt  string `json:"created_at"`
	UpdatedAt  string `json:"updated_at"`
}

var diGone = map[string]bool{"deleted": true, "deleting": true}

func (d *diDeployment) toDeployment() *deployment {
	var updatedAt int64
	if parsed, err := time.Parse(time.RFC3339, d.UpdatedAt); err == nil {
		updatedAt = parsed.Unix()
	}
	return &deployment{
		ID:         d.DeployID,
		Name:       d.ModelName,
		Status:     d.Status,
		FailReason: d.FailReason,
		UpdatedAt:  updatedAt,
	}
}

func matchesDeepInfraName(listed, saved string) bool {
	if listed == saved {
		return true
	}
	// Pre-create names have no owner prefix; DeepInfra lists them as owner/name.
	if strings.Contains(saved, "/") {
		return false
	}
	_, suffix, ok := strings.Cut(listed, "/")
	return ok && suffix == saved
}

func matchDeepInfraDeployment(all []diDeployment, m *Model) *deployment {
	if m.DeployID != "" {
		for i := range all {
			if all[i].DeployID == m.DeployID && !diGone[all[i].Status] {
				return all[i].toDeployment()
			}
		}
	}
	if m.DeployName != "" {
		for i := range all {
			if !diGone[all[i].Status] && matchesDeepInfraName(all[i].ModelName, m.DeployName) {
				return all[i].toDeployment()
			}
		}
	}
	return nil
}

func (p *deepInfraProvider) status(callbackID string, models []*Model) (map[string]*deployment, error) {
	needList := false
	for _, m := range models {
		if m.DeployID != "" || m.DeployName != "" {
			needList = true
			break
		}
	}

	out := make(map[string]*deployment, len(models))
	if !needList {
		return out, nil
	}

	var all []diDeployment
	if err := p.doJSON(callbackID, "GET", "/deploy/list", nil, &all); err != nil {
		return nil, err
	}

	for _, m := range models {
		if dep := matchDeepInfraDeployment(all, m); dep != nil {
			out[m.ID] = dep
		}
	}
	return out, nil
}

func diCreateBody(m *Model, gpuConfig, name string) map[string]any {
	gpu, num, _ := parseGPU(gpuConfig)
	hf := map[string]any{"repo": m.HFRepo}
	if m.Revision != "" {
		hf["revision"] = m.Revision
	}

	standardArgs := map[string]any{
		"max_context_size": m.Context,
		"kv_cache_dtype":   "fp8",
	}
	if m.Quantization != "" {
		standardArgs["quantization"] = m.Quantization
	}

	extraArgs := []string{}
	if m.ToolParser != "" {
		extraArgs = append(extraArgs, "--enable-auto-tool-choice", "--tool-call-parser", m.ToolParser)
	}
	if m.ReasoningParser != "" {
		extraArgs = append(extraArgs, "--reasoning-parser", m.ReasoningParser)
	}
	if m.EnableThinking {
		extraArgs = append(extraArgs, "--default-chat-template-kwargs", `{"enable_thinking":true}`)
	}
	if len(m.GenerationConfig) > 0 {
		generationConfig, _ := json.Marshal(m.GenerationConfig)
		extraArgs = append(extraArgs, "--override-generation-config", string(generationConfig))
	}
	if len(m.SpeculativeConfig) > 0 {
		speculativeConfig, _ := json.Marshal(m.SpeculativeConfig)
		extraArgs = append(extraArgs, "--speculative-config", string(speculativeConfig))
	}
	if len(m.ExtraArgs) > 0 {
		extraArgs = append(extraArgs, m.ExtraArgs...)
	}

	body := map[string]any{
		"model_name":     name,
		"gpu":            gpu,
		"num_gpus":       num,
		"max_batch_size": m.MaxBatchSize,
		"hf":             hf,
		"standard_args":  standardArgs,
		"settings":       map[string]any{"min_instances": 1, "max_instances": 1},
	}
	if len(extraArgs) > 0 {
		body["extra_args"] = extraArgs
	}
	return body
}

func (p *deepInfraProvider) create(callbackID string, m *Model, gpu string) (*deployment, error) {
	var dep diDeployment
	if err := p.doJSON(callbackID, "POST", "/deploy/llm", diCreateBody(m, gpu, m.DeployName), &dep); err != nil {
		return nil, err
	}
	return dep.toDeployment(), nil
}

func (p *deepInfraProvider) start(callbackID string, _ *Model, dep *deployment) error {
	return p.doJSON(callbackID, "POST", "/deploy/"+dep.ID+"/start", nil, nil)
}

// DeepInfra rejects min_instances:0, so POST /deploy/{id}/stop is its scale-to-zero mechanism.
func (p *deepInfraProvider) stop(callbackID string, _ *Model, dep *deployment) error {
	return p.doJSON(callbackID, "POST", "/deploy/"+dep.ID+"/stop", nil, nil)
}

func (p *deepInfraProvider) remove(callbackID string, _ *Model, deployID string) error {
	err := p.doJSON(callbackID, "DELETE", "/deploy/"+deployID, nil, nil)
	if isHTTPStatus(err, http.StatusNotFound) {
		return nil
	}
	return err
}

func (p *deepInfraProvider) gpus(callbackID string, _ *Model, fresh bool) ([]gpuOption, error) {
	if providerCredential(providerDeepInfra) == "" {
		return nil, missingCredentialError(p)
	}
	if !fresh {
		p.gpuMu.Lock()
		if time.Since(p.gpuCacheTime) < gpuCacheTTL && p.gpuCache != nil {
			cached := p.gpuCache
			p.gpuMu.Unlock()
			return cached, nil
		}
		p.gpuMu.Unlock()
	}

	var parsed struct {
		GPUs []struct {
			GPUConfig  string  `json:"gpu_config"`
			USDPerHour float64 `json:"usd_per_hour"`
			Available  bool    `json:"available"`
		} `json:"gpus"`
	}
	if err := p.doJSON(callbackID, "GET", "/deploy/llm/gpu_availability", nil, &parsed); err != nil {
		return nil, err
	}

	out := make([]gpuOption, 0, len(parsed.GPUs))
	for _, option := range parsed.GPUs {
		out = append(out, gpuOption{Name: option.GPUConfig, USDPerHour: option.USDPerHour, Available: option.Available})
	}

	p.gpuMu.Lock()
	p.gpuCache = out
	p.gpuCacheTime = time.Now()
	p.gpuMu.Unlock()
	return out, nil
}
