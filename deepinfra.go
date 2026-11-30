package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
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

func (p *deepInfraProvider) resetCache() {
	p.gpuMu.Lock()
	p.gpuCache, p.gpuCacheTime = nil, time.Time{}
	p.gpuMu.Unlock()
}

type diDeployment struct {
	DeployID   string `json:"deploy_id"`
	ModelName  string `json:"model_name"`
	Status     string `json:"status"`
	FailReason string `json:"fail_reason"`
	CreatedAt  string `json:"created_at"`
	UpdatedAt  string `json:"updated_at"`
	Settings   *struct {
		MinInstances int `json:"min_instances"`
		MaxInstances int `json:"max_instances"`
	} `json:"settings"`
}

var diGone = map[string]bool{"deleted": true, "deleting": true}

func (d *diDeployment) toDeployment() *deployment {
	var updatedAt int64
	if t, err := time.Parse(time.RFC3339, d.UpdatedAt); err == nil {
		updatedAt = t.Unix()
	}
	return &deployment{
		ID:         d.DeployID,
		Name:       d.ModelName,
		Status:     d.Status,
		FailReason: d.FailReason,
		UpdatedAt:  updatedAt,
	}
}

func (d *diDeployment) matchesModel(m *Model) bool {
	if diGone[d.Status] {
		return false
	}
	if m.DeployID != "" && d.DeployID == m.DeployID {
		return true
	}
	return m.DeployName != "" && d.ModelName == m.DeployName
}

func (p *deepInfraProvider) authHeaders() (map[string][]string, error) {
	key := providerCredential(providerDeepInfra)
	if key == "" {
		return nil, missingCredentialError(p)
	}
	return map[string][]string{
		"Authorization": {"Bearer " + key},
		"Content-Type":  {"application/json"},
	}, nil
}

func (p *deepInfraProvider) list(callbackID string) ([]diDeployment, error) {
	headers, err := p.authHeaders()
	if err != nil {
		return nil, err
	}
	resp, err := p.do(context.Background(), callbackID, "GET", p.baseURL+"/deploy/list", headers, nil)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, providerError(providerDeepInfra, resp.StatusCode, resp.Body)
	}
	var all []diDeployment
	if err := json.Unmarshal(resp.Body, &all); err != nil {
		return nil, fmt.Errorf("decode deploy list: %w", err)
	}
	return all, nil
}

func matchDIDeployment(all []diDeployment, m *Model) *deployment {
	if m.DeployID != "" {
		for i := range all {
			if all[i].DeployID == m.DeployID && !diGone[all[i].Status] {
				return all[i].toDeployment()
			}
		}
	}
	if m.DeployName != "" {
		for i := range all {
			if all[i].ModelName == m.DeployName && !diGone[all[i].Status] {
				return all[i].toDeployment()
			}
		}
	}
	return nil
}

func (p *deepInfraProvider) status(callbackID string, models []*Model) (map[string]*deployment, error) {
	if providerCredential(providerDeepInfra) == "" {
		return nil, missingCredentialError(p)
	}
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
	all, err := p.list(callbackID)
	if err != nil {
		return nil, err
	}
	for _, m := range models {
		if dep := matchDIDeployment(all, m); dep != nil {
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
	headers, err := p.authHeaders()
	if err != nil {
		return nil, err
	}
	name := m.DeployName
	if name == "" {
		name = deploymentName(m.ID, time.Now())
	}
	body, _ := json.Marshal(diCreateBody(m, gpu, name))
	resp, err := p.do(context.Background(), callbackID, "POST", p.baseURL+"/deploy/llm", headers, body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		// A concurrent create may have won; adopt a live existing one.
		if deps, findErr := p.status(callbackID, []*Model{m}); findErr == nil {
			if existing := deps[m.ID]; existing != nil {
				return existing, nil
			}
		}
		return nil, providerError(providerDeepInfra, resp.StatusCode, resp.Body)
	}
	var dep diDeployment
	if err := json.Unmarshal(resp.Body, &dep); err != nil {
		return nil, fmt.Errorf("decode create response: %w", err)
	}
	return dep.toDeployment(), nil
}

func (p *deepInfraProvider) start(callbackID string, _ *Model, dep *deployment) error {
	return p.lifecycle(callbackID, dep.ID, "start")
}

// DeepInfra rejects min_instances:0, so POST /deploy/{id}/stop is its scale-to-zero mechanism.
func (p *deepInfraProvider) stop(callbackID string, _ *Model, dep *deployment) error {
	return p.lifecycle(callbackID, dep.ID, "stop")
}

func (p *deepInfraProvider) lifecycle(callbackID, deployID, action string) error {
	headers, err := p.authHeaders()
	if err != nil {
		return err
	}
	resp, err := p.do(context.Background(), callbackID, "POST", p.baseURL+"/deploy/"+deployID+"/"+action, headers, nil)
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return providerError(providerDeepInfra, resp.StatusCode, resp.Body)
	}
	return nil
}

func (p *deepInfraProvider) remove(callbackID string, _ *Model, deployID string) error {
	headers, err := p.authHeaders()
	if err != nil {
		return err
	}
	resp, err := p.do(context.Background(), callbackID, "DELETE", p.baseURL+"/deploy/"+deployID, headers, nil)
	if err != nil {
		return err
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return providerError(providerDeepInfra, resp.StatusCode, resp.Body)
	}
	return nil
}

func (p *deepInfraProvider) gpus(callbackID string, _ *Model, fresh bool) ([]gpuOption, error) {
	headers, err := p.authHeaders()
	if err != nil {
		return nil, err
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

	resp, err := p.do(context.Background(), callbackID, "GET", p.baseURL+"/deploy/llm/gpu_availability", headers, nil)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, providerError(providerDeepInfra, resp.StatusCode, resp.Body)
	}
	var parsed struct {
		GPUs []struct {
			GPUConfig  string  `json:"gpu_config"`
			USDPerHour float64 `json:"usd_per_hour"`
			Available  bool    `json:"available"`
		} `json:"gpus"`
	}
	if err := json.Unmarshal(resp.Body, &parsed); err != nil {
		return nil, fmt.Errorf("decode gpu availability: %w", err)
	}
	out := make([]gpuOption, 0, len(parsed.GPUs))
	for _, g := range parsed.GPUs {
		out = append(out, gpuOption{Name: g.GPUConfig, USDPerHour: g.USDPerHour, Available: g.Available})
	}

	p.gpuMu.Lock()
	p.gpuCache = out
	p.gpuCacheTime = time.Now()
	p.gpuMu.Unlock()
	return out, nil
}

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
