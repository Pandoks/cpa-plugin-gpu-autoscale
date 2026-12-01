package main

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

//go:embed dashboard.html
var dashboardHTML []byte

const pluginID = "gpu-autoscale"

func handleManagementRegister() []byte {
	resp := rpcManagementRegistration{
		Routes: []pluginapi.ManagementRoute{
			{Method: "GET", Path: "/" + pluginID + "/models", Description: "List managed models"},
			{Method: "POST", Path: "/" + pluginID + "/models", Description: "Add a managed model"},
			{Method: "PUT", Path: "/" + pluginID + "/models", Description: "Edit a managed model"},
			{Method: "DELETE", Path: "/" + pluginID + "/models", Description: "Remove a managed model"},
			{Method: "POST", Path: "/" + pluginID + "/models/wake", Description: "Start a model's GPUs"},
			{Method: "POST", Path: "/" + pluginID + "/models/sleep", Description: "Scale a model to zero"},
			{Method: "PUT", Path: "/" + pluginID + "/api-key", Description: "Set a provider API key"},
		},
		Resources: []pluginapi.ResourceRoute{
			{Path: "/dashboard", Menu: "GPU Autoscale", Description: "Model dashboard"},
		},
	}
	return envelope(resp, nil)
}

type rpcManagementRegistration struct {
	Routes    []pluginapi.ManagementRoute `json:"routes,omitempty"`
	Resources []pluginapi.ResourceRoute   `json:"resources,omitempty"`
}

type managementRequest struct {
	Method         string              `json:"Method"`
	Path           string              `json:"Path"`
	Headers        map[string][]string `json:"Headers"`
	Query          url.Values          `json:"Query"`
	Body           []byte              `json:"Body"`
	HostCallbackID string              `json:"host_callback_id,omitempty"`
}

func handleManagementHandle(req []byte) []byte {
	var r managementRequest
	if err := json.Unmarshal(req, &r); err != nil {
		return envelope(jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode request: " + err.Error()}), nil)
	}
	cb := r.HostCallbackID
	path := r.Path

	switch {
	case strings.HasSuffix(path, "/dashboard"):
		return envelope(htmlResponse(http.StatusOK, dashboardHTML), nil)

	case strings.HasSuffix(path, "/models/wake") && r.Method == "POST":
		return envelope(actionResponse(cb, r.Query.Get("id"), wakeModel), nil)

	case strings.HasSuffix(path, "/models/sleep") && r.Method == "POST":
		return envelope(actionResponse(cb, r.Query.Get("id"), sleepModel), nil)

	case strings.HasSuffix(path, "/api-key") && r.Method == "PUT":
		return envelope(setAPIKeyResponse(r.Body), nil)

	case strings.HasSuffix(path, "/models") && r.Method == "GET":
		return envelope(listModelsResponse(cb), nil)

	case strings.HasSuffix(path, "/models") && r.Method == "POST":
		return envelope(addModelResponse(r.Body), nil)

	case strings.HasSuffix(path, "/models") && r.Method == "PUT":
		return envelope(updateModelResponse(cb, r.Body), nil)

	case strings.HasSuffix(path, "/models") && r.Method == "DELETE":
		return envelope(removeModelResponse(cb, r.Query.Get("id")), nil)
	}
	return envelope(jsonResponse(http.StatusNotFound, map[string]string{"error": "not found"}), nil)
}

type providerView struct {
	ID         string      `json:"id"`
	Label      string      `json:"label"`
	Configured bool        `json:"configured"`
	Error      string      `json:"error,omitempty"`
	GPUs       []gpuOption `json:"gpus"`
	ColdStart  string      `json:"cold_start"`
}

type modelView struct {
	ID                string         `json:"id"`
	Provider          string         `json:"provider"`
	DisplayName       string         `json:"display_name,omitempty"`
	HFRepo            string         `json:"hf_repo"`
	Revision          string         `json:"revision,omitempty"`
	GPUs              []string       `json:"gpus"`
	GPU               string         `json:"gpu,omitempty"`
	Context           int64          `json:"context"`
	Runtime           string         `json:"runtime,omitempty"`
	Image             string         `json:"image,omitempty"`
	ExtraArgs         []string       `json:"extra_args,omitempty"`
	DiskGB            int            `json:"disk_gb,omitempty"`
	Volume            string         `json:"volume,omitempty"`
	Quantization      string         `json:"quantization,omitempty"`
	ToolParser        string         `json:"tool_parser,omitempty"`
	ReasoningParser   string         `json:"reasoning_parser,omitempty"`
	EnableThinking    bool           `json:"enable_thinking"`
	MaxBatchSize      int            `json:"max_batch_size,omitempty"`
	GenerationConfig  map[string]any `json:"generation_config,omitempty"`
	SpeculativeConfig map[string]any `json:"speculative_config,omitempty"`
	LoopGuard         string         `json:"loop_guard,omitempty"`
	MaxInputTokens    int64          `json:"max_input_tokens,omitempty"`
	Status            string         `json:"status"`
	DeployID          string         `json:"deploy_id,omitempty"`
	Endpoint          string         `json:"endpoint,omitempty"`
	LastUsedUnix      int64          `json:"last_used_unix"`
	USDPerHour        float64        `json:"usd_per_hour"`
	Error             string         `json:"error,omitempty"`
}

func listModelsResponse(cb string) pluginapi.ManagementResponse {
	models := modelStore.list()
	byProvider := map[string][]*Model{}
	for _, m := range models {
		byProvider[m.Provider] = append(byProvider[m.Provider], m)
	}

	providers := allProviders()
	providerViews := make([]providerView, 0, len(providers))
	depByModelID := map[string]*deployment{}
	pricesByProvider := map[string]map[string]float64{}
	statusFailed := map[string]bool{}

	for _, p := range providers {
		providerID := p.id()
		configured := providerCredential(providerID) != ""
		view := providerView{
			ID:         providerID,
			Label:      p.label(),
			Configured: configured,
			GPUs:       []gpuOption{},
			ColdStart:  p.coldStart(),
		}
		if !configured {
			statusFailed[providerID] = true
			providerViews = append(providerViews, view)
			continue
		}

		gpus, gpuErr := p.gpus(cb, nil, false)
		if gpuErr != nil {
			view.Error = gpuErr.Error()
		} else if gpus != nil {
			view.GPUs = gpus
			prices := make(map[string]float64, len(gpus))
			for _, g := range gpus {
				prices[g.Name] = g.USDPerHour
			}
			pricesByProvider[providerID] = prices
		}

		if group := byProvider[providerID]; len(group) > 0 {
			deps, statusErr := p.status(cb, group)
			if statusErr != nil {
				statusFailed[providerID] = true
				view.Error = statusErr.Error()
			} else {
				for id, dep := range deps {
					depByModelID[id] = dep
				}
			}
		}
		providerViews = append(providerViews, view)
	}

	views := make([]modelView, 0, len(models))
	for _, m := range models {
		lastUsed, _ := modelStore.activity(m.ID)
		dep := depByModelID[m.ID]
		activeGPU := m.GPU
		if dep != nil && dep.GPU != "" {
			activeGPU = dep.GPU
		}
		usd := pricesByProvider[m.Provider][activeGPU]
		v := modelView{
			ID:                m.ID,
			Provider:          m.Provider,
			DisplayName:       m.DisplayName,
			HFRepo:            m.HFRepo,
			Revision:          m.Revision,
			GPUs:              m.GPUs,
			GPU:               activeGPU,
			Context:           m.Context,
			Runtime:           m.Runtime,
			Image:             m.Image,
			ExtraArgs:         m.ExtraArgs,
			DiskGB:            m.DiskGB,
			Volume:            m.Volume,
			Quantization:      m.Quantization,
			ToolParser:        m.ToolParser,
			ReasoningParser:   m.ReasoningParser,
			EnableThinking:    m.EnableThinking,
			MaxBatchSize:      m.MaxBatchSize,
			GenerationConfig:  m.GenerationConfig,
			SpeculativeConfig: m.SpeculativeConfig,
			LoopGuard:         m.LoopGuard,
			MaxInputTokens:    m.MaxInputTokens,
			Status:            "scaled-to-zero",
			DeployID:          m.DeployID,
			Endpoint:          m.Endpoint,
			LastUsedUnix:      lastUsed,
			USDPerHour:        usd,
			Error:             modelStore.provisionError(m.ID),
		}
		if _, err := lookupProvider(m.Provider); err != nil {
			v.Status = "unknown"
			if v.Error == "" {
				v.Error = err.Error()
			}
		} else if statusFailed[m.Provider] {
			v.Status = "unknown"
		} else if dep != nil {
			if dep.Status == "running" {
				modelStore.markLastRunning(m.ID, time.Now().Unix())
			}
			v.Status = dashboardStatus(dep)
			v.DeployID = dep.ID
			if dep.Endpoint != "" {
				v.Endpoint = dep.Endpoint
			}
		} else if m.DeployID == "" && m.DeployName != "" {
			since := modelStore.createUncertainAt(m.ID)
			if since == 0 || time.Now().Unix()-since < createGracePeriod {
				v.Status = "deploying"
			}
		}
		views = append(views, v)
	}

	cfg := getConfig()
	resp := map[string]any{
		"models":            views,
		"providers":         providerViews,
		"idle_minutes":      cfg.IdleMinutes,
		"nebius_project_id": cfg.NebiusProjectID,
	}
	return jsonResponse(http.StatusOK, resp)
}

func setAPIKeyResponse(body []byte) pluginapi.ManagementResponse {
	var req struct {
		Provider string `json:"provider"`
		APIKey   string `json:"api_key"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode request: " + err.Error()})
	}

	providerID := strings.TrimSpace(req.Provider)
	if providerID == "" {
		providerID = providerDeepInfra
	}
	p, err := lookupProvider(providerID)
	if err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": err.Error()})
	}

	key := strings.TrimSpace(req.APIKey)
	if err := p.validateCredential(key); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": err.Error()})
	}

	if err := saveProviderCredential(providerID, key); err != nil {
		return jsonResponse(http.StatusInternalServerError, map[string]string{"error": "could not save API key: " + err.Error()})
	}
	return jsonResponse(http.StatusOK, map[string]any{"ok": true, "provider": providerID, "configured": true})
}

func addModelResponse(body []byte) pluginapi.ManagementResponse {
	var m Model
	if err := json.Unmarshal(body, &m); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode model: " + err.Error()})
	}
	// Linkage fields are owned by the plugin, never accepted from the dashboard.
	m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = "", "", "", "", ""
	m.normalize()
	if err := m.validate(); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": err.Error()})
	}
	if modelStore.has(m.ID) {
		return jsonResponse(http.StatusConflict, map[string]string{"error": "model " + m.ID + " already exists"})
	}
	public := m.public()
	if err := modelStore.add(&m); err != nil {
		return jsonResponse(http.StatusInternalServerError, map[string]string{"error": "could not persist model: " + err.Error()})
	}
	return jsonResponse(http.StatusOK, map[string]any{"ok": true, "model": public})
}

func updateModelResponse(cb string, body []byte) pluginapi.ManagementResponse {
	var m Model
	if err := json.Unmarshal(body, &m); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode model: " + err.Error()})
	}
	m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = "", "", "", "", ""
	m.normalize()
	if err := m.validate(); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": err.Error()})
	}

	unlock := modelStore.lock(m.ID)
	defer unlock()
	old, ok := modelStore.get(m.ID)
	if !ok {
		return jsonResponse(http.StatusNotFound, map[string]string{"error": "model " + m.ID + " not found"})
	}

	m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = old.DeployID, old.DeployName, old.GPU, old.Endpoint, old.EndpointKey
	redeploy := m.needsRedeploy(old) && (old.DeployID != "" || old.DeployName != "")
	if redeploy {
		if err := deleteDeployment(cb, old); err != nil {
			return jsonResponse(http.StatusBadGateway, map[string]string{"error": "delete deployment: " + err.Error()})
		}
		m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = "", "", "", "", ""
		modelStore.clearRunning(m.ID)
		modelStore.clearCreateUncertain(m.ID)
	}

	id := m.ID
	changed := m.settingsChanged(old)
	public := m.public()
	if err := modelStore.update(&m); err != nil {
		return jsonResponse(http.StatusInternalServerError, map[string]string{"error": "could not persist model: " + err.Error()})
	}

	if changed {
		modelStore.clearFailedGPUs(id)
	}
	modelStore.setProvisionError(id, "")
	return jsonResponse(http.StatusOK, map[string]any{"ok": true, "model": public, "redeployed": redeploy})
}

func removeModelResponse(cb, id string) pluginapi.ManagementResponse {
	if id == "" {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "missing id"})
	}
	unlock := modelStore.lock(id)
	defer unlock()
	m, ok := modelStore.get(id)
	if !ok {
		return jsonResponse(http.StatusNotFound, map[string]string{"error": "model " + id + " not found"})
	}
	if err := deleteDeployment(cb, m); err != nil {
		return jsonResponse(http.StatusBadGateway, map[string]string{"error": "delete deployment: " + err.Error()})
	}
	modelStore.remove(id)
	return jsonResponse(http.StatusOK, map[string]any{"ok": true})
}

func actionResponse(cb, id string, fn func(string, string) error) pluginapi.ManagementResponse {
	if id == "" {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "missing id"})
	}
	if !modelStore.has(id) {
		return jsonResponse(http.StatusNotFound, map[string]string{"error": "model " + id + " not found"})
	}
	if err := fn(cb, id); err != nil {
		return jsonResponse(http.StatusBadGateway, map[string]string{"error": err.Error()})
	}
	return jsonResponse(http.StatusOK, map[string]any{"ok": true})
}

func jsonResponse(status int, payload any) pluginapi.ManagementResponse {
	body, _ := json.Marshal(payload)
	return pluginapi.ManagementResponse{
		StatusCode: status,
		Headers:    http.Header{"Content-Type": {"application/json"}},
		Body:       body,
	}
}

func htmlResponse(status int, body []byte) pluginapi.ManagementResponse {
	return pluginapi.ManagementResponse{
		StatusCode: status,
		Headers:    http.Header{"Content-Type": {"text/html; charset=utf-8"}},
		Body:       body,
	}
}
