package main

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"net/url"
	"strings"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

//go:embed dashboard.html
var dashboardHTML []byte

const pluginID = "gpu-autoscale"

// handleManagementRegister declares the JSON API routes (authenticated, under /v0/management/)
// and the HTML dashboard resource (unauthenticated GET, under /v0/resource/plugins/<id>/).
func handleManagementRegister() []byte {
	resp := rpcManagementRegistration{
		Routes: []pluginapi.ManagementRoute{
			{Method: "GET", Path: "/" + pluginID + "/models", Description: "List managed models"},
			{Method: "POST", Path: "/" + pluginID + "/models", Description: "Add a managed model"},
			{Method: "PUT", Path: "/" + pluginID + "/models", Description: "Edit a managed model"},
			{Method: "DELETE", Path: "/" + pluginID + "/models", Description: "Remove a managed model"},
			{Method: "POST", Path: "/" + pluginID + "/models/wake", Description: "Start a model's GPUs"},
			{Method: "POST", Path: "/" + pluginID + "/models/sleep", Description: "Scale a model to zero"},
			{Method: "PUT", Path: "/" + pluginID + "/api-key", Description: "Set the DeepInfra API key"},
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

// managementRequest mirrors pluginapi.ManagementRequest plus the host callback id.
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

// --- handlers ---

type modelView struct {
	ID                string         `json:"id"`
	DisplayName       string         `json:"display_name,omitempty"`
	HFRepo            string         `json:"hf_repo"`
	Revision          string         `json:"revision,omitempty"`
	GPUs              []string       `json:"gpus"`
	GPU               string         `json:"gpu,omitempty"`
	Context           int64          `json:"context"`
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
	MinInstances      int            `json:"min_instances"`
	DeployID          string         `json:"deploy_id,omitempty"`
	LastUsedUnix      int64          `json:"last_used_unix"`
	USDPerHour        float64        `json:"usd_per_hour"`
	Error             string         `json:"error,omitempty"`
}

func listModelsResponse(cb string) pluginapi.ManagementResponse {
	models := modelStore.list()
	gpus, _ := diGPUs(cb) // best-effort; prices/catalog

	// Index live deployments. On a list failure every status is unknown, not scaled-to-zero, so a
	// dead key or a DeepInfra outage can't make a billing deployment look stopped.
	depByID := map[string]*diDeployment{}
	all, listErr := diList(cb)
	if listErr == nil {
		for i := range all {
			dep := &all[i]
			for _, m := range models {
				if dep.matchesModel(m) {
					depByID[m.ID] = dep
				}
			}
		}
	}

	prices := make(map[string]float64, len(gpus))
	for _, g := range gpus {
		prices[g.Name] = g.USDPerHour
	}

	views := make([]modelView, 0, len(models))
	for _, m := range models {
		lastUsed, _ := modelStore.activity(m.ID)
		dep := depByID[m.ID]
		usd, ok := prices[m.GPU]
		if !ok {
			usd = gpuPrice(m.GPU) // not in this catalog fetch
		}
		v := modelView{
			ID: m.ID, DisplayName: m.DisplayName, HFRepo: m.HFRepo, Revision: m.Revision, GPUs: m.GPUs, GPU: m.GPU,
			Context: m.Context, Quantization: m.Quantization, ToolParser: m.ToolParser,
			ReasoningParser: m.ReasoningParser, EnableThinking: m.EnableThinking, MaxBatchSize: m.MaxBatchSize, GenerationConfig: m.GenerationConfig,
			SpeculativeConfig: m.SpeculativeConfig, LoopGuard: m.LoopGuard, MaxInputTokens: m.MaxInputTokens, DeployID: m.DeployID, LastUsedUnix: lastUsed, USDPerHour: usd,
			Status: "scaled-to-zero", MinInstances: 0, Error: modelStore.provisionError(m.ID),
		}
		if listErr != nil {
			v.Status = "unknown"
		}
		if dep != nil {
			v.Status = dashboardStatus(dep)
			v.DeployID = dep.DeployID
			if dep.Settings != nil {
				v.MinInstances = dep.Settings.MinInstances
			}
		}
		views = append(views, v)
	}

	cfg := getConfig()
	resp := map[string]any{
		"models":       views,
		"gpus":         gpus,
		"idle_minutes": cfg.IdleMinutes,
		"api_key_set":  apiKey() != "",
	}
	if listErr != nil {
		resp["deepinfra_error"] = listErr.Error()
	}
	return jsonResponse(http.StatusOK, resp)
}

func setAPIKeyResponse(body []byte) pluginapi.ManagementResponse {
	var req struct {
		APIKey string `json:"api_key"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode request: " + err.Error()})
	}
	key := strings.TrimSpace(req.APIKey)
	if key == "" || strings.ContainsAny(key, " \t\r\n") {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "invalid API key"})
	}
	if err := saveAPIKey(key); err != nil {
		return jsonResponse(http.StatusInternalServerError, map[string]string{"error": "could not save API key: " + err.Error()})
	}
	return jsonResponse(http.StatusOK, map[string]bool{"api_key_set": true})
}

func addModelResponse(body []byte) pluginapi.ManagementResponse {
	var m Model
	if err := json.Unmarshal(body, &m); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode model: " + err.Error()})
	}
	m.normalize()
	m.GPU = "" // set when a deployment is created
	if err := m.validate(); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": err.Error()})
	}
	if modelStore.has(m.ID) {
		return jsonResponse(http.StatusConflict, map[string]string{"error": "model " + m.ID + " already exists"})
	}
	// Lazy provisioning: registering a model does not create GPUs. It becomes routable immediately
	// and provisions on first request (or an explicit Wake), so adding costs nothing.
	if err := modelStore.add(&m); err != nil {
		// add() rolls back on a persistence failure, so this is not a durable add.
		return jsonResponse(http.StatusInternalServerError, map[string]string{"error": "could not persist model: " + err.Error()})
	}
	return jsonResponse(http.StatusOK, map[string]any{"ok": true, "model": m})
}

// updateModelResponse replaces a model's settings (its id is fixed). A change the running deployment
// can't pick up deletes the deployment, so the next request provisions one with the new settings.
func updateModelResponse(cb string, body []byte) pluginapi.ManagementResponse {
	var m Model
	if err := json.Unmarshal(body, &m); err != nil {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "decode model: " + err.Error()})
	}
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
	m.DeployID, m.DeepInfraName, m.GPU = old.DeployID, old.DeepInfraName, old.GPU
	redeploy := m.needsRedeploy(old) && (old.DeployID != "" || old.DeepInfraName != "")
	if redeploy {
		if err := deleteDeployment(cb, old); err != nil {
			return jsonResponse(http.StatusBadGateway, map[string]string{"error": "delete deployment: " + err.Error()})
		}
		m.DeployID, m.DeepInfraName, m.GPU = "", "", ""
		modelStore.clearRunning(m.ID)
	}
	changed := m.settingsChanged(old) // before update: the store owns &m afterwards and ensureRunning may write it
	if err := modelStore.update(&m); err != nil {
		return jsonResponse(http.StatusInternalServerError, map[string]string{"error": "could not persist model: " + err.Error()})
	}
	if changed {
		modelStore.clearFailedGPUs(m.ID) // the settings that failed on a GPU are gone; a GPU-list-only edit keeps them
	}
	modelStore.setProvisionError(m.ID, "")
	return jsonResponse(http.StatusOK, map[string]any{"ok": true, "model": m, "redeployed": redeploy})
}

func removeModelResponse(cb, id string) pluginapi.ManagementResponse {
	if id == "" {
		return jsonResponse(http.StatusBadRequest, map[string]string{"error": "missing id"})
	}
	// Hold the per-id lock so teardown can't race a concurrent provision into an orphaned
	// (billing-but-untracked) deployment; delete by the recorded deploy id (authoritative).
	unlock := modelStore.lock(id)
	defer unlock()
	m, ok := modelStore.get(id)
	if !ok {
		return jsonResponse(http.StatusNotFound, map[string]string{"error": "model " + id + " not found"})
	}
	// Tear down the deployment first so removal also stops billing; only drop the model on success,
	// so a failed delete keeps the linkage for retry rather than orphaning the deployment.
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

// --- response builders ---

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
