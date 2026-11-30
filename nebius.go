package main

import (
	"cmp"
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"maps"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	nebiusAPI      = "https://api.nebius.cloud"
	nebiusTokenURL = "https://auth.eu.nebius.com/oauth2/token/exchange"

	nebiusCacheDir                   = "/hf-cache"
	nebiusJWTExpiry                  = 5 * time.Minute
	nebiusMaxTokenMargin             = 5 * time.Minute
	nebiusSingleGPUSharedMemoryBytes = int64(16) << 30
	nebiusMultiGPUSharedMemoryBytes  = int64(32) << 30
)

type nebiusPlatformInfo struct {
	label      string
	usdPerHour float64
}

// Static on-demand USD/GPU-hour rates (Nebius has no simple list-price endpoint; source: docs.nebius.com/compute/resources/pricing, 2026-11-30).
var nebiusPlatforms = map[string]nebiusPlatformInfo{
	"gpu-b300-sxm":   {label: "B300", usdPerHour: 9.50},
	"gpu-b200-sxm":   {label: "B200", usdPerHour: 8.50},
	"gpu-b200-sxm-a": {label: "B200", usdPerHour: 8.50},
	"gpu-rtx6000":    {label: "RTX PRO 6000", usdPerHour: 1.80},
	"gpu-rtx6000-a":  {label: "RTX PRO 6000", usdPerHour: 1.80},
	"gpu-h200-sxm":   {label: "H200", usdPerHour: 5.40},
	"gpu-h100-sxm":   {label: "H100", usdPerHour: 4.50},
	"gpu-l40s-a":     {label: "L40S", usdPerHour: 1.35},
	"gpu-l40s-d":     {label: "L40S", usdPerHour: 1.35},
}

type nebiusProvider struct {
	baseURL  string
	tokenURL string
	do       httpDoFunc

	tokenMu        sync.Mutex
	accessToken    string
	tokenRefreshAt time.Time

	gpuMu           sync.Mutex
	gpuCache        []gpuOption
	gpuCacheTime    time.Time
	projectID       string
	projectTenantID string
	projectRegion   string

	ready readinessCache
}

func init() {
	registerProvider(&nebiusProvider{
		baseURL:  nebiusAPI,
		tokenURL: nebiusTokenURL,
		do:       httpDo,
	})
}

func (p *nebiusProvider) id() string        { return providerNebius }
func (p *nebiusProvider) label() string     { return "Nebius" }
func (p *nebiusProvider) coldStart() string { return "~5-10 min" }

func (p *nebiusProvider) validateCredential(raw string) error {
	_, err := parseNebiusCredentials(raw)
	return err
}

func (p *nebiusProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	return selfHostedUpstream(m, anthropic)
}

func (p *nebiusProvider) resetCache() {
	p.tokenMu.Lock()
	p.accessToken = ""
	p.tokenRefreshAt = time.Time{}
	p.tokenMu.Unlock()

	p.gpuMu.Lock()
	p.gpuCache = nil
	p.gpuCacheTime = time.Time{}
	p.projectID = ""
	p.projectTenantID = ""
	p.projectRegion = ""
	p.gpuMu.Unlock()

	p.ready.reset()
}

type nebiusCredentials struct {
	key *rsa.PrivateKey
	kid string
	iss string
	sub string
}

func parseNebiusCredentials(raw string) (*nebiusCredentials, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, errors.New("empty Nebius credentials JSON")
	}

	var document struct {
		SubjectCredentials *struct {
			Alg        string `json:"alg"`
			PrivateKey string `json:"private-key"`
			KID        string `json:"kid"`
			Iss        string `json:"iss"`
			Sub        string `json:"sub"`
		} `json:"subject-credentials"`
	}
	if err := json.Unmarshal([]byte(trimmed), &document); err != nil {
		return nil, fmt.Errorf("invalid Nebius credentials JSON: %w", err)
	}
	if document.SubjectCredentials == nil {
		return nil, errors.New("Nebius credentials JSON missing subject-credentials")
	}

	subject := document.SubjectCredentials
	if subject.Alg != "" && subject.Alg != "RS256" {
		return nil, fmt.Errorf("unsupported Nebius credentials algorithm %q (expected RS256)", subject.Alg)
	}

	kid := strings.TrimSpace(subject.KID)
	iss := strings.TrimSpace(subject.Iss)
	sub := strings.TrimSpace(subject.Sub)
	if kid == "" {
		return nil, errors.New("Nebius credentials missing subject-credentials.kid")
	}
	if iss == "" {
		return nil, errors.New("Nebius credentials missing subject-credentials.iss")
	}
	if sub == "" {
		return nil, errors.New("Nebius credentials missing subject-credentials.sub")
	}

	block, _ := pem.Decode([]byte(subject.PrivateKey))
	if block == nil {
		return nil, errors.New("Nebius credentials subject-credentials.private-key is not valid PEM")
	}

	var rsaKey *rsa.PrivateKey
	if parsed, err := x509.ParsePKCS8PrivateKey(block.Bytes); err == nil {
		var ok bool
		rsaKey, ok = parsed.(*rsa.PrivateKey)
		if !ok {
			return nil, errors.New("Nebius private key must be RSA")
		}
	} else if parsed, err := x509.ParsePKCS1PrivateKey(block.Bytes); err == nil {
		rsaKey = parsed
	} else {
		return nil, errors.New("Nebius private key is not a valid PKCS#8 or PKCS#1 RSA key")
	}

	return &nebiusCredentials{key: rsaKey, kid: kid, iss: iss, sub: sub}, nil
}

func (c *nebiusCredentials) signJWT(now time.Time) (string, error) {
	header, err := json.Marshal(struct {
		Alg string `json:"alg"`
		Typ string `json:"typ"`
		KID string `json:"kid"`
	}{Alg: "RS256", Typ: "JWT", KID: c.kid})
	if err != nil {
		return "", err
	}

	issuedAt := now.Unix()
	payload, err := json.Marshal(struct {
		Iss string `json:"iss"`
		Sub string `json:"sub"`
		Iat int64  `json:"iat"`
		Exp int64  `json:"exp"`
	}{Iss: c.iss, Sub: c.sub, Iat: issuedAt, Exp: issuedAt + int64(nebiusJWTExpiry.Seconds())})
	if err != nil {
		return "", err
	}

	signingInput := base64.RawURLEncoding.EncodeToString(header) + "." + base64.RawURLEncoding.EncodeToString(payload)
	digest := sha256.Sum256([]byte(signingInput))
	signature, err := rsa.SignPKCS1v15(rand.Reader, c.key, crypto.SHA256, digest[:])
	if err != nil {
		return "", fmt.Errorf("sign Nebius JWT: %w", err)
	}
	return signingInput + "." + base64.RawURLEncoding.EncodeToString(signature), nil
}

func (p *nebiusProvider) requireProjectID() (string, error) {
	if providerCredential(providerNebius) == "" {
		return "", missingCredentialError(p)
	}
	projectID := getConfig().NebiusProjectID
	if projectID == "" {
		return "", errors.New("Nebius project id not configured")
	}
	return projectID, nil
}

func (p *nebiusProvider) bearerToken(failedToken string) (string, error) {
	raw := providerCredential(providerNebius)
	if raw == "" {
		return "", missingCredentialError(p)
	}

	p.tokenMu.Lock()
	defer p.tokenMu.Unlock()

	now := time.Now()
	if p.accessToken != "" && now.Before(p.tokenRefreshAt) && (failedToken == "" || p.accessToken != failedToken) {
		return p.accessToken, nil
	}

	credentials, err := parseNebiusCredentials(raw)
	if err != nil {
		return "", err
	}
	assertion, err := credentials.signJWT(now)
	if err != nil {
		return "", err
	}

	form := url.Values{
		"grant_type":           {"urn:ietf:params:oauth:grant-type:token-exchange"},
		"requested_token_type": {"urn:ietf:params:oauth:token-type:access_token"},
		"subject_token":        {assertion},
		"subject_token_type":   {"urn:ietf:params:oauth:token-type:jwt"},
	}.Encode()
	headers := map[string][]string{"Content-Type": {"application/x-www-form-urlencoded"}}

	// Empty callback id keeps signed JWTs and access tokens out of CPA request logs.
	resp, err := p.do(context.Background(), "", "POST", p.tokenURL, headers, []byte(form))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", nebiusError(resp.StatusCode, resp.Body)
	}

	var parsed struct {
		AccessToken string `json:"access_token"`
		ExpiresIn   int64  `json:"expires_in"`
	}
	if err := json.Unmarshal(resp.Body, &parsed); err != nil {
		return "", fmt.Errorf("decode Nebius token exchange: %w", err)
	}
	if parsed.AccessToken == "" {
		return "", errors.New("decode Nebius token exchange: empty access_token")
	}

	p.accessToken = parsed.AccessToken
	if parsed.ExpiresIn > 0 {
		ttl := time.Duration(parsed.ExpiresIn) * time.Second
		margin := min(nebiusMaxTokenMargin, ttl/2)
		p.tokenRefreshAt = time.Now().Add(ttl - margin)
	} else {
		p.tokenRefreshAt = time.Time{}
	}
	return p.accessToken, nil
}

// Empty callback id keeps authToken and IAM tokens out of CPA request logs.
func (p *nebiusProvider) doJSON(method, endpointPath string, reqBody, out any) error {
	token, err := p.bearerToken("")
	if err != nil {
		return err
	}

	headers := map[string][]string{"Authorization": {"Bearer " + token}}
	err = doJSON(p.do, providerNebius, "", method, p.baseURL+endpointPath, headers, reqBody, out)
	if isHTTPStatus(err, http.StatusUnauthorized) {
		token, err = p.bearerToken(token)
		if err != nil {
			return err
		}
		headers = map[string][]string{"Authorization": {"Bearer " + token}}
		err = doJSON(p.do, providerNebius, "", method, p.baseURL+endpointPath, headers, reqBody, out)
	}

	var httpErr *providerHTTPError
	if errors.As(err, &httpErr) {
		return nebiusError(httpErr.status, httpErr.body)
	}
	return err
}

type nebiusServiceError struct {
	Code         string `json:"code"`
	QuotaFailure *struct {
		Violations []struct {
			Quota     string `json:"quota"`
			Limit     string `json:"limit"`
			Requested string `json:"requested"`
			Region    string `json:"region"`
		} `json:"violations"`
	} `json:"quotaFailure"`
	OperationConflict json.RawMessage `json:"operationConflict"`
	BadResourceState  json.RawMessage `json:"badResourceState"`
}

type nebiusRPCStatus struct {
	Code    int                  `json:"code"`
	Message string               `json:"message"`
	Details []nebiusServiceError `json:"details"`
}

type nebiusOperation struct {
	ResourceID string           `json:"resourceId"`
	Status     *nebiusRPCStatus `json:"status"`
}

func formatNebiusQuota(serviceError *nebiusServiceError) string {
	if serviceError == nil || serviceError.QuotaFailure == nil {
		return ""
	}
	var parts []string
	for _, violation := range serviceError.QuotaFailure.Violations {
		var fields []string
		for _, pair := range [][2]string{
			{"quota ", violation.Quota},
			{"limit ", violation.Limit},
			{"requested ", violation.Requested},
			{"", violation.Region},
		} {
			if pair[1] != "" {
				fields = append(fields, pair[0]+pair[1])
			}
		}
		if len(fields) > 0 {
			parts = append(parts, strings.Join(fields, ", "))
		}
	}
	return strings.Join(parts, "; ")
}

func formatNebiusStatus(status *nebiusRPCStatus) string {
	if status == nil {
		return ""
	}
	var parts []string
	if message := strings.TrimSpace(status.Message); message != "" {
		parts = append(parts, message)
	}
	for i := range status.Details {
		if quota := formatNebiusQuota(&status.Details[i]); quota != "" {
			parts = append(parts, quota)
		}
	}
	return strings.Join(parts, ": ")
}

func nebiusError(status int, body []byte) error {
	var rpcStatus nebiusRPCStatus
	if json.Unmarshal(body, &rpcStatus) == nil {
		if summary := formatNebiusStatus(&rpcStatus); summary != "" {
			formatted := providerError(providerNebius, status, []byte(summary)).(*providerHTTPError)
			formatted.body = body
			return formatted
		}
	}
	return providerError(providerNebius, status, body)
}

func nebiusOperationError(status *nebiusRPCStatus) error {
	message := cmp.Or(formatNebiusStatus(status), fmt.Sprintf("operation failed with code %d", status.Code))
	return providerError(providerNebius, http.StatusOK, []byte(message))
}

func isNebiusKeepStartStatus(status *nebiusRPCStatus) bool {
	if status == nil {
		return false
	}
	return slices.ContainsFunc(status.Details, func(detail nebiusServiceError) bool {
		return detail.Code == "OperationConflict" || detail.Code == "BadResourceState" ||
			(len(detail.OperationConflict) > 0 && string(detail.OperationConflict) != "null") ||
			(len(detail.BadResourceState) > 0 && string(detail.BadResourceState) != "null")
	})
}

type nebiusEndpoint struct {
	Metadata struct {
		ID        string `json:"id"`
		Name      string `json:"name"`
		UpdatedAt string `json:"updatedAt"`
	} `json:"metadata"`
	Spec struct {
		Platform string `json:"platform"`
		Preset   string `json:"preset"`
	} `json:"spec"`
	Status struct {
		State           string   `json:"state"`
		PublicEndpoints []string `json:"publicEndpoints"`
		StateDetails    *struct {
			Code         string              `json:"code"`
			Message      string              `json:"message"`
			ServiceError *nebiusServiceError `json:"serviceError"`
		} `json:"stateDetails"`
	} `json:"status"`
}

func (endpoint *nebiusEndpoint) httpsURL() string {
	for _, raw := range endpoint.Status.PublicEndpoints {
		trimmed := strings.TrimSpace(raw)
		if strings.HasPrefix(trimmed, "https://") {
			return strings.TrimRight(trimmed, "/")
		}
	}
	return ""
}

func (endpoint *nebiusEndpoint) failReason() string {
	details := endpoint.Status.StateDetails
	if details == nil {
		return ""
	}
	var parts []string
	if details.Code != "" {
		parts = append(parts, details.Code)
	}
	if message := strings.TrimSpace(details.Message); message != "" {
		parts = append(parts, message)
	}
	if quota := formatNebiusQuota(details.ServiceError); quota != "" {
		parts = append(parts, quota)
	}
	return strings.Join(parts, ": ")
}

func (endpoint *nebiusEndpoint) gpuConfig() string {
	if endpoint.Spec.Platform == "" || endpoint.Spec.Preset == "" {
		return ""
	}
	prefix, _, ok := strings.Cut(endpoint.Spec.Preset, "gpu-")
	if !ok {
		return ""
	}
	count, err := strconv.Atoi(prefix)
	if err != nil || count <= 0 {
		return ""
	}
	return fmt.Sprintf("%dx%s/%s", count, endpoint.Spec.Platform, endpoint.Spec.Preset)
}

func (p *nebiusProvider) getEndpoint(m *Model) (*nebiusEndpoint, error) {
	var endpointPath string
	if m.DeployID != "" {
		endpointPath = "/ai/v1/endpoints/" + url.PathEscape(m.DeployID)
	} else {
		projectID, err := p.requireProjectID()
		if err != nil {
			return nil, err
		}
		query := url.Values{
			"parentId": {projectID},
			"name":     {m.DeployName},
		}.Encode()
		endpointPath = "/ai/v1/endpoints/get-by-name?" + query
	}

	var endpoint nebiusEndpoint
	err := p.doJSON("GET", endpointPath, nil, &endpoint)
	if isHTTPStatus(err, http.StatusNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &endpoint, nil
}

func (p *nebiusProvider) status(_ string, models []*Model) (map[string]*deployment, error) {
	if providerCredential(providerNebius) == "" {
		return nil, missingCredentialError(p)
	}

	out := make(map[string]*deployment, len(models))
	for _, m := range models {
		if m.DeployID == "" && m.DeployName == "" {
			continue
		}
		if m.DeployID != "" && m.Endpoint != "" && p.ready.isReady(m.DeployID) {
			out[m.ID] = &deployment{
				ID:       m.DeployID,
				Name:     m.DeployName,
				Status:   "running",
				Endpoint: m.Endpoint,
				GPU:      m.GPU,
			}
			continue
		}

		endpoint, err := p.getEndpoint(m)
		if err != nil {
			return nil, err
		}
		if endpoint == nil {
			if m.DeployID != "" {
				p.ready.drop(m.DeployID)
			}
			continue
		}
		if endpoint.Status.State != "RUNNING" {
			p.ready.drop(endpoint.Metadata.ID)
		}
		if endpoint.Status.State == "DELETING" {
			continue
		}

		endpointURL := endpoint.httpsURL()
		var normalized string
		switch endpoint.Status.State {
		case "RUNNING":
			if endpointURL != "" && p.ready.check(p.do, endpoint.Metadata.ID, endpointURL, m.EndpointKey) {
				normalized = "running"
			} else {
				normalized = "initializing"
			}
		case "IMAGE_PULLING":
			normalized = "downloading"
		case "STOPPED":
			normalized = "stopped"
		case "STOPPING":
			normalized = "stopping"
		case "ERROR":
			normalized = "failed"
		default:
			normalized = "deploying"
		}

		var updatedAt int64
		if parsed, err := time.Parse(time.RFC3339Nano, endpoint.Metadata.UpdatedAt); err == nil {
			updatedAt = parsed.Unix()
		}
		out[m.ID] = &deployment{
			ID:         endpoint.Metadata.ID,
			Name:       endpoint.Metadata.Name,
			Status:     normalized,
			FailReason: endpoint.failReason(),
			UpdatedAt:  updatedAt,
			Endpoint:   endpointURL,
			GPU:        endpoint.gpuConfig(),
		}
	}
	return out, nil
}

// joinShellArgs POSIX-quotes args containing JSON or spaces because EndpointSpec.args is a single string.
func joinShellArgs(args []string) string {
	quoted := make([]string, len(args))
	for i, arg := range args {
		if arg == "" {
			quoted[i] = "''"
			continue
		}
		safe := true
		for j := 0; j < len(arg); j++ {
			char := arg[j]
			if !((char >= 'a' && char <= 'z') || (char >= 'A' && char <= 'Z') || (char >= '0' && char <= '9') ||
				char == '_' || char == '-' || char == '.' || char == '/' || char == ':' || char == '=' || char == ',' || char == '+' || char == '@') {
				safe = false
				break
			}
		}
		if safe {
			quoted[i] = arg
		} else {
			quoted[i] = "'" + strings.ReplaceAll(arg, "'", `'\''`) + "'"
		}
	}
	return strings.Join(quoted, " ")
}

func (p *nebiusProvider) create(_ string, m *Model, gpu string) (*deployment, error) {
	projectID, err := p.requireProjectID()
	if err != nil {
		return nil, err
	}

	gpuRest, gpuCount, err := parseGPU(gpu)
	if err != nil {
		return nil, err
	}
	platform, preset, ok := strings.Cut(gpuRest, "/")
	if !ok || platform == "" || preset == "" {
		return nil, fmt.Errorf("invalid Nebius gpu %q (expected <count>x<platform>/<preset>)", gpu)
	}

	cacheDir := ""
	if m.Volume != "" {
		cacheDir = nebiusCacheDir
	}
	// Nebius enforces Bearer auth at the managed proxy via authToken, so leave --api-key off args.
	runtime := buildRuntime(m, gpuCount, cacheDir, "")

	sharedMemoryBytes := nebiusSingleGPUSharedMemoryBytes
	if gpuCount > 1 {
		sharedMemoryBytes = nebiusMultiGPUSharedMemoryBytes
	}

	spec := map[string]any{
		"image":            runtime.Image,
		"containerCommand": joinShellArgs(runtime.Entrypoint),
		"args":             joinShellArgs(runtime.Args),
		"ports": []map[string]any{
			{"containerPort": runtimePort, "protocol": "HTTP"},
		},
		"platform": platform,
		"preset":   preset,
		"disk": map[string]any{
			"type":      "NETWORK_SSD",
			"sizeBytes": strconv.FormatInt(int64(m.DiskGB)<<30, 10),
		},
		"shmSizeBytes": strconv.FormatInt(sharedMemoryBytes, 10),
		"preemptible":  false,
		"pricingModel": map[string]any{"onDemand": map[string]any{}},
		"publicIp":     false,
	}
	if len(runtime.Env) > 0 {
		environmentVariables := make([]map[string]string, 0, len(runtime.Env))
		for _, key := range slices.Sorted(maps.Keys(runtime.Env)) {
			environmentVariables = append(environmentVariables, map[string]string{"name": key, "value": runtime.Env[key]})
		}
		spec["environmentVariables"] = environmentVariables
	}
	if m.EndpointKey != "" {
		spec["authToken"] = m.EndpointKey
	}
	if m.Volume != "" {
		spec["volumes"] = []map[string]any{
			{
				"source":        m.Volume,
				"containerPath": nebiusCacheDir,
				"mode":          "READ_WRITE",
			},
		}
	}

	payload := map[string]any{
		"metadata": map[string]any{
			"parentId": projectID,
			"name":     m.DeployName,
			"labels":   map[string]string{"managed-by": pluginID},
		},
		"spec": spec,
	}

	var operation nebiusOperation
	if err := p.doJSON("POST", "/ai/v1/endpoints", payload, &operation); err != nil {
		var httpErr *providerHTTPError
		if errors.As(err, &httpErr) && (httpErr.status < 400 || httpErr.status >= 500) {
			return nil, errors.New(err.Error())
		}
		return nil, err
	}
	if operation.Status != nil && operation.Status.Code != 0 {
		return nil, errors.New(nebiusOperationError(operation.Status).Error())
	}
	if operation.ResourceID == "" {
		return nil, errors.New("decode Nebius create endpoint operation: missing resourceId")
	}

	p.ready.drop(operation.ResourceID)
	return &deployment{
		ID:     operation.ResourceID,
		Name:   m.DeployName,
		Status: "deploying",
		GPU:    gpu,
	}, nil
}

func (p *nebiusProvider) endpointAction(endpointID, action string) error {
	if providerCredential(providerNebius) == "" {
		return missingCredentialError(p)
	}
	p.ready.drop(endpointID)

	var operation nebiusOperation
	err := p.doJSON("POST", "/ai/v1/endpoints/"+action, map[string]string{"id": endpointID}, &operation)
	if err != nil {
		if action != "start" {
			return err
		}
		var httpErr *providerHTTPError
		if !errors.As(err, &httpErr) {
			return &startDispositionError{err: err, target: errKeepDeployment}
		}
		if httpErr.status == http.StatusConflict || httpErr.status == http.StatusTooManyRequests || httpErr.status >= http.StatusInternalServerError {
			return &startDispositionError{err: err, target: errKeepDeployment}
		}
		var rpcStatus nebiusRPCStatus
		if json.Unmarshal(httpErr.body, &rpcStatus) == nil && isNebiusKeepStartStatus(&rpcStatus) {
			return &startDispositionError{err: err, target: errKeepDeployment}
		}
		return err
	}
	if operation.Status != nil && operation.Status.Code != 0 {
		operationErr := nebiusOperationError(operation.Status)
		if action == "start" && isNebiusKeepStartStatus(operation.Status) {
			return &startDispositionError{err: operationErr, target: errKeepDeployment}
		}
		return operationErr
	}
	return nil
}

func (p *nebiusProvider) start(_ string, _ *Model, dep *deployment) error {
	return p.endpointAction(dep.ID, "start")
}

func (p *nebiusProvider) stop(_ string, _ *Model, dep *deployment) error {
	return p.endpointAction(dep.ID, "stop")
}

func (p *nebiusProvider) remove(_ string, _ *Model, deployID string) error {
	if providerCredential(providerNebius) == "" {
		return missingCredentialError(p)
	}
	p.ready.drop(deployID)

	var operation nebiusOperation
	err := p.doJSON("DELETE", "/ai/v1/endpoints/"+url.PathEscape(deployID), nil, &operation)
	if isHTTPStatus(err, http.StatusNotFound) {
		return nil
	}
	if err != nil {
		return err
	}
	if operation.Status != nil && operation.Status.Code != 0 {
		return nebiusOperationError(operation.Status)
	}
	return nil
}

func (p *nebiusProvider) projectInfo(projectID string) (tenantID, region string, err error) {
	p.gpuMu.Lock()
	if p.projectID == projectID && p.projectTenantID != "" {
		tenantID, region = p.projectTenantID, p.projectRegion
		p.gpuMu.Unlock()
		return tenantID, region, nil
	}
	p.gpuMu.Unlock()

	var project struct {
		Metadata struct {
			ParentID string `json:"parentId"`
		} `json:"metadata"`
		Spec struct {
			Region string `json:"region"`
		} `json:"spec"`
	}
	if err := p.doJSON("GET", "/iam/v2/projects/"+url.PathEscape(projectID), nil, &project); err != nil {
		return "", "", err
	}
	if project.Metadata.ParentID == "" {
		return "", "", fmt.Errorf("Nebius project %q missing tenant parentId", projectID)
	}

	p.gpuMu.Lock()
	if p.projectID != projectID {
		p.gpuCache = nil
		p.gpuCacheTime = time.Time{}
	}
	p.projectID = projectID
	p.projectTenantID = project.Metadata.ParentID
	p.projectRegion = project.Spec.Region
	p.gpuMu.Unlock()
	return project.Metadata.ParentID, project.Spec.Region, nil
}

type nebiusAvailability struct {
	AvailabilityLevel string      `json:"availabilityLevel"`
	Available         json.Number `json:"available"`
	DataState         string      `json:"dataState"`
}

func (availability *nebiusAvailability) isAvailable() bool {
	if availability == nil || availability.DataState != "DATA_STATE_FRESH" {
		return false
	}
	count, err := availability.Available.Int64()
	if err != nil || count < 1 {
		return false
	}
	switch availability.AvailabilityLevel {
	case "AVAILABILITY_LEVEL_HIGH", "AVAILABILITY_LEVEL_MEDIUM", "AVAILABILITY_LEVEL_LOW":
		return true
	default:
		return false
	}
}

func (p *nebiusProvider) gpus(_ string, _ *Model, fresh bool) ([]gpuOption, error) {
	projectID, err := p.requireProjectID()
	if err != nil {
		return nil, err
	}
	if !fresh {
		p.gpuMu.Lock()
		if p.projectID == projectID && time.Since(p.gpuCacheTime) < gpuCacheTTL && p.gpuCache != nil {
			cached := p.gpuCache
			p.gpuMu.Unlock()
			return cached, nil
		}
		p.gpuMu.Unlock()
	}

	tenantID, region, err := p.projectInfo(projectID)
	if err != nil {
		return nil, err
	}

	type catalogEntry struct {
		platform   string
		preset     string
		gpuCount   int
		memoryGB   int
		usdPerHour float64
		available  bool
	}
	entries := map[string]*catalogEntry{}
	var pageToken string
	for {
		query := url.Values{
			"parentId": {tenantID},
			"pageSize": {"100"},
		}
		if pageToken != "" {
			query.Set("pageToken", pageToken)
		}

		var page struct {
			Items []struct {
				Spec struct {
					Region          string `json:"region"`
					ComputeInstance *struct {
						Platform           string `json:"platform"`
						GPUMemoryGigabytes int    `json:"gpuMemoryGigabytes"`
						Preset             *struct {
							Name      string `json:"name"`
							Resources struct {
								GPUCount int `json:"gpuCount"`
							} `json:"resources"`
						} `json:"preset"`
					} `json:"computeInstance"`
				} `json:"spec"`
				Status struct {
					OnDemand *nebiusAvailability `json:"onDemand"`
				} `json:"status"`
			} `json:"items"`
			NextPageToken string `json:"nextPageToken"`
		}
		if err := p.doJSON("GET", "/capacity/v1/resource-advice?"+query.Encode(), nil, &page); err != nil {
			return nil, err
		}

		for _, item := range page.Items {
			if region != "" && item.Spec.Region != region {
				continue
			}
			instance := item.Spec.ComputeInstance
			if instance == nil || instance.Preset == nil || instance.Platform == "" || instance.Preset.Name == "" || instance.Preset.Resources.GPUCount <= 0 {
				continue
			}

			gpuCount := instance.Preset.Resources.GPUCount
			name := fmt.Sprintf("%dx%s/%s", gpuCount, instance.Platform, instance.Preset.Name)
			available := item.Status.OnDemand.isAvailable()
			memoryGB := gpuCount * instance.GPUMemoryGigabytes

			if existing, ok := entries[name]; ok {
				if available {
					existing.available = true
				}
				if existing.memoryGB == 0 && memoryGB > 0 {
					existing.memoryGB = memoryGB
				}
				continue
			}
			usdPerHour := math.Round(nebiusPlatforms[instance.Platform].usdPerHour*float64(gpuCount)*100) / 100
			entries[name] = &catalogEntry{
				platform:   instance.Platform,
				preset:     instance.Preset.Name,
				gpuCount:   gpuCount,
				memoryGB:   memoryGB,
				usdPerHour: usdPerHour,
				available:  available,
			}
		}

		if page.NextPageToken == "" || page.NextPageToken == pageToken {
			break
		}
		pageToken = page.NextPageToken
	}

	type platformGroupKey struct {
		platform string
		gpuCount int
	}
	groupCounts := map[platformGroupKey]int{}
	for _, entry := range entries {
		groupCounts[platformGroupKey{entry.platform, entry.gpuCount}]++
	}

	out := make([]gpuOption, 0, len(entries))
	for name, entry := range entries {
		base := nebiusPlatforms[entry.platform].label
		if base == "" {
			base = strings.TrimPrefix(entry.platform, "gpu-")
		}
		label := fmt.Sprintf("%dx %s", entry.gpuCount, base)
		if groupCounts[platformGroupKey{entry.platform, entry.gpuCount}] > 1 {
			suffix := strings.TrimPrefix(entry.preset, fmt.Sprintf("%dgpu-", entry.gpuCount))
			label += " (" + suffix + ")"
		}
		out = append(out, gpuOption{
			Name:       name,
			Label:      label,
			MemoryGB:   entry.memoryGB,
			USDPerHour: entry.usdPerHour,
			Available:  entry.available,
		})
	}

	slices.SortFunc(out, func(a, b gpuOption) int {
		if priceOrder := compareGPUPrice(a.USDPerHour, b.USDPerHour); priceOrder != 0 {
			return priceOrder
		}
		return cmp.Compare(a.Name, b.Name)
	})

	p.gpuMu.Lock()
	p.gpuCache = out
	p.gpuCacheTime = time.Now()
	p.gpuMu.Unlock()
	return out, nil
}
