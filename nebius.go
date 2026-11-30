package main

import (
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
	"math"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

const (
	nebiusAPI      = "https://api.nebius.cloud"
	nebiusTokenURL = "https://auth.eu.nebius.com/oauth2/token/exchange"

	nebiusCacheDir       = "/hf-cache"
	nebiusJWTExpiry      = 5 * time.Minute
	nebiusMaxTokenMargin = 5 * time.Minute
	nebiusSingleGPUShm   = int64(16) << 30
	nebiusMultiGPUShm    = int64(32) << 30
)

// Static on-demand USD/GPU-hour rates (Nebius has no simple list-price endpoint; source: docs.nebius.com/compute/resources/pricing, 2026-11-30).
var nebiusGPUPricePerHour = map[string]float64{
	"gpu-b300-sxm":   9.50,
	"gpu-b200-sxm":   8.50,
	"gpu-b200-sxm-a": 8.50,
	"gpu-rtx6000":    1.80,
	"gpu-rtx6000-a":  1.80,
	"gpu-h200-sxm":   5.40,
	"gpu-h100-sxm":   4.50,
	"gpu-l40s-a":     1.35,
	"gpu-l40s-d":     1.35,
}

var nebiusPlatformLabel = map[string]string{
	"gpu-b300-sxm":   "B300",
	"gpu-b200-sxm":   "B200",
	"gpu-b200-sxm-a": "B200",
	"gpu-rtx6000":    "RTX PRO 6000",
	"gpu-rtx6000-a":  "RTX PRO 6000",
	"gpu-h200-sxm":   "H200",
	"gpu-h100-sxm":   "H100",
	"gpu-l40s-a":     "L40S",
	"gpu-l40s-d":     "L40S",
}

type nebiusProvider struct {
	baseURL  string
	tokenURL string
	do       httpDoFunc

	tokenMu        sync.Mutex
	accessToken    string
	tokenRefreshAt time.Time
	tokenCredHash  [32]byte

	gpuMu        sync.Mutex
	gpuCache     []gpuOption
	gpuCacheTime time.Time
	gpuCacheProj string
	projID       string
	projTenantID string
	projRegion   string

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

func (p *nebiusProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	return selfHostedUpstream(m, anthropic)
}

func (p *nebiusProvider) resetCache() {
	p.tokenMu.Lock()
	p.accessToken = ""
	p.tokenRefreshAt = time.Time{}
	p.tokenCredHash = [32]byte{}
	p.tokenMu.Unlock()

	p.gpuMu.Lock()
	p.gpuCache = nil
	p.gpuCacheTime = time.Time{}
	p.gpuCacheProj = ""
	p.projID = ""
	p.projTenantID = ""
	p.projRegion = ""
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
	var doc struct {
		SubjectCredentials *struct {
			Alg        string `json:"alg"`
			PrivateKey string `json:"private-key"`
			KID        string `json:"kid"`
			Iss        string `json:"iss"`
			Sub        string `json:"sub"`
		} `json:"subject-credentials"`
	}
	if err := json.Unmarshal([]byte(trimmed), &doc); err != nil {
		return nil, fmt.Errorf("invalid Nebius credentials JSON: %w", err)
	}
	if doc.SubjectCredentials == nil {
		return nil, errors.New("Nebius credentials JSON missing subject-credentials")
	}
	sc := doc.SubjectCredentials
	if sc.Alg != "" && sc.Alg != "RS256" {
		return nil, fmt.Errorf("unsupported Nebius credentials algorithm %q (expected RS256)", sc.Alg)
	}
	kid := strings.TrimSpace(sc.KID)
	iss := strings.TrimSpace(sc.Iss)
	sub := strings.TrimSpace(sc.Sub)
	if kid == "" {
		return nil, errors.New("Nebius credentials missing subject-credentials.kid")
	}
	if iss == "" {
		return nil, errors.New("Nebius credentials missing subject-credentials.iss")
	}
	if sub == "" {
		return nil, errors.New("Nebius credentials missing subject-credentials.sub")
	}
	block, _ := pem.Decode([]byte(sc.PrivateKey))
	if block == nil {
		return nil, errors.New("Nebius credentials subject-credentials.private-key is not valid PEM")
	}
	key, err := parseRSAPrivateKey(block.Bytes)
	if err != nil {
		return nil, err
	}
	return &nebiusCredentials{key: key, kid: kid, iss: iss, sub: sub}, nil
}

func parseRSAPrivateKey(der []byte) (*rsa.PrivateKey, error) {
	if parsed, err := x509.ParsePKCS8PrivateKey(der); err == nil {
		rsaKey, ok := parsed.(*rsa.PrivateKey)
		if !ok {
			return nil, errors.New("Nebius private key must be RSA")
		}
		return rsaKey, nil
	}
	if rsaKey, err := x509.ParsePKCS1PrivateKey(der); err == nil {
		return rsaKey, nil
	}
	return nil, errors.New("Nebius private key is not a valid PKCS#8 or PKCS#1 RSA key")
}

func (p *nebiusProvider) validateCredential(raw string) error {
	_, err := parseNebiusCredentials(raw)
	return err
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
	sig, err := rsa.SignPKCS1v15(rand.Reader, c.key, crypto.SHA256, digest[:])
	if err != nil {
		return "", fmt.Errorf("sign Nebius JWT: %w", err)
	}
	return signingInput + "." + base64.RawURLEncoding.EncodeToString(sig), nil
}

func (p *nebiusProvider) requireConfig() (string, error) {
	if providerCredential(providerNebius) == "" {
		return "", missingCredentialError(p)
	}
	projectID := getConfig().NebiusProjectID
	if projectID == "" {
		return "", errors.New("Nebius project id not configured")
	}
	return projectID, nil
}

func (p *nebiusProvider) bearerToken(callbackID, failedToken string) (string, error) {
	raw := providerCredential(providerNebius)
	if raw == "" {
		return "", missingCredentialError(p)
	}
	credHash := sha256.Sum256([]byte(raw))

	p.tokenMu.Lock()
	defer p.tokenMu.Unlock()

	now := time.Now()
	if p.accessToken != "" && p.tokenCredHash == credHash && now.Before(p.tokenRefreshAt) && (failedToken == "" || p.accessToken != failedToken) {
		return p.accessToken, nil
	}

	creds, err := parseNebiusCredentials(raw)
	if err != nil {
		return "", err
	}
	assertion, err := creds.signJWT(now)
	if err != nil {
		return "", err
	}

	form := url.Values{
		"grant_type":           {"urn:ietf:params:oauth:grant-type:token-exchange"},
		"requested_token_type": {"urn:ietf:params:oauth:token-type:access_token"},
		"subject_token":        {assertion},
		"subject_token_type":   {"urn:ietf:params:oauth:token-type:jwt"},
	}.Encode()
	headers := map[string][]string{
		"Content-Type": {"application/x-www-form-urlencoded"},
	}
	resp, err := p.do(context.Background(), callbackID, "POST", p.tokenURL, headers, []byte(form))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", nebiusAPIError(resp.StatusCode, resp.Body)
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
	p.tokenCredHash = credHash
	if parsed.ExpiresIn > 0 {
		ttl := time.Duration(parsed.ExpiresIn) * time.Second
		margin := min(nebiusMaxTokenMargin, ttl/2)
		p.tokenRefreshAt = time.Now().Add(ttl - margin)
	} else {
		p.tokenRefreshAt = time.Time{}
	}
	return p.accessToken, nil
}

func (p *nebiusProvider) doAPI(callbackID, method, endpointPath string, body []byte) (*pluginapi.HTTPResponse, error) {
	token, err := p.bearerToken(callbackID, "")
	if err != nil {
		return nil, err
	}
	reqHeaders := func(tok string) map[string][]string {
		headers := map[string][]string{
			"Authorization": {"Bearer " + tok},
		}
		if body != nil {
			headers["Content-Type"] = []string{"application/json"}
		}
		return headers
	}

	resp, err := p.do(context.Background(), callbackID, method, p.baseURL+endpointPath, reqHeaders(token), body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusUnauthorized {
		token, err = p.bearerToken(callbackID, token)
		if err != nil {
			return nil, err
		}
		resp, err = p.do(context.Background(), callbackID, method, p.baseURL+endpointPath, reqHeaders(token), body)
	}
	return resp, err
}

// flexInt64 decodes proto3 JSON int64 fields whether encoded as strings or numbers.
type flexInt64 int64

func (n *flexInt64) UnmarshalJSON(data []byte) error {
	s := strings.TrimSpace(string(data))
	if s == "" || s == "null" {
		*n = 0
		return nil
	}
	s = strings.Trim(s, `"`)
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return err
	}
	*n = flexInt64(v)
	return nil
}

type nebiusRPCStatus struct {
	Code    int                  `json:"code"`
	Message string               `json:"message"`
	Details []nebiusServiceError `json:"details"`
}

type nebiusServiceError struct {
	Code         string `json:"code"`
	Service      string `json:"service"`
	QuotaFailure *struct {
		Violations []struct {
			Quota     string `json:"quota"`
			Message   string `json:"message"`
			Limit     string `json:"limit"`
			Requested string `json:"requested"`
			Region    string `json:"region"`
		} `json:"violations"`
	} `json:"quotaFailure"`
	NotEnoughResources *struct {
		Violations []struct {
			ResourceType string `json:"resourceType"`
			Message      string `json:"message"`
			Requested    string `json:"requested"`
		} `json:"violations"`
	} `json:"notEnoughResources"`
	BadRequest *struct {
		Violations []struct {
			Field   string `json:"field"`
			Message string `json:"message"`
		} `json:"violations"`
	} `json:"badRequest"`
	BadResourceState *struct {
		Message string `json:"message"`
	} `json:"badResourceState"`
	ResourceConflict *struct {
		Message string `json:"message"`
	} `json:"resourceConflict"`
	OperationConflict *struct {
		ConflictingOperationID string `json:"conflictingOperationId"`
	} `json:"operationConflict"`
}

func formatServiceError(se *nebiusServiceError) string {
	if se == nil {
		return ""
	}
	var parts []string
	if se.QuotaFailure != nil {
		for _, v := range se.QuotaFailure.Violations {
			var detail []string
			if v.Quota != "" {
				detail = append(detail, "quota "+v.Quota)
			}
			if v.Limit != "" {
				detail = append(detail, "limit "+v.Limit)
			}
			if v.Requested != "" {
				detail = append(detail, "requested "+v.Requested)
			}
			if v.Region != "" {
				detail = append(detail, v.Region)
			}
			if v.Message != "" {
				detail = append(detail, v.Message)
			}
			if len(detail) > 0 {
				parts = append(parts, strings.Join(detail, ", "))
			}
		}
	}
	if se.NotEnoughResources != nil {
		for _, v := range se.NotEnoughResources.Violations {
			var detail []string
			if v.ResourceType != "" {
				detail = append(detail, v.ResourceType)
			}
			if v.Requested != "" {
				detail = append(detail, "requested "+v.Requested)
			}
			if v.Message != "" {
				detail = append(detail, v.Message)
			}
			if len(detail) > 0 {
				parts = append(parts, strings.Join(detail, ", "))
			}
		}
	}
	if se.BadRequest != nil {
		for _, v := range se.BadRequest.Violations {
			if v.Field != "" && v.Message != "" {
				parts = append(parts, v.Field+": "+v.Message)
			} else if v.Message != "" {
				parts = append(parts, v.Message)
			}
		}
	}
	if se.BadResourceState != nil && se.BadResourceState.Message != "" {
		parts = append(parts, se.BadResourceState.Message)
	}
	if se.ResourceConflict != nil && se.ResourceConflict.Message != "" {
		parts = append(parts, se.ResourceConflict.Message)
	}
	if se.OperationConflict != nil {
		parts = append(parts, "conflicting operation in progress")
	}
	if len(parts) > 0 {
		if se.Code != "" {
			return se.Code + ": " + strings.Join(parts, "; ")
		}
		return strings.Join(parts, "; ")
	}
	return se.Code
}

func formatRPCStatus(st *nebiusRPCStatus) string {
	if st == nil {
		return ""
	}
	var detailParts []string
	for i := range st.Details {
		if s := formatServiceError(&st.Details[i]); s != "" {
			detailParts = append(detailParts, s)
		}
	}
	msg := strings.TrimSpace(st.Message)
	if len(detailParts) > 0 {
		joined := strings.Join(detailParts, "; ")
		if msg != "" && !strings.Contains(strings.ToLower(joined), strings.ToLower(msg)) {
			return msg + ": " + joined
		}
		return joined
	}
	return msg
}

func nebiusAPIError(status int, body []byte) error {
	var rpcErr nebiusRPCStatus
	if json.Unmarshal(body, &rpcErr) == nil {
		if summary := formatRPCStatus(&rpcErr); summary != "" {
			return providerError(providerNebius, status, []byte(summary))
		}
	}
	var oauthErr struct {
		Error            string `json:"error"`
		ErrorDescription string `json:"error_description"`
		Message          string `json:"message"`
	}
	if json.Unmarshal(body, &oauthErr) == nil {
		switch {
		case oauthErr.ErrorDescription != "" && oauthErr.Error != "":
			return providerError(providerNebius, status, []byte(oauthErr.Error+": "+oauthErr.ErrorDescription))
		case oauthErr.ErrorDescription != "":
			return providerError(providerNebius, status, []byte(oauthErr.ErrorDescription))
		case oauthErr.Message != "":
			return providerError(providerNebius, status, []byte(oauthErr.Message))
		case oauthErr.Error != "":
			return providerError(providerNebius, status, []byte(oauthErr.Error))
		}
	}
	return providerError(providerNebius, status, body)
}

type nebiusOperation struct {
	ID         string           `json:"id"`
	ResourceID string           `json:"resourceId"`
	Status     *nebiusRPCStatus `json:"status"`
}

func decodeNebiusOperation(statusCode int, body []byte) (*nebiusOperation, error) {
	var op nebiusOperation
	if err := json.Unmarshal(body, &op); err != nil {
		return nil, fmt.Errorf("decode Nebius operation: %w", err)
	}
	if op.Status != nil && op.Status.Code != 0 {
		msg := formatRPCStatus(op.Status)
		if msg == "" {
			msg = fmt.Sprintf("operation failed with code %d", op.Status.Code)
		}
		return nil, providerError(providerNebius, statusCode, []byte(msg))
	}
	return &op, nil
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

func (ep *nebiusEndpoint) httpsURL() string {
	for _, raw := range ep.Status.PublicEndpoints {
		u := strings.TrimSpace(raw)
		if strings.HasPrefix(u, "https://") {
			return strings.TrimRight(u, "/")
		}
	}
	return ""
}

func (ep *nebiusEndpoint) failReason() string {
	sd := ep.Status.StateDetails
	if sd == nil {
		return ""
	}
	var parts []string
	if sd.Code != "" {
		parts = append(parts, sd.Code)
	}
	if msg := strings.TrimSpace(sd.Message); msg != "" {
		parts = append(parts, msg)
	}
	if se := formatServiceError(sd.ServiceError); se != "" && !strings.Contains(strings.Join(parts, ": "), se) {
		parts = append(parts, se)
	}
	return strings.Join(parts, ": ")
}

func (ep *nebiusEndpoint) gpuConfig() string {
	if ep.Spec.Platform == "" || ep.Spec.Preset == "" {
		return ""
	}
	prefix, _, ok := strings.Cut(ep.Spec.Preset, "gpu-")
	if !ok {
		return ""
	}
	count, err := strconv.Atoi(prefix)
	if err != nil || count <= 0 {
		return ""
	}
	return fmt.Sprintf("%dx%s/%s", count, ep.Spec.Platform, ep.Spec.Preset)
}

func (p *nebiusProvider) getEndpoint(callbackID, projectID string, m *Model) (*nebiusEndpoint, error) {
	var path string
	if m.DeployID != "" {
		path = "/ai/v1/endpoints/" + url.PathEscape(m.DeployID)
	} else {
		query := url.Values{
			"parentId": {projectID},
			"name":     {m.DeployName},
		}.Encode()
		path = "/ai/v1/endpoints/get-by-name?" + query
	}
	resp, err := p.doAPI(callbackID, "GET", path, nil)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, nebiusAPIError(resp.StatusCode, resp.Body)
	}
	var ep nebiusEndpoint
	if err := json.Unmarshal(resp.Body, &ep); err != nil {
		return nil, fmt.Errorf("decode Nebius endpoint: %w", err)
	}
	return &ep, nil
}

func (p *nebiusProvider) status(callbackID string, models []*Model) (map[string]*deployment, error) {
	projectID, err := p.requireConfig()
	if err != nil {
		return nil, err
	}
	out := make(map[string]*deployment, len(models))
	for _, m := range models {
		if m.DeployID == "" && m.DeployName == "" {
			continue
		}
		ep, err := p.getEndpoint(callbackID, projectID, m)
		if err != nil {
			return nil, err
		}
		if ep == nil {
			continue
		}
		if ep.Status.State != "RUNNING" {
			p.ready.drop(ep.Metadata.ID)
		}
		if ep.Status.State == "DELETING" {
			continue
		}

		endpointURL := ep.httpsURL()
		var normalized string
		switch ep.Status.State {
		case "RUNNING":
			if endpointURL != "" && p.ready.check(p.do, callbackID, ep.Metadata.ID, endpointURL, m.EndpointKey) {
				normalized = "running"
			} else {
				normalized = "initializing"
			}
		case "IMAGE_PULLING":
			normalized = "downloading"
		case "STOPPED", "STOPPING":
			normalized = "stopped"
		case "ERROR":
			normalized = "failed"
		default:
			normalized = "deploying"
		}

		var updatedAt int64
		if t, err := time.Parse(time.RFC3339Nano, ep.Metadata.UpdatedAt); err == nil {
			updatedAt = t.Unix()
		}
		out[m.ID] = &deployment{
			ID:         ep.Metadata.ID,
			Name:       ep.Metadata.Name,
			Status:     normalized,
			FailReason: ep.failReason(),
			UpdatedAt:  updatedAt,
			Endpoint:   endpointURL,
			GPU:        ep.gpuConfig(),
		}
	}
	return out, nil
}

// joinShellArgs POSIX-quotes args containing JSON or spaces because EndpointSpec.args is a single string.
func joinShellArgs(args []string) string {
	quoted := make([]string, len(args))
	for i, arg := range args {
		quoted[i] = shellQuoteArg(arg)
	}
	return strings.Join(quoted, " ")
}

func shellQuoteArg(s string) string {
	if s == "" {
		return "''"
	}
	safe := true
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
			c == '_' || c == '-' || c == '.' || c == '/' || c == ':' || c == '=' || c == ',' || c == '+' || c == '@') {
			safe = false
			break
		}
	}
	if safe {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func (p *nebiusProvider) create(callbackID string, m *Model, gpu string) (*deployment, error) {
	projectID, err := p.requireConfig()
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

	name := m.DeployName
	if name == "" {
		name = deploymentName(m.ID, time.Now())
	}

	rt := buildRuntime(m, gpuCount, nebiusCacheDir)
	envKeys := make([]string, 0, len(rt.Env))
	for k := range rt.Env {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	envVars := make([]map[string]string, 0, len(envKeys))
	for _, k := range envKeys {
		envVars = append(envVars, map[string]string{"name": k, "value": rt.Env[k]})
	}

	shmBytes := nebiusSingleGPUShm
	if gpuCount > 1 {
		shmBytes = nebiusMultiGPUShm
	}

	spec := map[string]any{
		"image":                rt.Image,
		"containerCommand":     joinShellArgs(rt.Entrypoint),
		"args":                 joinShellArgs(rt.Args),
		"environmentVariables": envVars,
		"ports": []map[string]any{
			{"containerPort": runtimePort, "protocol": "HTTP"},
		},
		"platform": platform,
		"preset":   preset,
		"disk": map[string]any{
			"type":      "NETWORK_SSD",
			"sizeBytes": strconv.FormatInt(int64(m.DiskGB)<<30, 10),
		},
		"shmSizeBytes": strconv.FormatInt(shmBytes, 10),
		"preemptible":  false,
		"pricingModel": map[string]any{"onDemand": map[string]any{}},
		"publicIp":     false,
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
			"name":     name,
			"labels":   map[string]string{"managed-by": pluginID},
		},
		"spec": spec,
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	resp, err := p.doAPI(callbackID, "POST", "/ai/v1/endpoints", body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, nebiusAPIError(resp.StatusCode, resp.Body)
	}
	op, err := decodeNebiusOperation(resp.StatusCode, resp.Body)
	if err != nil {
		return nil, err
	}
	if op.ResourceID == "" {
		return nil, errors.New("decode Nebius create endpoint operation: missing resourceId")
	}
	p.ready.drop(op.ResourceID)
	return &deployment{
		ID:     op.ResourceID,
		Name:   name,
		Status: "deploying",
		GPU:    gpu,
	}, nil
}

func (p *nebiusProvider) start(callbackID string, _ *Model, dep *deployment) error {
	return p.endpointAction(callbackID, dep.ID, "start")
}

func (p *nebiusProvider) stop(callbackID string, _ *Model, dep *deployment) error {
	return p.endpointAction(callbackID, dep.ID, "stop")
}

func (p *nebiusProvider) endpointAction(callbackID, endpointID, action string) error {
	if _, err := p.requireConfig(); err != nil {
		return err
	}
	p.ready.drop(endpointID)
	body, _ := json.Marshal(map[string]string{"id": endpointID})
	resp, err := p.doAPI(callbackID, "POST", "/ai/v1/endpoints/"+action, body)
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nebiusAPIError(resp.StatusCode, resp.Body)
	}
	_, err = decodeNebiusOperation(resp.StatusCode, resp.Body)
	return err
}

func (p *nebiusProvider) remove(callbackID string, _ *Model, deployID string) error {
	if _, err := p.requireConfig(); err != nil {
		return err
	}
	p.ready.drop(deployID)
	resp, err := p.doAPI(callbackID, "DELETE", "/ai/v1/endpoints/"+url.PathEscape(deployID), nil)
	if err != nil {
		return err
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nebiusAPIError(resp.StatusCode, resp.Body)
	}
	_, err = decodeNebiusOperation(resp.StatusCode, resp.Body)
	return err
}

func (p *nebiusProvider) projectInfo(callbackID, projectID string) (tenantID, region string, err error) {
	p.gpuMu.Lock()
	if p.projID == projectID && p.projTenantID != "" {
		tenantID, region = p.projTenantID, p.projRegion
		p.gpuMu.Unlock()
		return tenantID, region, nil
	}
	p.gpuMu.Unlock()

	resp, err := p.doAPI(callbackID, "GET", "/iam/v2/projects/"+url.PathEscape(projectID), nil)
	if err != nil {
		return "", "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", "", nebiusAPIError(resp.StatusCode, resp.Body)
	}
	var proj struct {
		Metadata struct {
			ParentID string `json:"parentId"`
		} `json:"metadata"`
		Spec struct {
			Region string `json:"region"`
		} `json:"spec"`
	}
	if err := json.Unmarshal(resp.Body, &proj); err != nil {
		return "", "", fmt.Errorf("decode Nebius project: %w", err)
	}
	if proj.Metadata.ParentID == "" {
		return "", "", fmt.Errorf("Nebius project %q missing tenant parentId", projectID)
	}

	p.gpuMu.Lock()
	p.projID = projectID
	p.projTenantID = proj.Metadata.ParentID
	p.projRegion = proj.Spec.Region
	p.gpuMu.Unlock()
	return proj.Metadata.ParentID, proj.Spec.Region, nil
}

type nebiusAvailability struct {
	AvailabilityLevel string    `json:"availabilityLevel"`
	Available         flexInt64 `json:"available"`
	DataState         string    `json:"dataState"`
}

func (a *nebiusAvailability) isAvailable() bool {
	if a == nil || a.DataState != "DATA_STATE_FRESH" || a.Available < 1 {
		return false
	}
	switch a.AvailabilityLevel {
	case "AVAILABILITY_LEVEL_HIGH", "AVAILABILITY_LEVEL_MEDIUM", "AVAILABILITY_LEVEL_LOW":
		return true
	default:
		return false
	}
}

func nebiusGPULabel(platform, preset string, gpuCount int, disambiguate bool) string {
	base := nebiusPlatformLabel[platform]
	if base == "" {
		base = strings.TrimPrefix(platform, "gpu-")
	}
	label := fmt.Sprintf("%dx %s", gpuCount, base)
	if disambiguate {
		suffix := strings.TrimPrefix(preset, fmt.Sprintf("%dgpu-", gpuCount))
		label += " (" + suffix + ")"
	}
	return label
}

func (p *nebiusProvider) gpus(callbackID string, _ *Model, fresh bool) ([]gpuOption, error) {
	projectID, err := p.requireConfig()
	if err != nil {
		return nil, err
	}
	if !fresh {
		p.gpuMu.Lock()
		if p.gpuCacheProj == projectID && time.Since(p.gpuCacheTime) < gpuCacheTTL && p.gpuCache != nil {
			cached := p.gpuCache
			p.gpuMu.Unlock()
			return cached, nil
		}
		p.gpuMu.Unlock()
	}

	tenantID, region, err := p.projectInfo(callbackID, projectID)
	if err != nil {
		return nil, err
	}

	type catalogEntry struct {
		platform string
		preset   string
		gpuCount int
		memoryGB int
		usdHour  float64
		avail    bool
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
		resp, err := p.doAPI(callbackID, "GET", "/capacity/v1/resource-advice?"+query.Encode(), nil)
		if err != nil {
			return nil, err
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, nebiusAPIError(resp.StatusCode, resp.Body)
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
		if err := json.Unmarshal(resp.Body, &page); err != nil {
			return nil, fmt.Errorf("decode Nebius resource advice: %w", err)
		}

		for _, item := range page.Items {
			if region != "" && item.Spec.Region != region {
				continue
			}
			ci := item.Spec.ComputeInstance
			if ci == nil || ci.Preset == nil || ci.Platform == "" || ci.Preset.Name == "" || ci.Preset.Resources.GPUCount <= 0 {
				continue
			}
			gpuCount := ci.Preset.Resources.GPUCount
			name := fmt.Sprintf("%dx%s/%s", gpuCount, ci.Platform, ci.Preset.Name)
			avail := item.Status.OnDemand.isAvailable()
			memGB := gpuCount * ci.GPUMemoryGigabytes

			if existing, ok := entries[name]; ok {
				if avail {
					existing.avail = true
				}
				if existing.memoryGB == 0 && memGB > 0 {
					existing.memoryGB = memGB
				}
				continue
			}
			usd := math.Round(nebiusGPUPricePerHour[ci.Platform]*float64(gpuCount)*100) / 100
			entries[name] = &catalogEntry{
				platform: ci.Platform,
				preset:   ci.Preset.Name,
				gpuCount: gpuCount,
				memoryGB: memGB,
				usdHour:  usd,
				avail:    avail,
			}
		}

		if page.NextPageToken == "" || page.NextPageToken == pageToken {
			break
		}
		pageToken = page.NextPageToken
	}

	groupCounts := map[string]int{}
	for _, e := range entries {
		groupKey := fmt.Sprintf("%s:%d", e.platform, e.gpuCount)
		groupCounts[groupKey]++
	}

	out := make([]gpuOption, 0, len(entries))
	for name, e := range entries {
		groupKey := fmt.Sprintf("%s:%d", e.platform, e.gpuCount)
		out = append(out, gpuOption{
			Name:       name,
			Label:      nebiusGPULabel(e.platform, e.preset, e.gpuCount, groupCounts[groupKey] > 1),
			MemoryGB:   e.memoryGB,
			USDPerHour: e.usdHour,
			Available:  e.avail,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].USDPerHour != out[j].USDPerHour {
			return out[i].USDPerHour < out[j].USDPerHour
		}
		return out[i].Name < out[j].Name
	})

	p.gpuMu.Lock()
	p.gpuCache = out
	p.gpuCacheTime = time.Now()
	p.gpuCacheProj = projectID
	p.gpuMu.Unlock()
	return out, nil
}
