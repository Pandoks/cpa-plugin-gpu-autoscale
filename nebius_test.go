package main

import (
	"context"
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func testNebiusRSAKey(t *testing.T) *rsa.PrivateKey {
	t.Helper()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("generate RSA key: %v", err)
	}
	return key
}

func testNebiusCredentialJSON(t *testing.T, key *rsa.PrivateKey, pkcs1 bool, kid, iss, sub string) string {
	t.Helper()
	var pemBytes []byte
	if pkcs1 {
		pemBytes = pem.EncodeToMemory(&pem.Block{
			Type:  "RSA PRIVATE KEY",
			Bytes: x509.MarshalPKCS1PrivateKey(key),
		})
	} else {
		der, err := x509.MarshalPKCS8PrivateKey(key)
		if err != nil {
			t.Fatalf("marshal PKCS8 key: %v", err)
		}
		pemBytes = pem.EncodeToMemory(&pem.Block{
			Type:  "PRIVATE KEY",
			Bytes: der,
		})
	}
	raw, err := json.MarshalIndent(map[string]any{
		"subject-credentials": map[string]string{
			"alg":         "RS256",
			"private-key": string(pemBytes),
			"kid":         kid,
			"iss":         iss,
			"sub":         sub,
		},
	}, "", "  ")
	if err != nil {
		t.Fatalf("marshal credentials: %v", err)
	}
	return string(raw)
}

func restoreConfig(cfg pluginConfig) {
	configMu.Lock()
	configCache = cfg
	configMu.Unlock()
}

func setNebiusTestState(t *testing.T, credential, projectID string) {
	t.Helper()
	origDir, origCredentials := snapshotCredentials()
	origConfig := getConfig()
	t.Cleanup(func() {
		restoreCredentials(origDir, origCredentials)
		restoreConfig(origConfig)
	})
	vals := map[string]string{}
	if credential != "" {
		vals[providerNebius] = credential
	}
	restoreCredentials(t.TempDir(), vals)
	cfg := origConfig
	cfg.NebiusProjectID = projectID
	restoreConfig(cfg)
}

func newTestNebiusProvider(t *testing.T, projectID string, handler http.HandlerFunc) (*nebiusProvider, *httptest.Server) {
	t.Helper()
	key := testNebiusRSAKey(t)
	credential := testNebiusCredentialJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")
	setNebiusTestState(t, credential, projectID)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			if r.Method != "POST" {
				t.Errorf("token exchange method=%s want POST", r.Method)
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			if !strings.HasPrefix(r.Header.Get("Content-Type"), "application/x-www-form-urlencoded") {
				t.Errorf("token exchange Content-Type=%q want application/x-www-form-urlencoded", r.Header.Get("Content-Type"))
				w.WriteHeader(http.StatusUnsupportedMediaType)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"access_token": "tok-test", "expires_in": 3600})
			return
		}
		if r.Header.Get("Authorization") != "Bearer tok-test" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"code":16,"message":"unauthenticated"}`))
			return
		}
		if r.Method == "POST" && r.Header.Get("Content-Type") != "application/json" {
			t.Errorf("Nebius %s %s Content-Type=%q want application/json", r.Method, r.URL.Path, r.Header.Get("Content-Type"))
			w.WriteHeader(http.StatusUnsupportedMediaType)
			return
		}
		handler(w, r)
	}))
	t.Cleanup(server.Close)
	p := &nebiusProvider{baseURL: server.URL, tokenURL: server.URL + "/token", do: testHTTPDo}
	return p, server
}

func TestNebiusValidateCredential(t *testing.T) {
	rsaKey := testNebiusRSAKey(t)
	ecKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	ecDER, _ := x509.MarshalPKCS8PrivateKey(ecKey)
	ecPEM := string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: ecDER}))

	pkcs8DER, _ := x509.MarshalPKCS8PrivateKey(rsaKey)
	pkcs8PEM := string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: pkcs8DER}))

	makeJSON := func(subject map[string]string) string {
		b, _ := json.Marshal(map[string]any{"subject-credentials": subject})
		return string(b)
	}

	p := &nebiusProvider{}
	cases := []struct {
		name    string
		raw     string
		wantErr bool
	}{
		{"valid PKCS8", testNebiusCredentialJSON(t, rsaKey, false, "publickey-1", "serviceaccount-1", "serviceaccount-1"), false},
		{"valid PKCS1", testNebiusCredentialJSON(t, rsaKey, true, "publickey-1", "serviceaccount-1", "serviceaccount-1"), false},
		{"valid omitted alg", makeJSON(map[string]string{"private-key": pkcs8PEM, "kid": "k1", "iss": "sa1", "sub": "sa1"}), false},
		{"empty", "   ", true},
		{"not json", "not-json", true},
		{"missing subject-credentials", `{"other":{}}`, true},
		{"wrong alg", makeJSON(map[string]string{"alg": "ES256", "private-key": pkcs8PEM, "kid": "k1", "iss": "sa1", "sub": "sa1"}), true},
		{"missing kid", makeJSON(map[string]string{"alg": "RS256", "private-key": pkcs8PEM, "iss": "sa1", "sub": "sa1"}), true},
		{"missing iss", makeJSON(map[string]string{"alg": "RS256", "private-key": pkcs8PEM, "kid": "k1", "sub": "sa1"}), true},
		{"missing sub", makeJSON(map[string]string{"alg": "RS256", "private-key": pkcs8PEM, "kid": "k1", "iss": "sa1"}), true},
		{"not PEM", makeJSON(map[string]string{"alg": "RS256", "private-key": "raw-bytes", "kid": "k1", "iss": "sa1", "sub": "sa1"}), true},
		{"non-RSA ECDSA key", makeJSON(map[string]string{"alg": "RS256", "private-key": ecPEM, "kid": "k1", "iss": "sa1", "sub": "sa1"}), true},
		{"corrupt PEM DER", makeJSON(map[string]string{"alg": "RS256", "private-key": "-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n", "kid": "k1", "iss": "sa1", "sub": "sa1"}), true},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			err := p.validateCredential(testCase.raw)
			if (err != nil) != testCase.wantErr {
				t.Errorf("validateCredential() err=%v wantErr=%v", err, testCase.wantErr)
			}
		})
	}
}

func TestNebiusMissingConfigMakesNoHTTP(t *testing.T) {
	key := testNebiusRSAKey(t)
	validCredential := testNebiusCredentialJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")

	var hits atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	p := &nebiusProvider{baseURL: server.URL, tokenURL: server.URL + "/token", do: testHTTPDo}
	modelByID := &Model{ID: "m1", Provider: providerNebius, HFRepo: "O/M", DiskGB: 100, DeployID: "aiendpoint-1", DeployName: "m1-a"}
	modelByName := &Model{ID: "m1", Provider: providerNebius, HFRepo: "O/M", DiskGB: 100, DeployName: "m1-a"}
	dep := &deployment{ID: "aiendpoint-1"}

	cases := []struct {
		name       string
		credential string
		projectID  string
		wantErr    string
		allOps     bool
	}{
		{"missing credential and project", "", "", "Nebius API key not configured", true},
		{"missing credential with project", "", "project-e001", "Nebius API key not configured", true},
		{"missing project with credential", validCredential, "", "Nebius project id not configured", false},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			setNebiusTestState(t, testCase.credential, testCase.projectID)
			before := hits.Load()

			ops := []struct {
				op  string
				err error
			}{
				{"status by name", func() error { _, err := p.status("", []*Model{modelByName}); return err }()},
				{"create", func() error { _, err := p.create("", modelByName, "1xgpu-b300-sxm/1gpu-24vcpu-346gb"); return err }()},
				{"gpus", func() error { _, err := p.gpus("", nil, true); return err }()},
			}
			if testCase.allOps {
				ops = append(ops,
					struct {
						op  string
						err error
					}{"status by id", func() error { _, err := p.status("", []*Model{modelByID}); return err }()},
					struct {
						op  string
						err error
					}{"start", p.start("", modelByID, dep)},
					struct {
						op  string
						err error
					}{"stop", p.stop("", modelByID, dep)},
					struct {
						op  string
						err error
					}{"remove", p.remove("", modelByID, "aiendpoint-1")},
				)
			}
			for _, item := range ops {
				if item.err == nil || item.err.Error() != testCase.wantErr {
					t.Errorf("%s err=%v want %q", item.op, item.err, testCase.wantErr)
				}
			}
			if got := hits.Load() - before; got != 0 {
				t.Errorf("made %d HTTP calls, want 0", got)
			}
		})
	}
}

func TestNebiusTokenExchangeReuseAndRefresh(t *testing.T) {
	key := testNebiusRSAKey(t)
	credential := testNebiusCredentialJSON(t, key, true, "publickey-abc", "serviceaccount-xyz", "serviceaccount-xyz")
	setNebiusTestState(t, credential, "project-e001")

	var (
		mu             sync.Mutex
		tokenCalls     int
		apiCalls       int
		activeToken    string
		rejectAllToken bool
		lastForm       url.Values
		lastJWT        string
	)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/oauth2/token/exchange":
			if r.Method != "POST" {
				t.Errorf("token exchange method=%s want POST", r.Method)
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			body, _ := io.ReadAll(r.Body)
			if contentType := r.Header.Get("Content-Type"); !strings.HasPrefix(contentType, "application/x-www-form-urlencoded") {
				t.Errorf("token Content-Type=%q want application/x-www-form-urlencoded", contentType)
				w.WriteHeader(http.StatusUnsupportedMediaType)
				return
			}
			form, err := url.ParseQuery(string(body))
			if err != nil {
				t.Errorf("parse form: %v", err)
			}
			mu.Lock()
			tokenCalls++
			activeToken = "iam-tok-" + strconv.Itoa(tokenCalls)
			token := activeToken
			lastForm = form
			lastJWT = form.Get("subject_token")
			mu.Unlock()

			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":      token,
				"issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
				"token_type":        "Bearer",
				"expires_in":        43200,
			})

		case "/ai/v1/endpoints/ep-1":
			if r.Method != "GET" {
				t.Errorf("get endpoint method=%s want GET", r.Method)
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			mu.Lock()
			apiCalls++
			wantAuth := "Bearer " + activeToken
			rejectAll := rejectAllToken
			mu.Unlock()

			if rejectAll || r.Header.Get("Authorization") != wantAuth {
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"code":16,"message":"token expired"}`))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"metadata": map[string]any{"id": "ep-1", "name": "m1-a"},
				"status":   map[string]any{"state": "STOPPED"},
			})

		default:
			t.Errorf("unexpected Nebius token/status request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	}))
	defer server.Close()

	p := &nebiusProvider{baseURL: server.URL, tokenURL: server.URL + "/oauth2/token/exchange", do: testHTTPDo}
	m := &Model{ID: "m1", DeployID: "ep-1"}

	t.Run("initial exchange verifies RS256 JWT and caches token", func(t *testing.T) {
		if _, err := p.status("", []*Model{m}); err != nil {
			t.Fatalf("first status: %v", err)
		}

		mu.Lock()
		form := lastForm
		jwtStr := lastJWT
		tokenCount := tokenCalls
		mu.Unlock()

		if tokenCount != 1 {
			t.Fatalf("tokenCalls=%d want 1", tokenCount)
		}
		if form.Get("grant_type") != "urn:ietf:params:oauth:grant-type:token-exchange" ||
			form.Get("requested_token_type") != "urn:ietf:params:oauth:token-type:access_token" ||
			form.Get("subject_token_type") != "urn:ietf:params:oauth:token-type:jwt" {
			t.Fatalf("unexpected token-exchange form: %v", form)
		}

		parts := strings.Split(jwtStr, ".")
		if len(parts) != 3 {
			t.Fatalf("JWT parts=%d want 3", len(parts))
		}
		headerBytes, err := base64.RawURLEncoding.DecodeString(parts[0])
		if err != nil {
			t.Fatalf("decode JWT header: %v", err)
		}
		payloadBytes, err := base64.RawURLEncoding.DecodeString(parts[1])
		if err != nil {
			t.Fatalf("decode JWT payload: %v", err)
		}
		signatureBytes, err := base64.RawURLEncoding.DecodeString(parts[2])
		if err != nil {
			t.Fatalf("decode JWT signature: %v", err)
		}
		digest := sha256.Sum256([]byte(parts[0] + "." + parts[1]))
		if err := rsa.VerifyPKCS1v15(&key.PublicKey, crypto.SHA256, digest[:], signatureBytes); err != nil {
			t.Fatalf("RS256 signature did not verify: %v", err)
		}
		var header map[string]any
		_ = json.Unmarshal(headerBytes, &header)
		if header["alg"] != "RS256" || header["typ"] != "JWT" || header["kid"] != "publickey-abc" {
			t.Errorf("JWT header=%v", header)
		}
		var claims map[string]any
		_ = json.Unmarshal(payloadBytes, &claims)
		if claims["iss"] != "serviceaccount-xyz" || claims["sub"] != "serviceaccount-xyz" {
			t.Errorf("JWT claims=%v", claims)
		}
		if _, hasAud := claims["aud"]; hasAud {
			t.Errorf("JWT claims unexpectedly included aud: %v", claims["aud"])
		}
		iat, _ := claims["iat"].(float64)
		exp, _ := claims["exp"].(float64)
		if ttl := exp - iat; ttl < 60 || ttl > 600 {
			t.Errorf("JWT exp-iat=%v want short expiry (60..600s)", ttl)
		}
	})

	t.Run("reuses cached token", func(t *testing.T) {
		if _, err := p.status("", []*Model{m}); err != nil {
			t.Fatalf("second status: %v", err)
		}
		mu.Lock()
		tokenCount := tokenCalls
		mu.Unlock()
		if tokenCount != 1 {
			t.Errorf("cached token not reused: tokenCalls=%d want 1", tokenCount)
		}
	})

	t.Run("proactively refreshes before expiry", func(t *testing.T) {
		p.tokenMu.Lock()
		p.tokenRefreshAt = time.Now().Add(-time.Second)
		p.tokenMu.Unlock()
		if _, err := p.status("", []*Model{m}); err != nil {
			t.Fatalf("status after proactive refresh: %v", err)
		}
		mu.Lock()
		tokenCount := tokenCalls
		mu.Unlock()
		if tokenCount != 2 {
			t.Errorf("proactive refresh: tokenCalls=%d want 2", tokenCount)
		}
	})

	t.Run("refreshes once on 401 and retries", func(t *testing.T) {
		mu.Lock()
		activeToken = "revoked"
		apiBefore := apiCalls
		mu.Unlock()
		if _, err := p.status("", []*Model{m}); err != nil {
			t.Fatalf("status after 401 refresh: %v", err)
		}
		mu.Lock()
		tokenCount := tokenCalls
		apiCount := apiCalls - apiBefore
		mu.Unlock()
		if tokenCount != 3 || apiCount != 2 {
			t.Errorf("after 401 refresh: tokenCalls=%d want 3, apiCallsDelta=%d want 2", tokenCount, apiCount)
		}
	})

	t.Run("persistent 401 retries only once", func(t *testing.T) {
		mu.Lock()
		rejectAllToken = true
		apiBefore := apiCalls
		mu.Unlock()
		_, err := p.status("", []*Model{m})
		if err == nil || !strings.HasPrefix(err.Error(), "nebius 401: ") {
			t.Fatalf("persistent 401 err=%v want nebius 401", err)
		}
		mu.Lock()
		tokenCount := tokenCalls
		apiCount := apiCalls - apiBefore
		rejectAllToken = false
		mu.Unlock()
		if tokenCount != 4 || apiCount != 2 {
			t.Errorf("persistent 401 should retry once: tokenCalls=%d want 4, apiCallsDelta=%d want 2", tokenCount, apiCount)
		}
	})

	t.Run("resetCache forces fresh token exchange", func(t *testing.T) {
		p.resetCache()
		if _, err := p.status("", []*Model{m}); err != nil {
			t.Fatalf("status after resetCache: %v", err)
		}
		mu.Lock()
		tokenCount := tokenCalls
		mu.Unlock()
		if tokenCount != 5 {
			t.Errorf("after resetCache: tokenCalls=%d want 5", tokenCount)
		}
	})
}

func TestNebiusCreate(t *testing.T) {
	allowedTopKeys := map[string]bool{"metadata": true, "spec": true}
	allowedMetadataKeys := map[string]bool{"parentId": true, "name": true, "labels": true}
	allowedSpecKeys := map[string]bool{
		"image": true, "containerCommand": true, "args": true, "ports": true,
		"platform": true, "preset": true, "disk": true, "shmSizeBytes": true,
		"preemptible": true, "pricingModel": true, "publicIp": true,
		"environmentVariables": true, "authToken": true, "volumes": true,
	}
	allowedDiskKeys := map[string]bool{"type": true, "sizeBytes": true}
	allowedPortKeys := map[string]bool{"containerPort": true, "hostPort": true, "protocol": true}
	allowedVolumeKeys := map[string]bool{"source": true, "containerPath": true, "mode": true, "sourcePath": true, "s3Config": true}
	allowedEnvKeys := map[string]bool{"name": true, "value": true}
	allowedPricingKeys := map[string]bool{"onDemand": true, "followsSpotPrice": true, "spotPricingPolicy": true}

	validateNebiusCreateBody := func(body map[string]any) string {
		for k := range body {
			if !allowedTopKeys[k] {
				return "unknown top-level field " + k
			}
		}
		metadata, ok := body["metadata"].(map[string]any)
		if !ok {
			return "missing metadata"
		}
		for k := range metadata {
			if !allowedMetadataKeys[k] {
				return "unknown metadata field " + k
			}
		}
		if parentID, _ := metadata["parentId"].(string); parentID == "" {
			return "missing metadata.parentId"
		}
		spec, ok := body["spec"].(map[string]any)
		if !ok {
			return "missing spec"
		}
		for k := range spec {
			if !allowedSpecKeys[k] {
				return "unknown spec field " + k
			}
		}
		if image, _ := spec["image"].(string); image == "" {
			return "missing spec.image"
		}
		disk, ok := spec["disk"].(map[string]any)
		if !ok {
			return "missing spec.disk"
		}
		for k := range disk {
			if !allowedDiskKeys[k] {
				return "unknown spec.disk field " + k
			}
		}
		if diskType, _ := disk["type"].(string); diskType == "" {
			return "missing spec.disk.type"
		}
		if rawPorts, ok := spec["ports"]; ok {
			ports, ok := rawPorts.([]any)
			if !ok {
				return "invalid spec.ports"
			}
			for _, item := range ports {
				port, ok := item.(map[string]any)
				if !ok {
					return "invalid spec.ports entry"
				}
				for k := range port {
					if !allowedPortKeys[k] {
						return "unknown spec.ports field " + k
					}
				}
				if protocol, _ := port["protocol"].(string); protocol == "" {
					return "missing spec.ports.protocol"
				}
			}
		}
		if rawVolumes, ok := spec["volumes"]; ok {
			volumes, ok := rawVolumes.([]any)
			if !ok {
				return "invalid spec.volumes"
			}
			for _, item := range volumes {
				volume, ok := item.(map[string]any)
				if !ok {
					return "invalid spec.volumes entry"
				}
				for k := range volume {
					if !allowedVolumeKeys[k] {
						return "unknown spec.volumes field " + k
					}
				}
				if mode, _ := volume["mode"].(string); mode == "" {
					return "missing spec.volumes.mode"
				}
			}
		}
		if rawEnvs, ok := spec["environmentVariables"]; ok {
			envs, ok := rawEnvs.([]any)
			if !ok {
				return "invalid spec.environmentVariables"
			}
			for _, item := range envs {
				envEntry, ok := item.(map[string]any)
				if !ok {
					return "invalid spec.environmentVariables entry"
				}
				for k := range envEntry {
					if !allowedEnvKeys[k] {
						return "unknown spec.environmentVariables field " + k
					}
				}
				if name, _ := envEntry["name"].(string); name == "" {
					return "missing spec.environmentVariables.name"
				}
			}
		}
		if rawPricing, ok := spec["pricingModel"]; ok {
			pricing, ok := rawPricing.(map[string]any)
			if !ok {
				return "invalid spec.pricingModel"
			}
			for k := range pricing {
				if !allowedPricingKeys[k] {
					return "unknown spec.pricingModel field " + k
				}
			}
		}
		return ""
	}

	var (
		mu                sync.Mutex
		lastBody          map[string]any
		operationResponse map[string]any
	)
	p, _ := newTestNebiusProvider(t, "project-e00create", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.URL.Path != "/ai/v1/endpoints" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		var decoded map[string]any
		if err := json.NewDecoder(r.Body).Decode(&decoded); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if msg := validateNebiusCreateBody(decoded); msg != "" {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"code":3,"message":"` + msg + `"}`))
			return
		}
		mu.Lock()
		lastBody = decoded
		resp := operationResponse
		mu.Unlock()
		_ = json.NewEncoder(w).Encode(resp)
	})

	cases := []struct {
		name           string
		model          *Model
		gpu            string
		wantImage      string
		wantCmd        string
		wantArgsSubstr []string
		wantPlatform   string
		wantPreset     string
		wantDiskBytes  string
		wantShmBytes   string
		wantVolume     string
	}{
		{
			name: "vllm without volume",
			model: &Model{
				ID:               "glm-vllm",
				Provider:         providerNebius,
				Runtime:          runtimeVLLM,
				HFRepo:           "Org/Model",
				Context:          65536,
				MaxBatchSize:     32,
				DiskGB:           350,
				EnableThinking:   true,
				GenerationConfig: map[string]any{"presence_penalty": 1.5},
				DeployName:       "glm-vllm-abc",
				EndpointKey:      "ep-secret-vllm",
			},
			gpu:       "1xgpu-b300-sxm/1gpu-24vcpu-346gb",
			wantImage: "vllm/vllm-openai:v0.34.0",
			wantCmd:   "vllm serve",
			wantArgsSubstr: []string{
				"Org/Model",
				"--tensor-parallel-size 1",
				"--max-model-len 65536",
				`--default-chat-template-kwargs '{"enable_thinking":true}'`,
				`--override-generation-config '{"presence_penalty":1.5}'`,
				"--port 8000",
				"--served-model-name glm-vllm",
			},
			wantPlatform:  "gpu-b300-sxm",
			wantPreset:    "1gpu-24vcpu-346gb",
			wantDiskBytes: "375809638400",
			wantShmBytes:  "17179869184",
		},
		{
			name: "sglang with shared filesystem volume",
			model: &Model{
				ID:              "red-snow",
				Provider:        providerNebius,
				Runtime:         runtimeSGLang,
				Image:           "lmsysorg/sglang:v0.5.20-cu130",
				HFRepo:          "Pandoks/RED-SNOW",
				Context:         1048576,
				MaxBatchSize:    16,
				Quantization:    "modelopt_fp4",
				ToolParser:      "glm47",
				ReasoningParser: "glm45",
				EnableThinking:  true,
				ExtraArgs:       []string{"--disable-cuda-graph"},
				DiskGB:          100,
				Volume:          "computefilesystem-e00fs1",
				DeployName:      "red-snow-xyz",
				EndpointKey:     "ep-secret-sglang",
			},
			gpu:       "8xgpu-rtx6000/8gpu-192vcpu-1744gb",
			wantImage: "lmsysorg/sglang:v0.5.20-cu130",
			wantCmd:   "python3 -m sglang.launch_server",
			wantArgsSubstr: []string{
				"--model-path Pandoks/RED-SNOW",
				"--tp-size 8",
				"--context-length 1048576",
				"--quantization modelopt_fp4",
				"--tool-call-parser glm47",
				"--reasoning-parser glm45",
				`--default-chat-template-kwargs '{"enable_thinking":true}'`,
				"--served-model-name red-snow",
				"--disable-cuda-graph",
			},
			wantPlatform:  "gpu-rtx6000",
			wantPreset:    "8gpu-192vcpu-1744gb",
			wantDiskBytes: "107374182400",
			wantShmBytes:  "34359738368",
			wantVolume:    "computefilesystem-e00fs1",
		},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			mu.Lock()
			operationResponse = map[string]any{"resourceId": "aiendpoint-" + testCase.model.ID}
			mu.Unlock()

			dep, err := p.create("", testCase.model, testCase.gpu)
			if err != nil {
				t.Fatalf("create: %v", err)
			}
			if dep.ID != "aiendpoint-"+testCase.model.ID || dep.Name != testCase.model.DeployName || dep.Status != "deploying" || dep.GPU != testCase.gpu {
				t.Fatalf("created dep=%+v", dep)
			}

			mu.Lock()
			body := lastBody
			mu.Unlock()

			metadata, _ := body["metadata"].(map[string]any)
			if metadata["parentId"] != "project-e00create" || metadata["name"] != testCase.model.DeployName {
				t.Errorf("metadata=%v", metadata)
			}
			if labels, _ := metadata["labels"].(map[string]any); labels["managed-by"] != "gpu-autoscale" {
				t.Errorf("metadata.labels=%v want managed-by=gpu-autoscale", metadata["labels"])
			}
			spec, _ := body["spec"].(map[string]any)
			if spec["image"] != testCase.wantImage || spec["containerCommand"] != testCase.wantCmd {
				t.Errorf("image=%v cmd=%v", spec["image"], spec["containerCommand"])
			}
			argsStr, _ := spec["args"].(string)
			for _, substring := range testCase.wantArgsSubstr {
				if !strings.Contains(argsStr, substring) {
					t.Errorf("args missing %q:\n%s", substring, argsStr)
				}
			}
			if strings.Contains(argsStr, "--api-key") || strings.Contains(argsStr, testCase.model.EndpointKey) {
				t.Errorf("Nebius args must not include --api-key or endpoint key: %s", argsStr)
			}
			if spec["authToken"] != testCase.model.EndpointKey {
				t.Errorf("authToken=%v want %q", spec["authToken"], testCase.model.EndpointKey)
			}
			if spec["platform"] != testCase.wantPlatform || spec["preset"] != testCase.wantPreset {
				t.Errorf("hardware platform=%v preset=%v", spec["platform"], spec["preset"])
			}
			disk, _ := spec["disk"].(map[string]any)
			if disk["type"] != "NETWORK_SSD" || disk["sizeBytes"] != testCase.wantDiskBytes {
				t.Errorf("disk=%v want NETWORK_SSD / %s", disk, testCase.wantDiskBytes)
			}
			if spec["shmSizeBytes"] != testCase.wantShmBytes || spec["publicIp"] != false || spec["preemptible"] != false {
				t.Errorf("shm=%v publicIp=%v preemptible=%v", spec["shmSizeBytes"], spec["publicIp"], spec["preemptible"])
			}
			pricingModel, ok := spec["pricingModel"].(map[string]any)
			if !ok || len(pricingModel) != 1 {
				t.Fatalf("pricingModel=%v want {onDemand:{}}", spec["pricingModel"])
			}
			if onDemand, ok := pricingModel["onDemand"].(map[string]any); !ok || len(onDemand) != 0 {
				t.Errorf("pricingModel.onDemand=%v want empty object", pricingModel["onDemand"])
			}
			ports, _ := spec["ports"].([]any)
			if len(ports) != 1 {
				t.Fatalf("ports=%v want 1 port", ports)
			}
			port, _ := ports[0].(map[string]any)
			if port["containerPort"] != float64(8000) || port["protocol"] != "HTTP" {
				t.Errorf("port=%v", port)
			}

			envs, hasEnvs := spec["environmentVariables"].([]any)
			volumes, hasVolumes := spec["volumes"].([]any)
			if testCase.wantVolume == "" {
				if hasEnvs || len(envs) != 0 {
					t.Errorf("unexpected environmentVariables without volume: %v", spec["environmentVariables"])
				}
				if hasVolumes || len(volumes) > 0 {
					t.Errorf("unexpected volumes when model has no volume: %v", spec["volumes"])
				}
			} else {
				if len(envs) != 1 {
					t.Fatalf("envs=%v want 1", envs)
				}
				envEntry, _ := envs[0].(map[string]any)
				if envEntry["name"] != "HF_HOME" || envEntry["value"] != "/hf-cache/huggingface" {
					t.Errorf("envEntry=%v", envEntry)
				}
				if len(volumes) != 1 {
					t.Fatalf("volumes=%v want 1 mount", volumes)
				}
				volume, _ := volumes[0].(map[string]any)
				if volume["source"] != testCase.wantVolume || volume["containerPath"] != "/hf-cache" || volume["mode"] != "READ_WRITE" {
					t.Errorf("volume=%v", volume)
				}
			}
		})
	}

	t.Run("invalid GPU format and failed create operation", func(t *testing.T) {
		if _, err := p.create("", &Model{ID: "bad", DiskGB: 100, DeployName: "bad-1"}, "1xB300"); err == nil {
			t.Error("expected error for GPU missing platform/preset")
		}

		mu.Lock()
		operationResponse = map[string]any{
			"status": map[string]any{
				"code":    8,
				"message": "quota exceeded",
				"details": []map[string]any{
					{
						"code": "QuotaFailure",
						"quotaFailure": map[string]any{
							"violations": []map[string]any{
								{"quota": "compute.instance.gpu.b300", "limit": "0", "requested": "1", "region": "us-north1"},
							},
						},
					},
				},
			},
		}
		mu.Unlock()
		_, err := p.create("", &Model{ID: "qfail", HFRepo: "O/M", DiskGB: 100, DeployName: "qfail-1"}, "1xgpu-b300-sxm/1gpu-24vcpu-346gb")
		if err == nil || !strings.Contains(err.Error(), "compute.instance.gpu.b300") {
			t.Errorf("failed operation err=%v want quota violation detail", err)
		}
	})
}

func TestNebiusStatusAndReadiness(t *testing.T) {
	var readyCode atomic.Int32
	var readyHits atomic.Int32
	readyServer := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		readyHits.Add(1)
		if r.Method != "GET" {
			t.Errorf("readiness probe method=%s want GET", r.Method)
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		if r.URL.Path != "/v1/models" || r.Header.Get("Authorization") != "Bearer ep-key-1" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.WriteHeader(int(readyCode.Load()))
	}))
	defer readyServer.Close()

	plainHTTPServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("probed plain HTTP endpoint %s %s", r.Method, r.URL.String())
		w.WriteHeader(http.StatusOK)
	}))
	defer plainHTTPServer.Close()

	var (
		mu           sync.Mutex
		endpoints    = map[string]map[string]any{}
		byName       = map[string]map[string]any{}
		endpointGets int
	)

	p, _ := newTestNebiusProvider(t, "project-e00stat", func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints/stop":
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body) != 1 {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			id, _ := body["id"].(string)
			if id == "" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": id})
		case r.Method == "DELETE" && strings.HasPrefix(r.URL.Path, "/ai/v1/endpoints/"):
			id := strings.TrimPrefix(r.URL.Path, "/ai/v1/endpoints/")
			_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": id})
		case r.Method == "GET" && r.URL.Path == "/ai/v1/endpoints/get-by-name":
			if r.URL.Query().Get("parentId") != "project-e00stat" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			mu.Lock()
			endpoint, ok := byName[r.URL.Query().Get("name")]
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			_ = json.NewEncoder(w).Encode(endpoint)
		case r.Method == "GET" && strings.HasPrefix(r.URL.Path, "/ai/v1/endpoints/"):
			id := strings.TrimPrefix(r.URL.Path, "/ai/v1/endpoints/")
			mu.Lock()
			endpointGets++
			endpoint, ok := endpoints[id]
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			_ = json.NewEncoder(w).Encode(endpoint)
		default:
			t.Errorf("unexpected Nebius status request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	})
	p.do = func(ctx context.Context, cb, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
		if strings.HasPrefix(rawURL, readyServer.URL) {
			return testClientHTTPDo(readyServer.Client(), ctx, method, rawURL, headers, body)
		}
		return testHTTPDo(ctx, cb, method, rawURL, headers, body)
	}

	cases := []struct {
		name           string
		state          string
		publicURLs     []string
		readyStatus    int32
		stateDetails   map[string]any
		wantNil        bool
		wantStatus     string
		wantEndpoint   string
		wantFailSubstr string
	}{
		{
			name:         "RUNNING ready picks https URL over http",
			state:        "RUNNING",
			publicURLs:   []string{plainHTTPServer.URL, readyServer.URL + "/"},
			readyStatus:  http.StatusOK,
			wantStatus:   "running",
			wantEndpoint: readyServer.URL,
		},
		{
			name:         "RUNNING not ready returns initializing",
			state:        "RUNNING",
			publicURLs:   []string{readyServer.URL},
			readyStatus:  http.StatusServiceUnavailable,
			wantStatus:   "initializing",
			wantEndpoint: readyServer.URL,
		},
		{
			name:        "RUNNING without https URL returns initializing",
			state:       "RUNNING",
			publicURLs:  []string{plainHTTPServer.URL},
			readyStatus: http.StatusOK,
			wantStatus:  "initializing",
		},
		{name: "PROVISIONING", state: "PROVISIONING", wantStatus: "deploying"},
		{name: "STARTING", state: "STARTING", wantStatus: "deploying"},
		{name: "IMAGE_PULLING", state: "IMAGE_PULLING", wantStatus: "downloading"},
		{name: "STOPPED", state: "STOPPED", wantStatus: "stopped"},
		{name: "STOPPING", state: "STOPPING", wantStatus: "stopping"},
		{
			name:  "ERROR with stateDetails",
			state: "ERROR",
			stateDetails: map[string]any{
				"code":    "NotEnoughResources",
				"message": "no B300 in us-north1",
				"serviceError": map[string]any{
					"code": "QuotaFailure",
					"quotaFailure": map[string]any{
						"violations": []map[string]any{
							{"quota": "compute.instance.gpu.b300", "limit": "0", "requested": "1"},
						},
					},
				},
			},
			wantStatus:     "failed",
			wantFailSubstr: "compute.instance.gpu.b300",
		},
		{name: "DELETING omitted", state: "DELETING", wantNil: true},
	}

	for i, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			endpointID := "ep-case-" + string(rune('a'+i))
			p.ready.reset()
			readyCode.Store(testCase.readyStatus)

			statusObj := map[string]any{
				"state":           testCase.state,
				"publicEndpoints": testCase.publicURLs,
			}
			if testCase.stateDetails != nil {
				statusObj["stateDetails"] = testCase.stateDetails
			}
			mu.Lock()
			endpoints[endpointID] = map[string]any{
				"metadata": map[string]any{
					"id":        endpointID,
					"name":      "m-" + endpointID,
					"updatedAt": "2026-11-30T12:00:00Z",
				},
				"spec": map[string]any{
					"platform": "gpu-b300-sxm",
					"preset":   "1gpu-24vcpu-346gb",
				},
				"status": statusObj,
			}
			mu.Unlock()

			deps, err := p.status("", []*Model{{ID: "m1", DeployID: endpointID, EndpointKey: "ep-key-1"}})
			if err != nil {
				t.Fatalf("status: %v", err)
			}
			dep := deps["m1"]
			if testCase.wantNil {
				if dep != nil {
					t.Fatalf("got dep=%+v want nil", dep)
				}
				return
			}
			if dep == nil {
				t.Fatalf("got nil dep want status=%s", testCase.wantStatus)
			}
			if dep.Status != testCase.wantStatus {
				t.Errorf("status=%q want %q", dep.Status, testCase.wantStatus)
			}
			if dep.Endpoint != testCase.wantEndpoint {
				t.Errorf("endpoint=%q want %q", dep.Endpoint, testCase.wantEndpoint)
			}
			if dep.GPU != "1xgpu-b300-sxm/1gpu-24vcpu-346gb" {
				t.Errorf("gpu=%q want 1xgpu-b300-sxm/1gpu-24vcpu-346gb", dep.GPU)
			}
			if dep.UpdatedAt != time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC).Unix() {
				t.Errorf("updatedAt=%d", dep.UpdatedAt)
			}
			if testCase.wantFailSubstr != "" && !strings.Contains(dep.FailReason, testCase.wantFailSubstr) {
				t.Errorf("failReason=%q want substring %q", dep.FailReason, testCase.wantFailSubstr)
			}
		})
	}

	t.Run("name lookup, 404 gone, and unprovisioned skipped", func(t *testing.T) {
		mu.Lock()
		byName["m-orphan-1"] = map[string]any{
			"metadata": map[string]any{"id": "ep-found-by-name", "name": "m-orphan-1"},
			"status":   map[string]any{"state": "PROVISIONING"},
		}
		mu.Unlock()
		deps, err := p.status("", []*Model{
			{ID: "by-name", DeployName: "m-orphan-1"},
			{ID: "gone-id", DeployID: "ep-does-not-exist"},
			{ID: "gone-name", DeployName: "no-such-name"},
			{ID: "unprovisioned"},
		})
		if err != nil {
			t.Fatalf("mixed status: %v", err)
		}
		if deps["by-name"] == nil || deps["by-name"].ID != "ep-found-by-name" || deps["by-name"].Status != "deploying" {
			t.Errorf("by-name dep=%+v", deps["by-name"])
		}
		if deps["gone-id"] != nil || deps["gone-name"] != nil || deps["unprovisioned"] != nil {
			t.Errorf("gone/unprovisioned should be absent: %+v", deps)
		}
		if readyHits.Load() == 0 {
			t.Error("expected readiness probe to have been invoked")
		}
	})

	t.Run("readiness cache skips endpoint GET once endpoint is recorded, caches failed probes, and stop/remove invalidate it", func(t *testing.T) {
		p.ready.reset()
		readyCode.Store(http.StatusOK)
		mu.Lock()
		endpoints["ep-cache"] = map[string]any{
			"metadata": map[string]any{"id": "ep-cache", "name": "m-cache"},
			"status":   map[string]any{"state": "RUNNING", "publicEndpoints": []string{readyServer.URL}},
		}
		endpointGets = 0
		mu.Unlock()
		hitsBefore := readyHits.Load()

		withoutURL := &Model{ID: "m-cache", DeployID: "ep-cache", DeployName: "m-cache", EndpointKey: "ep-key-1"}
		if deps, err := p.status("", []*Model{withoutURL}); err != nil || deps["m-cache"].Status != "running" || deps["m-cache"].Endpoint != readyServer.URL {
			t.Fatalf("first ready status=(%+v,%v) want running with endpoint", deps["m-cache"], err)
		}
		if deps, err := p.status("", []*Model{withoutURL}); err != nil || deps["m-cache"].Status != "running" {
			t.Fatalf("second status without recorded endpoint=(%+v,%v) want running", deps["m-cache"], err)
		}
		mu.Lock()
		getsWithoutURL := endpointGets
		mu.Unlock()
		if getsWithoutURL != 2 {
			t.Errorf("endpointGets without recorded Endpoint=%d want 2 (must still fetch URL)", getsWithoutURL)
		}
		if got := readyHits.Load() - hitsBefore; got != 1 {
			t.Errorf("readiness probe hits=%d want 1 (cached)", got)
		}

		withURL := &Model{ID: "m-cache", DeployID: "ep-cache", DeployName: "m-cache", Endpoint: readyServer.URL, EndpointKey: "ep-key-1"}
		for i := 0; i < 5; i++ {
			deps, err := p.status("", []*Model{withURL})
			if err != nil || deps["m-cache"] == nil || deps["m-cache"].Status != "running" || deps["m-cache"].Endpoint != readyServer.URL {
				t.Fatalf("cached status %d=(%+v,%v) want running with endpoint", i, deps["m-cache"], err)
			}
		}
		mu.Lock()
		getsWithURL := endpointGets
		mu.Unlock()
		if getsWithURL != 2 {
			t.Errorf("endpointGets with recorded Endpoint=%d want 2 (cached readiness must skip GET)", getsWithURL)
		}
		if got := readyHits.Load() - hitsBefore; got != 1 {
			t.Errorf("readiness probe hits after cached calls=%d want 1", got)
		}

		readyCode.Store(http.StatusServiceUnavailable)
		if err := p.stop("", withURL, &deployment{ID: "ep-cache"}); err != nil {
			t.Fatalf("stop: %v", err)
		}
		if deps, err := p.status("", []*Model{withURL}); err != nil || deps["m-cache"].Status != "initializing" {
			t.Fatalf("status after stop dropped readiness cache=(%+v,%v) want initializing", deps["m-cache"], err)
		}
		if deps, err := p.status("", []*Model{withURL}); err != nil || deps["m-cache"].Status != "initializing" {
			t.Fatalf("second failed-probe status=(%+v,%v) want initializing", deps["m-cache"], err)
		}
		if got := readyHits.Load() - hitsBefore; got != 2 {
			t.Errorf("probe hits after failed probe cached=%d want 2", got)
		}

		p.ready.reset()
		readyCode.Store(http.StatusOK)
		if deps, err := p.status("", []*Model{withURL}); err != nil || deps["m-cache"].Status != "running" {
			t.Fatalf("re-prime status=(%+v,%v) want running", deps["m-cache"], err)
		}
		readyCode.Store(http.StatusServiceUnavailable)
		if err := p.remove("", withURL, "ep-cache"); err != nil {
			t.Fatalf("remove: %v", err)
		}
		if deps, err := p.status("", []*Model{withURL}); err != nil || deps["m-cache"].Status != "initializing" {
			t.Fatalf("status after remove dropped readiness cache=(%+v,%v) want initializing", deps["m-cache"], err)
		}
	})
}

func TestNebiusStartStopRemove(t *testing.T) {
	var (
		mu       sync.Mutex
		recorded []string
		bodies   []map[string]any
	)
	p, _ := newTestNebiusProvider(t, "project-e00act", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		recorded = append(recorded, r.Method+" "+r.URL.Path)
		mu.Unlock()

		switch {
		case r.Method == "POST" && (r.URL.Path == "/ai/v1/endpoints/start" || r.URL.Path == "/ai/v1/endpoints/stop"):
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body) != 1 {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"code":3,"message":"expected single-key {id} body"}`))
				return
			}
			id, _ := body["id"].(string)
			if id == "" {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"code":3,"message":"missing id"}`))
				return
			}
			mu.Lock()
			bodies = append(bodies, body)
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": id})
		case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/aiendpoint-1":
			_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "aiendpoint-1"})
		case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/aiendpoint-gone":
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"code":5,"message":"not found"}`))
		default:
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte("unexpected"))
		}
	})

	m := &Model{ID: "m1"}
	if err := p.start("", m, &deployment{ID: "aiendpoint-1"}); err != nil {
		t.Fatalf("start: %v", err)
	}
	if err := p.stop("", m, &deployment{ID: "aiendpoint-1"}); err != nil {
		t.Fatalf("stop: %v", err)
	}
	if err := p.remove("", m, "aiendpoint-1"); err != nil {
		t.Fatalf("remove: %v", err)
	}
	if err := p.remove("", m, "aiendpoint-gone"); err != nil {
		t.Fatalf("remove 404 should succeed: %v", err)
	}
	if err := p.remove("", m, "aiendpoint-boom"); err == nil || !strings.HasPrefix(err.Error(), "nebius 500: ") {
		t.Errorf("remove 500 err=%v want nebius 500", err)
	}

	mu.Lock()
	defer mu.Unlock()
	wantRequests := []string{
		"POST /ai/v1/endpoints/start",
		"POST /ai/v1/endpoints/stop",
		"DELETE /ai/v1/endpoints/aiendpoint-1",
		"DELETE /ai/v1/endpoints/aiendpoint-gone",
		"DELETE /ai/v1/endpoints/aiendpoint-boom",
	}
	if strings.Join(recorded, ",") != strings.Join(wantRequests, ",") {
		t.Errorf("requests=%v want %v", recorded, wantRequests)
	}
	if len(bodies) != 2 || len(bodies[0]) != 1 || bodies[0]["id"] != "aiendpoint-1" || len(bodies[1]) != 1 || bodies[1]["id"] != "aiendpoint-1" {
		t.Errorf("start/stop bodies=%v", bodies)
	}
}

func TestNebiusGPUsCatalogAndCache(t *testing.T) {
	var (
		projectHits atomic.Int32
		adviceHits  atomic.Int32
	)
	p, _ := newTestNebiusProvider(t, "project-e00cat", func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/iam/v2/projects/project-e00cat":
			projectHits.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"metadata": map[string]any{"id": "project-e00cat", "parentId": "tenant-e00cat"},
				"spec":     map[string]any{"region": "us-north1"},
			})
		case r.Method == "GET" && r.URL.Path == "/capacity/v1/resource-advice":
			adviceHits.Add(1)
			if r.URL.Query().Get("parentId") != "tenant-e00cat" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			if r.URL.Query().Get("pageToken") == "" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"nextPageToken": "page-2",
					"items": []map[string]any{
						{
							"spec": map[string]any{
								"region": "us-north1",
								"fabric": "us-north1-a",
								"computeInstance": map[string]any{
									"platform":           "gpu-b300-sxm",
									"gpuMemoryGigabytes": 270,
									"preset":             map[string]any{"name": "1gpu-24vcpu-346gb", "resources": map[string]any{"gpuCount": 1}},
								},
							},
							"status": map[string]any{
								"onDemand": map[string]any{"available": "0", "availabilityLevel": "AVAILABILITY_LEVEL_LIMIT_REACHED", "dataState": "DATA_STATE_FRESH"},
							},
						},
						{
							"spec": map[string]any{
								"region": "us-north1",
								"fabric": "us-north1-b",
								"computeInstance": map[string]any{
									"platform":           "gpu-b300-sxm",
									"gpuMemoryGigabytes": 270,
									"preset":             map[string]any{"name": "1gpu-24vcpu-346gb", "resources": map[string]any{"gpuCount": 1}},
								},
							},
							"status": map[string]any{
								"onDemand": map[string]any{"available": "2", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"},
							},
						},
						{
							"spec": map[string]any{
								"region": "eu-north1",
								"fabric": "eu-north1-a",
								"computeInstance": map[string]any{
									"platform":           "gpu-h100-sxm",
									"gpuMemoryGigabytes": 80,
									"preset":             map[string]any{"name": "1gpu-16vcpu-200gb", "resources": map[string]any{"gpuCount": 1}},
								},
							},
							"status": map[string]any{
								"onDemand": map[string]any{"available": 5, "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"},
							},
						},
						{
							"spec": map[string]any{
								"region": "us-north1",
								"computeInstance": map[string]any{
									"platform": "cpu-d3",
									"preset":   map[string]any{"name": "16vcpu-64gb", "resources": map[string]any{"gpuCount": 0}},
								},
							},
							"status": map[string]any{
								"onDemand": map[string]any{"available": 10, "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"},
							},
						},
					},
				})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"items": []map[string]any{
					{
						"spec": map[string]any{
							"region": "us-north1",
							"computeInstance": map[string]any{
								"platform":           "gpu-rtx6000",
								"gpuMemoryGigabytes": 96,
								"preset":             map[string]any{"name": "8gpu-192vcpu-1744gb", "resources": map[string]any{"gpuCount": 8}},
							},
						},
						"status": map[string]any{
							"onDemand": map[string]any{"available": 1, "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_STALE"},
						},
					},
					{
						"spec": map[string]any{
							"region": "us-north1",
							"computeInstance": map[string]any{
								"platform":           "gpu-l40s-a",
								"gpuMemoryGigabytes": 48,
								"preset":             map[string]any{"name": "1gpu-8vcpu-32gb", "resources": map[string]any{"gpuCount": 1}},
							},
						},
						"status": map[string]any{
							"onDemand": map[string]any{"available": 3, "availabilityLevel": "AVAILABILITY_LEVEL_MEDIUM", "dataState": "DATA_STATE_FRESH"},
						},
					},
					{
						"spec": map[string]any{
							"region": "us-north1",
							"computeInstance": map[string]any{
								"platform":           "gpu-l40s-a",
								"gpuMemoryGigabytes": 48,
								"preset":             map[string]any{"name": "1gpu-16vcpu-64gb", "resources": map[string]any{"gpuCount": 1}},
							},
						},
						"status": map[string]any{
							"onDemand": map[string]any{"available": 0, "availabilityLevel": "AVAILABILITY_LEVEL_LIMIT_REACHED", "dataState": "DATA_STATE_FRESH"},
						},
					},
					{
						"spec": map[string]any{
							"region": "us-north1",
							"computeInstance": map[string]any{
								"platform":           "gpu-b400-unknown",
								"gpuMemoryGigabytes": 320,
								"preset":             map[string]any{"name": "1gpu-32vcpu-512gb", "resources": map[string]any{"gpuCount": 1}},
							},
						},
						"status": map[string]any{
							"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"},
						},
					},
				},
			})
		default:
			t.Errorf("unexpected Nebius catalog request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	})

	t.Run("paginates, filters region and CPU, ranks unpriced platform last", func(t *testing.T) {
		got, err := p.gpus("", nil, false)
		if err != nil {
			t.Fatalf("gpus: %v", err)
		}
		want := []gpuOption{
			{Name: "1xgpu-l40s-a/1gpu-16vcpu-64gb", Label: "1x L40S (16vcpu-64gb)", MemoryGB: 48, USDPerHour: 1.35, Available: false},
			{Name: "1xgpu-l40s-a/1gpu-8vcpu-32gb", Label: "1x L40S (8vcpu-32gb)", MemoryGB: 48, USDPerHour: 1.35, Available: true},
			{Name: "1xgpu-b300-sxm/1gpu-24vcpu-346gb", Label: "1x B300", MemoryGB: 270, USDPerHour: 9.50, Available: true},
			{Name: "8xgpu-rtx6000/8gpu-192vcpu-1744gb", Label: "8x RTX PRO 6000", MemoryGB: 768, USDPerHour: 14.40, Available: false},
			{Name: "1xgpu-b400-unknown/1gpu-32vcpu-512gb", Label: "1x b400-unknown", MemoryGB: 320, USDPerHour: 0, Available: true},
		}
		if len(got) != len(want) {
			t.Fatalf("gpus len=%d want %d:\ngot:  %+v\nwant: %+v", len(got), len(want), got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("gpu[%d]=%+v want %+v", i, got[i], want[i])
			}
		}
		if projectHits.Load() != 1 || adviceHits.Load() != 2 {
			t.Errorf("initial hits: project=%d want 1, advice=%d want 2 (2 pages)", projectHits.Load(), adviceHits.Load())
		}
	})

	t.Run("cached call makes zero HTTP calls", func(t *testing.T) {
		if _, err := p.gpus("", nil, false); err != nil {
			t.Fatal(err)
		}
		if projectHits.Load() != 1 || adviceHits.Load() != 2 {
			t.Errorf("cached call should make 0 HTTP calls: project=%d advice=%d", projectHits.Load(), adviceHits.Load())
		}
	})

	t.Run("fresh call re-fetches advice while reusing cached project info", func(t *testing.T) {
		if _, err := p.gpus("", nil, true); err != nil {
			t.Fatal(err)
		}
		if projectHits.Load() != 1 || adviceHits.Load() != 4 {
			t.Errorf("fresh call: project=%d want 1, advice=%d want 4", projectHits.Load(), adviceHits.Load())
		}
	})

	t.Run("resetCache clears project info and catalog caches", func(t *testing.T) {
		p.resetCache()
		if _, err := p.gpus("", nil, false); err != nil {
			t.Fatal(err)
		}
		if projectHits.Load() != 2 || adviceHits.Load() != 6 {
			t.Errorf("after resetCache: project=%d want 2, advice=%d want 6", projectHits.Load(), adviceHits.Load())
		}
	})
}

func TestNebiusErrors(t *testing.T) {
	cases := []struct {
		name       string
		statusCode int
		body       string
		wantPrefix string
		wantSubstr []string
		wantMaxLen int
	}{
		{
			name:       "quota failure surfaces quota details",
			statusCode: http.StatusTooManyRequests,
			body: `{
				"code": 8,
				"message": "quota exceeded",
				"details": [{
					"@type": "type.googleapis.com/nebius.common.v1.ServiceError",
					"service": "compute",
					"code": "QuotaFailure",
					"quotaFailure": {
						"violations": [{
							"quota": "compute.instance.gpu.b300",
							"limit": "0",
							"requested": "1",
							"region": "us-north1"
						}]
					}
				}]
			}`,
			wantPrefix: "nebius 429: ",
			wantSubstr: []string{"quota exceeded", "compute.instance.gpu.b300", "limit 0", "requested 1", "us-north1"},
		},
		{
			name:       "status message surfaces cleanly",
			statusCode: http.StatusTooManyRequests,
			body: `{
				"code": 8,
				"message": "not enough resources",
				"details": [{
					"@type": "type.googleapis.com/nebius.common.v1.ServiceError",
					"code": "NotEnoughResources"
				}]
			}`,
			wantPrefix: "nebius 429: ",
			wantSubstr: []string{"not enough resources"},
		},
		{
			name:       "raw long body is trimmed and capped at 300 bytes",
			statusCode: http.StatusBadGateway,
			body:       "  " + strings.Repeat("z", 350) + "  ",
			wantPrefix: "nebius 502: ",
			wantMaxLen: len("nebius 502: ") + 300,
		},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			p, _ := newTestNebiusProvider(t, "project-e00err", func(w http.ResponseWriter, r *http.Request) {
				if r.Method != "POST" || r.URL.Path != "/ai/v1/endpoints/start" {
					t.Errorf("unexpected Nebius error test request %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusMethodNotAllowed)
					return
				}
				w.WriteHeader(testCase.statusCode)
				_, _ = w.Write([]byte(testCase.body))
			})
			err := p.start("", &Model{ID: "m1"}, &deployment{ID: "ep-1"})
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			msg := err.Error()
			if !strings.HasPrefix(msg, testCase.wantPrefix) {
				t.Errorf("err=%q want prefix %q", msg, testCase.wantPrefix)
			}
			for _, substring := range testCase.wantSubstr {
				if !strings.Contains(msg, substring) {
					t.Errorf("err=%q missing %q", msg, substring)
				}
			}
			if testCase.wantMaxLen > 0 && len(msg) != testCase.wantMaxLen {
				t.Errorf("err len=%d want %d (%q)", len(msg), testCase.wantMaxLen, msg)
			}
		})
	}
}

func TestNebiusCorrectnessRegressions(t *testing.T) {
	t.Run("N1 504 and failed create operation keep linkage without duplicate create, while 4xx tries next GPU", func(t *testing.T) {
		isolateTestGlobals(t)

		cases := []struct {
			name       string
			statusCode int
			body       string
			wantPrefix string
		}{
			{"504 gateway timeout", http.StatusGatewayTimeout, `{"code":4,"message":"deadline exceeded"}`, "nebius 504: "},
			{"200 failed operation", http.StatusOK, `{"resourceId":"aiendpoint-1","status":{"code":4,"message":"deadline exceeded"}}`, "nebius 200: "},
		}
		for _, testCase := range cases {
			t.Run(testCase.name, func(t *testing.T) {
				var createHits atomic.Int32
				p, _ := newTestNebiusProvider(t, "project-e00n1", func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/iam/v2/projects/project-e00n1":
						_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]any{"parentId": "tenant-1"}, "spec": map[string]any{"region": "us-north1"}})
					case r.Method == "GET" && r.URL.Path == "/capacity/v1/resource-advice":
						_ = json.NewEncoder(w).Encode(map[string]any{
							"items": []map[string]any{
								{
									"spec":   map[string]any{"region": "us-north1", "computeInstance": map[string]any{"platform": "gpu-b300-sxm", "gpuMemoryGigabytes": 270, "preset": map[string]any{"name": "1gpu-24vcpu-346gb", "resources": map[string]any{"gpuCount": 1}}}},
									"status": map[string]any{"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"}},
								},
								{
									"spec":   map[string]any{"region": "us-north1", "computeInstance": map[string]any{"platform": "gpu-rtx6000", "gpuMemoryGigabytes": 96, "preset": map[string]any{"name": "8gpu-192vcpu-1744gb", "resources": map[string]any{"gpuCount": 8}}}},
									"status": map[string]any{"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"}},
								},
							},
						})
					case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints":
						createHits.Add(1)
						w.WriteHeader(testCase.statusCode)
						_, _ = w.Write([]byte(testCase.body))
					default:
						t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
						w.WriteHeader(http.StatusMethodNotAllowed)
					}
				})
				registerProvider(p)
				s := newTestStore(t)
				modelStore = s
				m := &Model{
					ID: "m1", Provider: providerNebius, HFRepo: "O/M",
					GPUs:    []string{"1xgpu-b300-sxm/1gpu-24vcpu-346gb", "8xgpu-rtx6000/8gpu-192vcpu-1744gb"},
					Context: 32768, DiskGB: 100,
				}
				m.normalize()
				if err := s.add(m); err != nil {
					t.Fatal(err)
				}

				_, err := ensureRunning("", "m1")
				if err == nil || !strings.HasPrefix(err.Error(), testCase.wantPrefix) {
					t.Fatalf("ensureRunning err=%v want prefix %q", err, testCase.wantPrefix)
				}
				var httpErr *providerHTTPError
				if errors.As(err, &httpErr) {
					t.Errorf("unknown create outcome must not return providerHTTPError")
				}
				if createHits.Load() != 1 {
					t.Fatalf("create hits=%d want 1", createHits.Load())
				}
				saved, _ := s.get("m1")
				if saved.DeployName == "" || saved.EndpointKey == "" {
					t.Fatalf("linkage dropped: %+v", saved)
				}
			})
		}

		t.Run("400 definite rejection moves to next GPU", func(t *testing.T) {
			var (
				mu               sync.Mutex
				createdPlatforms []string
			)
			p, _ := newTestNebiusProvider(t, "project-e00n1-4xx", func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == "GET" && r.URL.Path == "/iam/v2/projects/project-e00n1-4xx":
					_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]any{"parentId": "tenant-1"}, "spec": map[string]any{"region": "us-north1"}})
				case r.Method == "GET" && r.URL.Path == "/capacity/v1/resource-advice":
					_ = json.NewEncoder(w).Encode(map[string]any{
						"items": []map[string]any{
							{
								"spec":   map[string]any{"region": "us-north1", "computeInstance": map[string]any{"platform": "gpu-b300-sxm", "gpuMemoryGigabytes": 270, "preset": map[string]any{"name": "1gpu-24vcpu-346gb", "resources": map[string]any{"gpuCount": 1}}}},
								"status": map[string]any{"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"}},
							},
							{
								"spec":   map[string]any{"region": "us-north1", "computeInstance": map[string]any{"platform": "gpu-rtx6000", "gpuMemoryGigabytes": 96, "preset": map[string]any{"name": "8gpu-192vcpu-1744gb", "resources": map[string]any{"gpuCount": 8}}}},
								"status": map[string]any{"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"}},
							},
						},
					})
				case r.Method == "GET" && r.URL.Path == "/ai/v1/endpoints/get-by-name":
					w.WriteHeader(http.StatusNotFound)
					_, _ = w.Write([]byte(`{"code":5,"message":"not found"}`))
				case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints":
					var body map[string]any
					_ = json.NewDecoder(r.Body).Decode(&body)
					spec := body["spec"].(map[string]any)
					platform := spec["platform"].(string)
					mu.Lock()
					createdPlatforms = append(createdPlatforms, platform)
					mu.Unlock()
					if platform == "gpu-b300-sxm" {
						w.WriteHeader(http.StatusBadRequest)
						_, _ = w.Write([]byte(`{"code":3,"message":"invalid preset"}`))
						return
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "aiendpoint-fallback"})
				default:
					t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
					w.WriteHeader(http.StatusMethodNotAllowed)
				}
			})
			registerProvider(p)
			s := newTestStore(t)
			modelStore = s
			m := &Model{
				ID: "m1", Provider: providerNebius, HFRepo: "O/M",
				GPUs:    []string{"1xgpu-b300-sxm/1gpu-24vcpu-346gb", "8xgpu-rtx6000/8gpu-192vcpu-1744gb"},
				Context: 32768, DiskGB: 100,
			}
			m.normalize()
			if err := s.add(m); err != nil {
				t.Fatal(err)
			}

			status, err := ensureRunning("", "m1")
			if err != nil || status != "deploying" {
				t.Fatalf("ensureRunning=(%q,%v) want (deploying,nil)", status, err)
			}
			if strings.Join(createdPlatforms, ",") != "gpu-b300-sxm,gpu-rtx6000" {
				t.Errorf("createdPlatforms=%v want [gpu-b300-sxm gpu-rtx6000]", createdPlatforms)
			}
			saved, _ := s.get("m1")
			if saved.DeployID != "aiendpoint-fallback" {
				t.Errorf("saved=%+v want aiendpoint-fallback", saved)
			}
		})
	})

	t.Run("N2 start conflict, bad state, 429, 5xx, and transport error keep endpoint while real start failure falls over", func(t *testing.T) {
		isolateTestGlobals(t)

		cases := []struct {
			name       string
			statusCode int
			body       string
			wantKeep   bool
		}{
			{"bare 409 conflict", http.StatusConflict, `{"code":10,"message":"conflict"}`, true},
			{"OperationConflict 400 code only", http.StatusBadRequest, `{"code":10,"message":"operation conflict","details":[{"code":"OperationConflict"}]}`, true},
			{"OperationConflict 400 payload only", http.StatusBadRequest, `{"code":10,"message":"operation conflict","details":[{"operationConflict":{}}]}`, true},
			{"BadResourceState 400 code only", http.StatusBadRequest, `{"code":9,"message":"endpoint is stopping","details":[{"code":"BadResourceState"}]}`, true},
			{"BadResourceState 400 payload only", http.StatusBadRequest, `{"code":9,"message":"endpoint is stopping","details":[{"badResourceState":{"message":"stopping"}}]}`, true},
			{"OperationConflict 200 operation", http.StatusOK, `{"resourceId":"ep-1","status":{"code":10,"message":"operation conflict","details":[{"code":"OperationConflict","operationConflict":{}}]}}`, true},
			{"BadResourceState 200 operation", http.StatusOK, `{"resourceId":"ep-1","status":{"code":9,"message":"endpoint is stopping","details":[{"code":"BadResourceState","badResourceState":{"message":"stopping"}}]}}`, true},
			{"429 rate limited", http.StatusTooManyRequests, `{"code":8,"message":"rate limited"}`, true},
			{"503 server error", http.StatusServiceUnavailable, `{"code":14,"message":"unavailable"}`, true},
			{"NotEnoughResources 400 with null badResourceState falls over", http.StatusBadRequest, `{"code":8,"message":"no capacity","details":[{"code":"NotEnoughResources","badResourceState":null}]}`, false},
			{"NotEnoughResources 200 operation falls over", http.StatusOK, `{"resourceId":"ep-1","status":{"code":8,"message":"no capacity","details":[{"code":"NotEnoughResources"}]}}`, false},
		}
		for _, testCase := range cases {
			t.Run(testCase.name, func(t *testing.T) {
				var deleted, created atomic.Int32
				p, _ := newTestNebiusProvider(t, "project-e00n2", func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == "GET" && r.URL.Path == "/iam/v2/projects/project-e00n2":
						_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]any{"parentId": "tenant-1"}, "spec": map[string]any{"region": "us-north1"}})
					case r.Method == "GET" && r.URL.Path == "/capacity/v1/resource-advice":
						_ = json.NewEncoder(w).Encode(map[string]any{
							"items": []map[string]any{
								{
									"spec":   map[string]any{"region": "us-north1", "computeInstance": map[string]any{"platform": "gpu-b300-sxm", "gpuMemoryGigabytes": 270, "preset": map[string]any{"name": "1gpu-24vcpu-346gb", "resources": map[string]any{"gpuCount": 1}}}},
									"status": map[string]any{"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"}},
								},
								{
									"spec":   map[string]any{"region": "us-north1", "computeInstance": map[string]any{"platform": "gpu-rtx6000", "gpuMemoryGigabytes": 96, "preset": map[string]any{"name": "8gpu-192vcpu-1744gb", "resources": map[string]any{"gpuCount": 8}}}},
									"status": map[string]any{"onDemand": map[string]any{"available": "1", "availabilityLevel": "AVAILABILITY_LEVEL_HIGH", "dataState": "DATA_STATE_FRESH"}},
								},
							},
						})
					case r.Method == "GET" && r.URL.Path == "/ai/v1/endpoints/ep-1":
						_ = json.NewEncoder(w).Encode(map[string]any{
							"metadata": map[string]any{"id": "ep-1", "name": "m1-a"},
							"spec":     map[string]any{"platform": "gpu-b300-sxm", "preset": "1gpu-24vcpu-346gb"},
							"status":   map[string]any{"state": "STOPPED"},
						})
					case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints/start":
						w.WriteHeader(testCase.statusCode)
						_, _ = w.Write([]byte(testCase.body))
					case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/ep-1":
						deleted.Add(1)
						_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-1"})
					case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints":
						created.Add(1)
						_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-2"})
					default:
						t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
						w.WriteHeader(http.StatusMethodNotAllowed)
					}
				})
				registerProvider(p)
				s := newTestStore(t)
				modelStore = s
				m := &Model{
					ID: "m1", Provider: providerNebius, HFRepo: "O/M",
					GPUs:    []string{"1xgpu-b300-sxm/1gpu-24vcpu-346gb", "8xgpu-rtx6000/8gpu-192vcpu-1744gb"},
					Context: 32768, DiskGB: 100, DeployID: "ep-1", DeployName: "m1-a", GPU: "1xgpu-b300-sxm/1gpu-24vcpu-346gb",
				}
				m.normalize()
				if err := s.add(m); err != nil {
					t.Fatal(err)
				}

				status, err := ensureRunning("", "m1")
				if testCase.wantKeep {
					wantPrefix := "nebius " + strconv.Itoa(testCase.statusCode) + ": "
					if err == nil || !strings.HasPrefix(err.Error(), wantPrefix) {
						t.Fatalf("ensureRunning err=%v want prefix %q", err, wantPrefix)
					}
					if deleted.Load() != 0 || created.Load() != 0 {
						t.Errorf("deleted=%d created=%d want 0, 0", deleted.Load(), created.Load())
					}
					if s.recentlyFailed("m1", time.Now().Unix())["1xgpu-b300-sxm/1gpu-24vcpu-346gb"] {
						t.Error("GPU should not be marked failed")
					}
				} else {
					if err != nil || status != "deploying" {
						t.Fatalf("fallback ensureRunning=(%q,%v) want (deploying,nil)", status, err)
					}
					if deleted.Load() != 1 || created.Load() != 1 {
						t.Errorf("deleted=%d created=%d want 1, 1", deleted.Load(), created.Load())
					}
					if !s.recentlyFailed("m1", time.Now().Unix())["1xgpu-b300-sxm/1gpu-24vcpu-346gb"] {
						t.Error("failed GPU should be marked recently failed")
					}
				}
			})
		}

		t.Run("transport error on start maps to errKeepDeployment and stop 409 does not", func(t *testing.T) {
			p, _ := newTestNebiusProvider(t, "project-e00n2-tr", func(w http.ResponseWriter, r *http.Request) {
				if r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints/stop" {
					w.WriteHeader(http.StatusConflict)
					_, _ = w.Write([]byte(`{"code":10,"message":"conflict"}`))
					return
				}
				w.WriteHeader(http.StatusNotFound)
			})
			stopErr := p.stop("", &Model{ID: "m1"}, &deployment{ID: "ep-1"})
			if stopErr == nil || errors.Is(stopErr, errKeepDeployment) {
				t.Fatalf("stop 409 err=%v must not wrap errKeepDeployment", stopErr)
			}

			transportErr := errors.New("connection reset")
			p.do = func(ctx context.Context, callbackID, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
				if strings.HasSuffix(rawURL, "/ai/v1/endpoints/start") {
					return nil, transportErr
				}
				return testHTTPDo(ctx, callbackID, method, rawURL, headers, body)
			}
			startErr := p.start("", &Model{ID: "m1"}, &deployment{ID: "ep-1"})
			if !errors.Is(startErr, transportErr) || !errors.Is(startErr, errKeepDeployment) {
				t.Fatalf("transport start err=%v want transportErr + errKeepDeployment", startErr)
			}
		})
	})

	t.Run("N3 id-based operations work without nebius-project-id", func(t *testing.T) {
		p, _ := newTestNebiusProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/ai/v1/endpoints/ep-1":
				_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]any{"id": "ep-1", "name": "m1-a"}, "status": map[string]any{"state": "STOPPED"}})
			case r.Method == "POST" && (r.URL.Path == "/ai/v1/endpoints/start" || r.URL.Path == "/ai/v1/endpoints/stop"):
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body) != 1 || body["id"] != "ep-1" {
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-1"})
			case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/ep-1":
				_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-1"})
			default:
				t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
				w.WriteHeader(http.StatusMethodNotAllowed)
			}
		})
		modelByID := &Model{ID: "m1", DeployID: "ep-1", DeployName: "m1-a", DiskGB: 100}

		if deps, err := p.status("", []*Model{modelByID}); err != nil || deps["m1"] == nil || deps["m1"].Status != "stopped" {
			t.Errorf("status by id without project_id=(%v,%v)", deps, err)
		}
		if err := p.start("", modelByID, &deployment{ID: "ep-1"}); err != nil {
			t.Errorf("start without project_id: %v", err)
		}
		if err := p.stop("", modelByID, &deployment{ID: "ep-1"}); err != nil {
			t.Errorf("stop without project_id: %v", err)
		}
		if err := p.remove("", modelByID, "ep-1"); err != nil {
			t.Errorf("remove without project_id: %v", err)
		}
		if _, err := p.status("", []*Model{{ID: "by-name", DeployName: "m1-a"}}); err == nil || err.Error() != "Nebius project id not configured" {
			t.Errorf("status by name without project_id err=%v", err)
		}
	})

	t.Run("K3 Nebius sends empty callback id on token exchange, control plane, and probes", func(t *testing.T) {
		readyServer := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != "GET" {
				t.Errorf("probe method=%s want GET", r.Method)
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer readyServer.Close()

		p, _ := newTestNebiusProvider(t, "project-e00cb", func(w http.ResponseWriter, r *http.Request) {
			switch {
			case r.Method == "GET" && r.URL.Path == "/ai/v1/endpoints/ep-1":
				_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]any{"id": "ep-1", "name": "m1-a"}, "status": map[string]any{"state": "RUNNING", "publicEndpoints": []string{readyServer.URL}}})
			case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints":
				_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-2"})
			case r.Method == "POST" && (r.URL.Path == "/ai/v1/endpoints/start" || r.URL.Path == "/ai/v1/endpoints/stop"):
				_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-1"})
			case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/ep-1":
				_ = json.NewEncoder(w).Encode(map[string]any{"resourceId": "ep-1"})
			case r.Method == "GET" && r.URL.Path == "/iam/v2/projects/project-e00cb":
				_ = json.NewEncoder(w).Encode(map[string]any{"metadata": map[string]any{"parentId": "tenant-1"}, "spec": map[string]any{"region": "us-north1"}})
			case r.Method == "GET" && r.URL.Path == "/capacity/v1/resource-advice":
				_ = json.NewEncoder(w).Encode(map[string]any{"items": []any{}})
			default:
				t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
				w.WriteHeader(http.StatusMethodNotAllowed)
			}
		})

		var (
			mu          sync.Mutex
			callbackIDs []string
		)
		p.do = func(ctx context.Context, callbackID, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
			mu.Lock()
			callbackIDs = append(callbackIDs, callbackID)
			mu.Unlock()
			if strings.HasPrefix(rawURL, readyServer.URL) {
				return testClientHTTPDo(readyServer.Client(), ctx, method, rawURL, headers, body)
			}
			return testHTTPDo(ctx, callbackID, method, rawURL, headers, body)
		}

		m := &Model{ID: "m1", Provider: providerNebius, HFRepo: "O/M", DiskGB: 100, DeployID: "ep-1", DeployName: "m1-a", EndpointKey: "ep-secret-cb"}
		if _, err := p.status("cb-inbound-1", []*Model{m}); err != nil {
			t.Fatalf("status: %v", err)
		}
		if _, err := p.create("cb-inbound-1", m, "1xgpu-b300-sxm/1gpu-24vcpu-346gb"); err != nil {
			t.Fatalf("create: %v", err)
		}
		if err := p.start("cb-inbound-1", m, &deployment{ID: "ep-1"}); err != nil {
			t.Fatalf("start: %v", err)
		}
		if err := p.stop("cb-inbound-1", m, &deployment{ID: "ep-1"}); err != nil {
			t.Fatalf("stop: %v", err)
		}
		if err := p.remove("cb-inbound-1", m, "ep-1"); err != nil {
			t.Fatalf("remove: %v", err)
		}
		if _, err := p.gpus("cb-inbound-1", nil, true); err != nil {
			t.Fatalf("gpus: %v", err)
		}

		if len(callbackIDs) != 9 {
			t.Fatalf("expected 9 HTTP calls (token, status, probe, create, start, stop, remove, project, advice), got %d", len(callbackIDs))
		}
		for i, id := range callbackIDs {
			if id != "" {
				t.Errorf("call %d leaked inbound callbackID %q", i, id)
			}
		}
	})
}
