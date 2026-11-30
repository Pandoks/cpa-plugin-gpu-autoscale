package main

import (
	"bytes"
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
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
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

func testNebiusCredJSON(t *testing.T, key *rsa.PrivateKey, pkcs1 bool, kid, iss, sub string) string {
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
	raw, err := json.Marshal(map[string]any{
		"subject-credentials": map[string]string{
			"alg":         "RS256",
			"private-key": string(pemBytes),
			"kid":         kid,
			"iss":         iss,
			"sub":         sub,
		},
	})
	if err != nil {
		t.Fatalf("marshal creds: %v", err)
	}
	return string(raw)
}

func snapshotConfig() pluginConfig {
	return getConfig()
}

func restoreConfig(cfg pluginConfig) {
	configMu.Lock()
	configCache = cfg
	configMu.Unlock()
}

func setNebiusTestState(t *testing.T, cred, projectID string) {
	t.Helper()
	origDir, origCreds := snapshotCredentials()
	origCfg := snapshotConfig()
	t.Cleanup(func() {
		restoreCredentials(origDir, origCreds)
		restoreConfig(origCfg)
	})
	vals := map[string]string{}
	if cred != "" {
		vals[providerNebius] = cred
	}
	restoreCredentials(t.TempDir(), vals)
	cfg := origCfg
	cfg.NebiusProjectID = projectID
	restoreConfig(cfg)
}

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

	makeJSON := func(sc map[string]string) string {
		b, _ := json.Marshal(map[string]any{"subject-credentials": sc})
		return string(b)
	}

	p := &nebiusProvider{}
	cases := []struct {
		name    string
		raw     string
		wantErr bool
	}{
		{"valid PKCS8", testNebiusCredJSON(t, rsaKey, false, "publickey-1", "serviceaccount-1", "serviceaccount-1"), false},
		{"valid PKCS1", testNebiusCredJSON(t, rsaKey, true, "publickey-1", "serviceaccount-1", "serviceaccount-1"), false},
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

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := p.validateCredential(c.raw)
			if (err != nil) != c.wantErr {
				t.Errorf("validateCredential() err=%v wantErr=%v", err, c.wantErr)
			}
		})
	}
}

func TestNebiusMissingConfigMakesNoHTTP(t *testing.T) {
	key := testNebiusRSAKey(t)
	validCred := testNebiusCredJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")

	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	p := &nebiusProvider{baseURL: srv.URL, tokenURL: srv.URL + "/token", do: testHTTPDo}
	m := &Model{ID: "m1", Provider: providerNebius, HFRepo: "O/M", DiskGB: 100, DeployID: "aiendpoint-1", DeployName: "m1-a"}
	dep := &deployment{ID: "aiendpoint-1"}

	cases := []struct {
		name      string
		cred      string
		projectID string
		wantErr   string
	}{
		{"missing credential and project", "", "", "Nebius API key not configured"},
		{"missing credential with project", "", "project-e001", "Nebius API key not configured"},
		{"missing project with credential", validCred, "", "Nebius project id not configured"},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			setNebiusTestState(t, c.cred, c.projectID)
			before := hits.Load()

			ops := []struct {
				op  string
				err error
			}{
				{"status", func() error { _, err := p.status("", []*Model{m}); return err }()},
				{"create", func() error { _, err := p.create("", m, "1xgpu-b300-sxm/1gpu-24vcpu-346gb"); return err }()},
				{"start", p.start("", m, dep)},
				{"stop", p.stop("", m, dep)},
				{"remove", p.remove("", m, "aiendpoint-1")},
				{"gpus", func() error { _, err := p.gpus("", nil, true); return err }()},
			}
			for _, o := range ops {
				if o.err == nil || o.err.Error() != c.wantErr {
					t.Errorf("%s err=%v want %q", o.op, o.err, c.wantErr)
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
	cred := testNebiusCredJSON(t, key, true, "publickey-abc", "serviceaccount-xyz", "serviceaccount-xyz")
	setNebiusTestState(t, cred, "project-e001")

	var (
		mu             sync.Mutex
		tokenCalls     int
		apiCalls       int
		activeToken    string
		rejectAllToken bool
		lastForm       url.Values
		lastJWT        string
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/oauth2/token/exchange":
			body, _ := io.ReadAll(r.Body)
			if ct := r.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/x-www-form-urlencoded") {
				t.Errorf("token Content-Type=%q want application/x-www-form-urlencoded", ct)
			}
			form, err := url.ParseQuery(string(body))
			if err != nil {
				t.Errorf("parse form: %v", err)
			}
			mu.Lock()
			tokenCalls++
			n := tokenCalls
			activeToken = "iam-tok-" + string(rune('0'+n))
			tok := activeToken
			lastForm = form
			lastJWT = form.Get("subject_token")
			mu.Unlock()

			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":      tok,
				"issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
				"token_type":        "Bearer",
				"expires_in":        43200,
			})

		case "/ai/v1/endpoints/ep-1":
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
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	p := &nebiusProvider{baseURL: srv.URL, tokenURL: srv.URL + "/oauth2/token/exchange", do: testHTTPDo}
	m := &Model{ID: "m1", DeployID: "ep-1"}

	// First call exchanges a signed JWT and caches the access token.
	if _, err := p.status("", []*Model{m}); err != nil {
		t.Fatalf("first status: %v", err)
	}

	mu.Lock()
	form := lastForm
	jwtStr := lastJWT
	tc := tokenCalls
	mu.Unlock()

	if tc != 1 {
		t.Fatalf("tokenCalls=%d want 1", tc)
	}
	if form.Get("grant_type") != "urn:ietf:params:oauth:grant-type:token-exchange" ||
		form.Get("requested_token_type") != "urn:ietf:params:oauth:token-type:access_token" ||
		form.Get("subject_token_type") != "urn:ietf:params:oauth:token-type:jwt" {
		t.Fatalf("unexpected token-exchange form: %v", form)
	}

	// Independently verify JWT header, claims, short expiry, and RS256 signature against the public key.
	parts := strings.Split(jwtStr, ".")
	if len(parts) != 3 {
		t.Fatalf("JWT parts=%d want 3", len(parts))
	}
	hdrBytes, err := base64.RawURLEncoding.DecodeString(parts[0])
	if err != nil {
		t.Fatalf("decode JWT header: %v", err)
	}
	payBytes, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		t.Fatalf("decode JWT payload: %v", err)
	}
	sigBytes, err := base64.RawURLEncoding.DecodeString(parts[2])
	if err != nil {
		t.Fatalf("decode JWT sig: %v", err)
	}
	digest := sha256.Sum256([]byte(parts[0] + "." + parts[1]))
	if err := rsa.VerifyPKCS1v15(&key.PublicKey, crypto.SHA256, digest[:], sigBytes); err != nil {
		t.Fatalf("RS256 signature did not verify: %v", err)
	}
	var hdr map[string]any
	_ = json.Unmarshal(hdrBytes, &hdr)
	if hdr["alg"] != "RS256" || hdr["typ"] != "JWT" || hdr["kid"] != "publickey-abc" {
		t.Errorf("JWT header=%v", hdr)
	}
	var claims map[string]any
	_ = json.Unmarshal(payBytes, &claims)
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

	// Second call reuses the cached token with zero additional token exchanges.
	if _, err := p.status("", []*Model{m}); err != nil {
		t.Fatalf("second status: %v", err)
	}
	mu.Lock()
	tc = tokenCalls
	mu.Unlock()
	if tc != 1 {
		t.Errorf("cached token not reused: tokenCalls=%d want 1", tc)
	}

	// Token nearing expiry refreshes proactively without waiting for a 401.
	p.tokenMu.Lock()
	p.tokenRefreshAt = time.Now().Add(-time.Second)
	p.tokenMu.Unlock()
	if _, err := p.status("", []*Model{m}); err != nil {
		t.Fatalf("status after proactive refresh: %v", err)
	}
	mu.Lock()
	tc = tokenCalls
	mu.Unlock()
	if tc != 2 {
		t.Errorf("proactive refresh: tokenCalls=%d want 2", tc)
	}

	// Server invalidates the old token -> client refreshes on 401 and retries once.
	mu.Lock()
	activeToken = "revoked"
	apiBefore := apiCalls
	mu.Unlock()
	if _, err := p.status("", []*Model{m}); err != nil {
		t.Fatalf("status after 401 refresh: %v", err)
	}
	mu.Lock()
	tc = tokenCalls
	ac := apiCalls - apiBefore
	mu.Unlock()
	if tc != 3 || ac != 2 {
		t.Errorf("after 401 refresh: tokenCalls=%d want 3, apiCallsDelta=%d want 2", tc, ac)
	}

	// Persistent 401 refreshes only once and surfaces nebius 401 error (no infinite loop).
	mu.Lock()
	rejectAllToken = true
	apiBefore = apiCalls
	mu.Unlock()
	_, err = p.status("", []*Model{m})
	if err == nil || !strings.HasPrefix(err.Error(), "nebius 401: ") {
		t.Fatalf("persistent 401 err=%v want nebius 401", err)
	}
	mu.Lock()
	tc = tokenCalls
	ac = apiCalls - apiBefore
	rejectAllToken = false
	mu.Unlock()
	if tc != 4 || ac != 2 {
		t.Errorf("persistent 401 should retry once: tokenCalls=%d want 4, apiCallsDelta=%d want 2", tc, ac)
	}

	// resetCache drops the cached token so the next call fetches a fresh token.
	p.resetCache()
	if _, err := p.status("", []*Model{m}); err != nil {
		t.Fatalf("status after resetCache: %v", err)
	}
	mu.Lock()
	tc = tokenCalls
	mu.Unlock()
	if tc != 5 {
		t.Errorf("after resetCache: tokenCalls=%d want 5", tc)
	}
}

func TestNebiusCreate(t *testing.T) {
	key := testNebiusRSAKey(t)
	cred := testNebiusCredJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")
	setNebiusTestState(t, cred, "project-e00create")

	var (
		mu       sync.Mutex
		lastBody map[string]any
		opResp   map[string]any
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/token":
			_ = json.NewEncoder(w).Encode(map[string]any{"access_token": "tok-create", "expires_in": 3600})
		case "/ai/v1/endpoints":
			if r.Method != "POST" {
				w.WriteHeader(http.StatusMethodNotAllowed)
				return
			}
			var decoded map[string]any
			if err := json.NewDecoder(r.Body).Decode(&decoded); err != nil {
				t.Errorf("decode create body: %v", err)
			}
			mu.Lock()
			lastBody = decoded
			resp := opResp
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(resp)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	p := &nebiusProvider{baseURL: srv.URL, tokenURL: srv.URL + "/token", do: testHTTPDo}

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
			wantImage: defaultVLLMImage,
			wantCmd:   "vllm serve",
			wantArgsSubstr: []string{
				"Org/Model",
				"--tensor-parallel-size 1",
				"--max-model-len 65536",
				`--default-chat-template-kwargs '{"enable_thinking":true}'`,
				`--override-generation-config '{"presence_penalty":1.5}'`,
				"--port 8000",
				"--served-model-name glm-vllm",
				"--api-key ep-secret-vllm",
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
				"--api-key ep-secret-sglang",
				"--disable-cuda-graph",
			},
			wantPlatform:  "gpu-rtx6000",
			wantPreset:    "8gpu-192vcpu-1744gb",
			wantDiskBytes: "107374182400",
			wantShmBytes:  "34359738368",
			wantVolume:    "computefilesystem-e00fs1",
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			mu.Lock()
			opResp = map[string]any{"id": "op-123", "resourceId": "aiendpoint-" + c.model.ID}
			mu.Unlock()

			dep, err := p.create("", c.model, c.gpu)
			if err != nil {
				t.Fatalf("create: %v", err)
			}
			if dep.ID != "aiendpoint-"+c.model.ID || dep.Name != c.model.DeployName || dep.Status != "deploying" || dep.GPU != c.gpu {
				t.Fatalf("created dep=%+v", dep)
			}

			mu.Lock()
			body := lastBody
			mu.Unlock()

			meta, _ := body["metadata"].(map[string]any)
			if meta["parentId"] != "project-e00create" || meta["name"] != c.model.DeployName {
				t.Errorf("metadata=%v", meta)
			}
			spec, _ := body["spec"].(map[string]any)
			if spec["image"] != c.wantImage || spec["containerCommand"] != c.wantCmd {
				t.Errorf("image=%v cmd=%v", spec["image"], spec["containerCommand"])
			}
			argsStr, _ := spec["args"].(string)
			for _, sub := range c.wantArgsSubstr {
				if !strings.Contains(argsStr, sub) {
					t.Errorf("args missing %q:\n%s", sub, argsStr)
				}
			}
			if spec["authToken"] != c.model.EndpointKey {
				t.Errorf("authToken=%v want %q", spec["authToken"], c.model.EndpointKey)
			}
			if spec["platform"] != c.wantPlatform || spec["preset"] != c.wantPreset {
				t.Errorf("hardware platform=%v preset=%v", spec["platform"], spec["preset"])
			}
			disk, _ := spec["disk"].(map[string]any)
			if disk["type"] != "NETWORK_SSD" || disk["sizeBytes"] != c.wantDiskBytes {
				t.Errorf("disk=%v want NETWORK_SSD / %s", disk, c.wantDiskBytes)
			}
			if spec["shmSizeBytes"] != c.wantShmBytes || spec["publicIp"] != false || spec["preemptible"] != false {
				t.Errorf("shm=%v publicIp=%v preemptible=%v", spec["shmSizeBytes"], spec["publicIp"], spec["preemptible"])
			}
			ports, _ := spec["ports"].([]any)
			if len(ports) != 1 {
				t.Fatalf("ports=%v want 1 port", ports)
			}
			port0, _ := ports[0].(map[string]any)
			if port0["containerPort"] != float64(8000) || port0["protocol"] != "HTTP" {
				t.Errorf("port=%v", port0)
			}
			envs, _ := spec["environmentVariables"].([]any)
			if len(envs) != 1 {
				t.Fatalf("envs=%v want 1", envs)
			}
			env0, _ := envs[0].(map[string]any)
			if env0["name"] != "HF_HOME" || env0["value"] != "/hf-cache/huggingface" {
				t.Errorf("env0=%v", env0)
			}

			vols, hasVols := spec["volumes"].([]any)
			if c.wantVolume == "" {
				if hasVols && len(vols) > 0 {
					t.Errorf("unexpected volumes when model has no volume: %v", vols)
				}
			} else {
				if len(vols) != 1 {
					t.Fatalf("volumes=%v want 1 mount", vols)
				}
				v0, _ := vols[0].(map[string]any)
				if v0["source"] != c.wantVolume || v0["containerPath"] != "/hf-cache" || v0["mode"] != "READ_WRITE" {
					t.Errorf("volume0=%v", v0)
				}
			}
		})
	}

	// Reject invalid GPU config without platform/preset and surface failed Operation status.
	if _, err := p.create("", &Model{ID: "bad", DiskGB: 100}, "1xB300"); err == nil {
		t.Error("expected error for GPU missing platform/preset")
	}

	mu.Lock()
	opResp = map[string]any{
		"id": "op-fail",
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
	if _, err := p.create("", &Model{ID: "qfail", HFRepo: "O/M", DiskGB: 100}, "1xgpu-b300-sxm/1gpu-24vcpu-346gb"); err == nil || !strings.Contains(err.Error(), "compute.instance.gpu.b300") {
		t.Errorf("failed operation err=%v want quota violation detail", err)
	}
}

func TestNebiusStatusAndReadiness(t *testing.T) {
	key := testNebiusRSAKey(t)
	cred := testNebiusCredJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")
	setNebiusTestState(t, cred, "project-e00stat")

	var readyCode atomic.Int32
	var readyHits atomic.Int32
	readySrv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		readyHits.Add(1)
		if r.URL.Path != "/v1/models" || r.Header.Get("Authorization") != "Bearer ep-key-1" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.WriteHeader(int(readyCode.Load()))
	}))
	defer readySrv.Close()

	var (
		mu        sync.Mutex
		endpoints = map[string]map[string]any{}
		byName    = map[string]map[string]any{}
	)

	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/token":
			_ = json.NewEncoder(w).Encode(map[string]any{"access_token": "tok-stat", "expires_in": 3600})
		case r.Method == "POST" && r.URL.Path == "/ai/v1/endpoints/stop":
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "op-stop", "resourceId": "ep-cache"})
		case r.URL.Path == "/ai/v1/endpoints/get-by-name":
			if r.URL.Query().Get("parentId") != "project-e00stat" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			mu.Lock()
			ep, ok := byName[r.URL.Query().Get("name")]
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			_ = json.NewEncoder(w).Encode(ep)
		case strings.HasPrefix(r.URL.Path, "/ai/v1/endpoints/"):
			id := strings.TrimPrefix(r.URL.Path, "/ai/v1/endpoints/")
			mu.Lock()
			ep, ok := endpoints[id]
			mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			_ = json.NewEncoder(w).Encode(ep)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer apiSrv.Close()

	do := func(ctx context.Context, cb, method, rawURL string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error) {
		if strings.HasPrefix(rawURL, readySrv.URL) {
			return testClientHTTPDo(readySrv.Client(), ctx, method, rawURL, headers, body)
		}
		return testHTTPDo(ctx, cb, method, rawURL, headers, body)
	}

	p := &nebiusProvider{baseURL: apiSrv.URL, tokenURL: apiSrv.URL + "/token", do: do}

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
			publicURLs:   []string{"http://plain.example", readySrv.URL + "/"},
			readyStatus:  http.StatusOK,
			wantStatus:   "running",
			wantEndpoint: readySrv.URL,
		},
		{
			name:         "RUNNING not ready returns initializing",
			state:        "RUNNING",
			publicURLs:   []string{readySrv.URL},
			readyStatus:  http.StatusServiceUnavailable,
			wantStatus:   "initializing",
			wantEndpoint: readySrv.URL,
		},
		{
			name:        "RUNNING without https URL returns initializing",
			state:       "RUNNING",
			publicURLs:  []string{"http://only-http.example"},
			readyStatus: http.StatusOK,
			wantStatus:  "initializing",
		},
		{name: "PROVISIONING", state: "PROVISIONING", wantStatus: "deploying"},
		{name: "STARTING", state: "STARTING", wantStatus: "deploying"},
		{name: "IMAGE_PULLING", state: "IMAGE_PULLING", wantStatus: "downloading"},
		{name: "STOPPED", state: "STOPPED", wantStatus: "stopped"},
		{name: "STOPPING", state: "STOPPING", wantStatus: "stopped"},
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

	for i, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			epID := "ep-case-" + string(rune('a'+i))
			p.ready.reset()
			readyCode.Store(c.readyStatus)

			statusObj := map[string]any{
				"state":           c.state,
				"publicEndpoints": c.publicURLs,
			}
			if c.stateDetails != nil {
				statusObj["stateDetails"] = c.stateDetails
			}
			mu.Lock()
			endpoints[epID] = map[string]any{
				"metadata": map[string]any{
					"id":        epID,
					"name":      "m-" + epID,
					"updatedAt": "2026-11-30T12:00:00Z",
				},
				"spec": map[string]any{
					"platform": "gpu-b300-sxm",
					"preset":   "1gpu-24vcpu-346gb",
				},
				"status": statusObj,
			}
			mu.Unlock()

			deps, err := p.status("", []*Model{{ID: "m1", DeployID: epID, EndpointKey: "ep-key-1"}})
			if err != nil {
				t.Fatalf("status: %v", err)
			}
			dep := deps["m1"]
			if c.wantNil {
				if dep != nil {
					t.Fatalf("got dep=%+v want nil", dep)
				}
				return
			}
			if dep == nil {
				t.Fatalf("got nil dep want status=%s", c.wantStatus)
			}
			if dep.Status != c.wantStatus {
				t.Errorf("status=%q want %q", dep.Status, c.wantStatus)
			}
			if dep.Endpoint != c.wantEndpoint {
				t.Errorf("endpoint=%q want %q", dep.Endpoint, c.wantEndpoint)
			}
			if dep.GPU != "1xgpu-b300-sxm/1gpu-24vcpu-346gb" {
				t.Errorf("gpu=%q want 1xgpu-b300-sxm/1gpu-24vcpu-346gb", dep.GPU)
			}
			if dep.UpdatedAt != time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC).Unix() {
				t.Errorf("updatedAt=%d", dep.UpdatedAt)
			}
			if c.wantFailSubstr != "" && !strings.Contains(dep.FailReason, c.wantFailSubstr) {
				t.Errorf("failReason=%q want substring %q", dep.FailReason, c.wantFailSubstr)
			}
		})
	}

	// Name lookup (when only DeployName is recorded), 404 = nil, and unprovisioned model skipped.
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

	// Readiness cache reuses a positive probe, and stop() invalidates it so a subsequent 503 reports initializing.
	p.ready.reset()
	readyCode.Store(http.StatusOK)
	mu.Lock()
	endpoints["ep-cache"] = map[string]any{
		"metadata": map[string]any{"id": "ep-cache", "name": "m-cache"},
		"status":   map[string]any{"state": "RUNNING", "publicEndpoints": []string{readySrv.URL}},
	}
	mu.Unlock()
	hitsBefore := readyHits.Load()
	mCache := &Model{ID: "m-cache", DeployID: "ep-cache", EndpointKey: "ep-key-1"}
	if deps, err := p.status("", []*Model{mCache}); err != nil || deps["m-cache"].Status != "running" {
		t.Fatalf("first ready status=(%+v,%v) want running", deps["m-cache"], err)
	}
	if deps, err := p.status("", []*Model{mCache}); err != nil || deps["m-cache"].Status != "running" {
		t.Fatalf("cached ready status=(%+v,%v) want running", deps["m-cache"], err)
	}
	if got := readyHits.Load() - hitsBefore; got != 1 {
		t.Errorf("readiness probe hits=%d want 1 (cached)", got)
	}
	readyCode.Store(http.StatusServiceUnavailable)
	if err := p.stop("", mCache, &deployment{ID: "ep-cache"}); err != nil {
		t.Fatalf("stop: %v", err)
	}
	if deps, err := p.status("", []*Model{mCache}); err != nil || deps["m-cache"].Status != "initializing" {
		t.Fatalf("status after stop dropped readiness cache=(%+v,%v) want initializing", deps["m-cache"], err)
	}
}

func TestNebiusStartStopRemove(t *testing.T) {
	key := testNebiusRSAKey(t)
	cred := testNebiusCredJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")
	setNebiusTestState(t, cred, "project-e00act")

	var (
		mu       sync.Mutex
		recorded []string
		bodies   []map[string]string
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			_ = json.NewEncoder(w).Encode(map[string]any{"access_token": "tok-act", "expires_in": 3600})
			return
		}
		mu.Lock()
		recorded = append(recorded, r.Method+" "+r.URL.Path)
		if r.Method == "POST" {
			var b map[string]string
			_ = json.NewDecoder(r.Body).Decode(&b)
			bodies = append(bodies, b)
		}
		mu.Unlock()

		switch {
		case r.Method == "POST" && (r.URL.Path == "/ai/v1/endpoints/start" || r.URL.Path == "/ai/v1/endpoints/stop"):
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "op-ok", "resourceId": "aiendpoint-1"})
		case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/aiendpoint-1":
			_ = json.NewEncoder(w).Encode(map[string]any{"id": "op-del", "resourceId": "aiendpoint-1"})
		case r.Method == "DELETE" && r.URL.Path == "/ai/v1/endpoints/aiendpoint-gone":
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte(`{"code":5,"message":"not found"}`))
		default:
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte("unexpected"))
		}
	}))
	defer srv.Close()

	p := &nebiusProvider{baseURL: srv.URL, tokenURL: srv.URL + "/token", do: testHTTPDo}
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
	wantReqs := []string{
		"POST /ai/v1/endpoints/start",
		"POST /ai/v1/endpoints/stop",
		"DELETE /ai/v1/endpoints/aiendpoint-1",
		"DELETE /ai/v1/endpoints/aiendpoint-gone",
		"DELETE /ai/v1/endpoints/aiendpoint-boom",
	}
	if strings.Join(recorded, ",") != strings.Join(wantReqs, ",") {
		t.Errorf("requests=%v want %v", recorded, wantReqs)
	}
	if len(bodies) != 2 || bodies[0]["id"] != "aiendpoint-1" || bodies[1]["id"] != "aiendpoint-1" {
		t.Errorf("start/stop bodies=%v", bodies)
	}
}

func TestNebiusGPUsCatalogAndCache(t *testing.T) {
	key := testNebiusRSAKey(t)
	cred := testNebiusCredJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")
	setNebiusTestState(t, cred, "project-e00cat")

	var (
		projHits   atomic.Int32
		adviceHits atomic.Int32
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/token":
			_ = json.NewEncoder(w).Encode(map[string]any{"access_token": "tok-cat", "expires_in": 3600})
		case "/iam/v2/projects/project-e00cat":
			projHits.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"metadata": map[string]any{"id": "project-e00cat", "parentId": "tenant-e00cat"},
				"spec":     map[string]any{"region": "us-north1"},
			})
		case "/capacity/v1/resource-advice":
			adviceHits.Add(1)
			if r.URL.Query().Get("parentId") != "tenant-e00cat" {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			if r.URL.Query().Get("pageToken") == "" {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"nextPageToken": "page-2",
					"items": []map[string]any{
						// B300 fabric A unavailable, fabric B available (string int64!).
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
						// Other region must be filtered out.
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
						// CPU preset must be filtered out.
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
					// Stale data must not be marked available.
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
					// Two L40S presets with same gpuCount get disambiguated labels.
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
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	p := &nebiusProvider{baseURL: srv.URL, tokenURL: srv.URL + "/token", do: testHTTPDo}

	got, err := p.gpus("", nil, false)
	if err != nil {
		t.Fatalf("gpus: %v", err)
	}
	want := []gpuOption{
		{Name: "1xgpu-l40s-a/1gpu-16vcpu-64gb", Label: "1x L40S (16vcpu-64gb)", MemoryGB: 48, USDPerHour: 1.35, Available: false},
		{Name: "1xgpu-l40s-a/1gpu-8vcpu-32gb", Label: "1x L40S (8vcpu-32gb)", MemoryGB: 48, USDPerHour: 1.35, Available: true},
		{Name: "1xgpu-b300-sxm/1gpu-24vcpu-346gb", Label: "1x B300", MemoryGB: 270, USDPerHour: 9.50, Available: true},
		{Name: "8xgpu-rtx6000/8gpu-192vcpu-1744gb", Label: "8x RTX PRO 6000", MemoryGB: 768, USDPerHour: 14.40, Available: false},
	}
	if len(got) != len(want) {
		t.Fatalf("gpus len=%d want %d:\ngot:  %+v\nwant: %+v", len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("gpu[%d]=%+v want %+v", i, got[i], want[i])
		}
	}
	if projHits.Load() != 1 || adviceHits.Load() != 2 {
		t.Errorf("initial hits: proj=%d want 1, advice=%d want 2 (2 pages)", projHits.Load(), adviceHits.Load())
	}

	// Second call with fresh=false hits cache (0 extra calls).
	if _, err := p.gpus("", nil, false); err != nil {
		t.Fatal(err)
	}
	if projHits.Load() != 1 || adviceHits.Load() != 2 {
		t.Errorf("cached call should make 0 HTTP calls: proj=%d advice=%d", projHits.Load(), adviceHits.Load())
	}

	// Call with fresh=true bypasses catalog cache while reusing cached project info.
	if _, err := p.gpus("", nil, true); err != nil {
		t.Fatal(err)
	}
	if projHits.Load() != 1 || adviceHits.Load() != 4 {
		t.Errorf("fresh call: proj=%d want 1, advice=%d want 4", projHits.Load(), adviceHits.Load())
	}

	// resetCache clears project info and catalog caches.
	p.resetCache()
	if _, err := p.gpus("", nil, false); err != nil {
		t.Fatal(err)
	}
	if projHits.Load() != 2 || adviceHits.Load() != 6 {
		t.Errorf("after resetCache: proj=%d want 2, advice=%d want 6", projHits.Load(), adviceHits.Load())
	}
}

func TestNebiusErrors(t *testing.T) {
	key := testNebiusRSAKey(t)
	cred := testNebiusCredJSON(t, key, false, "publickey-1", "serviceaccount-1", "serviceaccount-1")
	setNebiusTestState(t, cred, "project-e00err")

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
			wantSubstr: []string{"QuotaFailure", "compute.instance.gpu.b300", "limit 0", "requested 1", "us-north1"},
		},
		{
			name:       "capacity shortage surfaces NotEnoughResources",
			statusCode: http.StatusTooManyRequests,
			body: `{
				"code": 8,
				"message": "not enough resources",
				"details": [{
					"@type": "type.googleapis.com/nebius.common.v1.ServiceError",
					"code": "NotEnoughResources",
					"notEnoughResources": {
						"violations": [{"resourceType": "gpu-b300-sxm", "message": "no GPUs free", "requested": "1"}]
					}
				}]
			}`,
			wantPrefix: "nebius 429: ",
			wantSubstr: []string{"NotEnoughResources", "gpu-b300-sxm", "no GPUs free"},
		},
		{
			name:       "raw long body is trimmed and capped at 300 bytes",
			statusCode: http.StatusBadGateway,
			body:       "  " + strings.Repeat("z", 350) + "  ",
			wantPrefix: "nebius 502: ",
			wantMaxLen: len("nebius 502: ") + 300,
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/token" {
					_ = json.NewEncoder(w).Encode(map[string]any{"access_token": "tok-err", "expires_in": 3600})
					return
				}
				w.WriteHeader(c.statusCode)
				_, _ = w.Write([]byte(c.body))
			}))
			defer srv.Close()

			p := &nebiusProvider{baseURL: srv.URL, tokenURL: srv.URL + "/token", do: testHTTPDo}
			err := p.start("", &Model{ID: "m1"}, &deployment{ID: "ep-1"})
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			msg := err.Error()
			if !strings.HasPrefix(msg, c.wantPrefix) {
				t.Errorf("err=%q want prefix %q", msg, c.wantPrefix)
			}
			for _, sub := range c.wantSubstr {
				if !strings.Contains(msg, sub) {
					t.Errorf("err=%q missing %q", msg, sub)
				}
			}
			if c.wantMaxLen > 0 && len(msg) != c.wantMaxLen {
				t.Errorf("err len=%d want %d (%q)", len(msg), c.wantMaxLen, msg)
			}
		})
	}
}
