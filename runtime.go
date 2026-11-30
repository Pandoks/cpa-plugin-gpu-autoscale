package main

import (
	"context"
	"encoding/json"
	"net/http"
	"path"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	runtimeVLLM   = "vllm"
	runtimeSGLang = "sglang"

	defaultVLLMImage   = "vllm/vllm-openai:v0.34.0"
	defaultSGLangImage = "lmsysorg/sglang:v0.5.23-cu130"

	runtimePort       = 8000
	readinessTimeout  = 5 * time.Second
	readinessCacheTTL = 15 * time.Second
)

type runtimeSpec struct {
	Image      string
	Entrypoint []string
	Args       []string
	Env        map[string]string
}

func buildRuntime(m *Model, gpuCount int, cacheDir string) runtimeSpec {
	rt := m.Runtime
	if rt == "" {
		rt = runtimeVLLM
	}

	var spec runtimeSpec
	if cacheDir != "" {
		spec.Env = map[string]string{
			"HF_HOME": path.Join(cacheDir, "huggingface"),
		}
	}

	if rt == runtimeSGLang {
		spec.Image = defaultSGLangImage
		if m.Image != "" {
			spec.Image = m.Image
		}
		spec.Entrypoint = []string{"python3", "-m", "sglang.launch_server"}
		args := []string{"--model-path", m.HFRepo}
		if m.Revision != "" {
			args = append(args, "--revision", m.Revision)
		}
		if gpuCount > 0 {
			args = append(args, "--tp-size", strconv.Itoa(gpuCount))
		}
		if m.Context > 0 {
			args = append(args, "--context-length", strconv.FormatInt(m.Context, 10))
		}
		if m.MaxBatchSize > 0 {
			args = append(args, "--max-running-requests", strconv.Itoa(m.MaxBatchSize))
		}
		if m.Quantization != "" {
			args = append(args, "--quantization", m.Quantization)
		}
		if m.ToolParser != "" {
			args = append(args, "--tool-call-parser", m.ToolParser)
		}
		if m.ReasoningParser != "" {
			args = append(args, "--reasoning-parser", m.ReasoningParser)
		}
		if m.EnableThinking {
			args = append(args, "--default-chat-template-kwargs", `{"enable_thinking":true}`)
		}
		args = append(args,
			"--host", "0.0.0.0",
			"--port", strconv.Itoa(runtimePort),
			"--served-model-name", m.ID,
		)
		if m.EndpointKey != "" {
			args = append(args, "--api-key", m.EndpointKey)
		}
		if len(m.ExtraArgs) > 0 {
			args = append(args, m.ExtraArgs...)
		}
		spec.Args = args
		return spec
	}

	spec.Image = defaultVLLMImage
	if m.Image != "" {
		spec.Image = m.Image
	}
	spec.Entrypoint = []string{"vllm", "serve"}
	args := []string{m.HFRepo}
	if m.Revision != "" {
		args = append(args, "--revision", m.Revision)
	}
	if gpuCount > 0 {
		args = append(args, "--tensor-parallel-size", strconv.Itoa(gpuCount))
	}
	if m.Context > 0 {
		args = append(args, "--max-model-len", strconv.FormatInt(m.Context, 10))
	}
	if m.MaxBatchSize > 0 {
		args = append(args, "--max-num-seqs", strconv.Itoa(m.MaxBatchSize))
	}
	if m.Quantization != "" {
		args = append(args, "--quantization", m.Quantization)
	}
	if m.ToolParser != "" {
		args = append(args, "--enable-auto-tool-choice", "--tool-call-parser", m.ToolParser)
	}
	if m.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", m.ReasoningParser)
	}
	if m.EnableThinking {
		args = append(args, "--default-chat-template-kwargs", `{"enable_thinking":true}`)
	}
	if len(m.GenerationConfig) > 0 {
		generationConfig, _ := json.Marshal(m.GenerationConfig)
		args = append(args, "--override-generation-config", string(generationConfig))
	}
	if len(m.SpeculativeConfig) > 0 {
		speculativeConfig, _ := json.Marshal(m.SpeculativeConfig)
		args = append(args, "--speculative-config", string(speculativeConfig))
	}
	args = append(args,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(runtimePort),
		"--served-model-name", m.ID,
	)
	if m.EndpointKey != "" {
		args = append(args, "--api-key", m.EndpointKey)
	}
	if len(m.ExtraArgs) > 0 {
		args = append(args, m.ExtraArgs...)
	}
	spec.Args = args
	return spec
}

func selfHostedUpstream(m *Model, anthropic bool) (url string, headers map[string][]string, model string) {
	base := strings.TrimRight(m.Endpoint, "/")
	if base == "" {
		return "", nil, m.ID
	}
	headers = map[string][]string{
		"Content-Type": {"application/json"},
	}
	if m.EndpointKey != "" {
		headers["Authorization"] = []string{"Bearer " + m.EndpointKey}
	}
	if anthropic {
		headers["anthropic-version"] = []string{"2023-06-01"}
		return base + "/v1/messages", headers, m.ID
	}
	return base + "/v1/chat/completions", headers, m.ID
}

// probeReady bounds the GET /v1/models check because host.http.do has no default timeout and vLLM
// accepts TCP connections before it finishes loading weights.
func probeReady(do httpDoFunc, callbackID, endpoint, endpointKey string, timeout time.Duration) bool {
	base := strings.TrimRight(endpoint, "/")
	if base == "" {
		return false
	}
	if timeout <= 0 {
		timeout = readinessTimeout
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	headers := map[string][]string{}
	if endpointKey != "" {
		headers["Authorization"] = []string{"Bearer " + endpointKey}
	}
	resp, err := do(ctx, callbackID, "GET", base+"/v1/models", headers, nil)
	return err == nil && resp != nil && resp.StatusCode == http.StatusOK
}

type readinessCache struct {
	mu      sync.Mutex
	readyAt map[string]time.Time
	ttl     time.Duration
}

func (c *readinessCache) check(do httpDoFunc, callbackID, deployID, endpoint, endpointKey string) bool {
	ttl := c.ttl
	if ttl <= 0 {
		ttl = readinessCacheTTL
	}
	c.mu.Lock()
	if at, ok := c.readyAt[deployID]; ok && time.Since(at) < ttl {
		c.mu.Unlock()
		return true
	}
	c.mu.Unlock()

	if !probeReady(do, callbackID, endpoint, endpointKey, readinessTimeout) {
		return false
	}

	c.mu.Lock()
	if c.readyAt == nil {
		c.readyAt = map[string]time.Time{}
	}
	c.readyAt[deployID] = time.Now()
	c.mu.Unlock()
	return true
}

func (c *readinessCache) drop(deployID string) {
	c.mu.Lock()
	delete(c.readyAt, deployID)
	c.mu.Unlock()
}

func (c *readinessCache) reset() {
	c.mu.Lock()
	clear(c.readyAt)
	c.mu.Unlock()
}
