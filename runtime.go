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

	runtimePort           = 8000
	readinessTimeout      = 5 * time.Second
	readinessCacheTTL     = 15 * time.Second
	readinessFailCacheTTL = 5 * time.Second
)

type runtimeSpec struct {
	Image      string
	Entrypoint []string
	Args       []string
	Env        map[string]string
}

func buildRuntime(m *Model, gpuCount int, cacheDir, apiKey string) runtimeSpec {
	runtime := m.Runtime
	if runtime == "" {
		runtime = runtimeVLLM
	}

	var spec runtimeSpec
	if cacheDir != "" {
		spec.Env = map[string]string{
			"HF_HOME": path.Join(cacheDir, "huggingface"),
		}
	}

	isSGLang := runtime == runtimeSGLang
	var (
		args               []string
		tensorParallelFlag string
		contextFlag        string
		batchFlag          string
	)
	if isSGLang {
		spec.Image = defaultSGLangImage
		spec.Entrypoint = []string{"python3", "-m", "sglang.launch_server"}
		args = []string{"--model-path", m.HFRepo}
		tensorParallelFlag, contextFlag, batchFlag = "--tp-size", "--context-length", "--max-running-requests"
	} else {
		spec.Image = defaultVLLMImage
		spec.Entrypoint = []string{"vllm", "serve"}
		args = []string{m.HFRepo}
		tensorParallelFlag, contextFlag, batchFlag = "--tensor-parallel-size", "--max-model-len", "--max-num-seqs"
	}
	if m.Image != "" {
		spec.Image = m.Image
	}

	if m.Revision != "" {
		args = append(args, "--revision", m.Revision)
	}
	if gpuCount > 0 {
		args = append(args, tensorParallelFlag, strconv.Itoa(gpuCount))
	}
	if m.Context > 0 {
		args = append(args, contextFlag, strconv.FormatInt(m.Context, 10))
	}
	if m.MaxBatchSize > 0 {
		args = append(args, batchFlag, strconv.Itoa(m.MaxBatchSize))
	}
	if m.Quantization != "" {
		args = append(args, "--quantization", m.Quantization)
	}
	if m.ToolParser != "" {
		if !isSGLang {
			args = append(args, "--enable-auto-tool-choice")
		}
		args = append(args, "--tool-call-parser", m.ToolParser)
	}
	if m.ReasoningParser != "" {
		args = append(args, "--reasoning-parser", m.ReasoningParser)
	}
	if m.EnableThinking {
		args = append(args, "--default-chat-template-kwargs", `{"enable_thinking":true}`)
	}

	if !isSGLang {
		if len(m.GenerationConfig) > 0 {
			generationConfig, _ := json.Marshal(m.GenerationConfig)
			args = append(args, "--override-generation-config", string(generationConfig))
		}
		if len(m.SpeculativeConfig) > 0 {
			speculativeConfig, _ := json.Marshal(m.SpeculativeConfig)
			args = append(args, "--speculative-config", string(speculativeConfig))
		}
	}

	args = append(args,
		"--host", "0.0.0.0",
		"--port", strconv.Itoa(runtimePort),
		"--served-model-name", m.ID,
	)
	if apiKey != "" {
		args = append(args, "--api-key", apiKey)
	}
	spec.Args = append(args, m.ExtraArgs...)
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

// Bound readiness probes because host.http.do has no timeout and vLLM accepts TCP before loading.
func probeReady(do httpDoFunc, endpoint, endpointKey string) bool {
	base := strings.TrimRight(endpoint, "/")
	if base == "" {
		return false
	}

	ctx, cancel := context.WithTimeout(context.Background(), readinessTimeout)
	defer cancel()

	headers := map[string][]string{}
	if endpointKey != "" {
		headers["Authorization"] = []string{"Bearer " + endpointKey}
	}
	// Empty callback id keeps self-hosted probe traffic out of CPA request logs.
	resp, err := do(ctx, "", "GET", base+"/v1/models", headers, nil)
	return err == nil && resp != nil && resp.StatusCode == http.StatusOK
}

type readinessEntry struct {
	ready bool
	at    time.Time
}

type readinessCache struct {
	mu         sync.Mutex
	generation uint64
	entries    map[string]readinessEntry
}

func (c *readinessCache) isReady(deployID string) bool {
	c.mu.Lock()
	entry, ok := c.entries[deployID]
	c.mu.Unlock()
	return ok && entry.ready && time.Since(entry.at) < readinessCacheTTL
}

func (c *readinessCache) check(do httpDoFunc, deployID, endpoint, endpointKey string) bool {
	c.mu.Lock()
	if entry, ok := c.entries[deployID]; ok {
		ttl := readinessFailCacheTTL
		if entry.ready {
			ttl = readinessCacheTTL
		}
		if time.Since(entry.at) < ttl {
			c.mu.Unlock()
			return entry.ready
		}
	}
	generation := c.generation
	c.mu.Unlock()

	ready := probeReady(do, endpoint, endpointKey)

	c.mu.Lock()
	if c.generation == generation {
		if c.entries == nil {
			c.entries = map[string]readinessEntry{}
		}
		c.entries[deployID] = readinessEntry{ready: ready, at: time.Now()}
	}
	c.mu.Unlock()
	return ready
}

func (c *readinessCache) drop(deployID string) {
	c.mu.Lock()
	c.generation++
	delete(c.entries, deployID)
	c.mu.Unlock()
}

func (c *readinessCache) reset() {
	c.mu.Lock()
	c.generation++
	clear(c.entries)
	c.mu.Unlock()
}
