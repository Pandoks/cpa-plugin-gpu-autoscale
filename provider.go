package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

const (
	providerDeepInfra = "deepinfra"
	providerRunPod    = "runpod"
	providerNebius    = "nebius"

	gpuCacheTTL = 5 * time.Minute
)

// errReplace signals that a stopped deployment cannot restart in place and must be removed and
// recreated without marking its GPU failed.
var errReplace = errors.New("replace deployment")

type httpDoFunc func(ctx context.Context, callbackID, method, url string, headers map[string][]string, body []byte) (*pluginapi.HTTPResponse, error)

type deployment struct {
	ID         string
	Name       string
	Status     string
	FailReason string
	UpdatedAt  int64
	Endpoint   string
	GPU        string
}

func (d *deployment) stopped() bool {
	return d.Status == "stopped"
}

func (d *deployment) startFailed(startedAt int64) bool {
	return d.stopped() && d.FailReason != "" && startedAt > 0 && d.UpdatedAt >= startedAt
}

type gpuOption struct {
	Name       string  `json:"name"`
	Label      string  `json:"label,omitempty"`
	MemoryGB   int     `json:"memory_gb,omitempty"`
	USDPerHour float64 `json:"usd_per_hour"`
	Available  bool    `json:"available"`
}

type provider interface {
	id() string
	label() string
	status(callbackID string, models []*Model) (map[string]*deployment, error)
	create(callbackID string, m *Model, gpu string) (*deployment, error)
	start(callbackID string, m *Model, dep *deployment) error
	stop(callbackID string, m *Model, dep *deployment) error
	remove(callbackID string, m *Model, deployID string) error
	gpus(callbackID string, m *Model, fresh bool) ([]gpuOption, error)
	upstream(m *Model, anthropic bool) (url string, headers map[string][]string, model string)
	coldStart() string
	validateCredential(raw string) error
	resetCache()
}

var (
	providersMu   sync.RWMutex
	providersByID = map[string]provider{}
	providerOrder []string
)

func registerProvider(p provider) {
	providersMu.Lock()
	defer providersMu.Unlock()
	id := p.id()
	if _, exists := providersByID[id]; !exists {
		providerOrder = append(providerOrder, id)
	}
	providersByID[id] = p
}

func getProvider(id string) (provider, bool) {
	providersMu.RLock()
	defer providersMu.RUnlock()
	p, ok := providersByID[id]
	return p, ok
}

func lookupProvider(id string) (provider, error) {
	p, ok := getProvider(id)
	if !ok {
		return nil, fmt.Errorf("unknown provider %q", id)
	}
	return p, nil
}

func allProviders() []provider {
	providersMu.RLock()
	defer providersMu.RUnlock()
	out := make([]provider, 0, len(providerOrder))
	for _, id := range providerOrder {
		if p, ok := providersByID[id]; ok {
			out = append(out, p)
		}
	}
	return out
}

func providerError(providerID string, status int, body []byte) error {
	msg := strings.TrimSpace(string(body))
	if len(msg) > 300 {
		msg = msg[:300]
	}
	return fmt.Errorf("%s %d: %s", providerID, status, msg)
}

func missingCredentialError(p provider) error {
	return fmt.Errorf("%s API key not configured", p.label())
}

func validateBearerKey(raw string) error {
	key := strings.TrimSpace(raw)
	if key == "" || strings.ContainsAny(key, " \t\r\n") {
		return fmt.Errorf("invalid API key")
	}
	return nil
}

var deploymentNameUnsafe = regexp.MustCompile(`[^a-z0-9-]+`)

// DeepInfra reserves a deleted deployment's name, so every create gets a fresh timestamped name.
func deploymentName(id string, now time.Time) string {
	base := strings.Trim(deploymentNameUnsafe.ReplaceAllString(strings.ToLower(id), "-"), "-")
	return base + "-" + strconv.FormatInt(now.Unix(), 36)
}

func randomEndpointKey() string {
	var raw [32]byte
	_, _ = rand.Read(raw[:])
	return hex.EncodeToString(raw[:])
}

// rankGPUs orders wanted GPUs that are available and not recently failed, cheapest first (stable).
func rankGPUs(wanted []string, catalog []gpuOption, failed map[string]bool) []string {
	price := map[string]float64{}
	for _, g := range catalog {
		if g.Available {
			price[g.Name] = g.USDPerHour
		}
	}
	out := []string{}
	for _, gpu := range wanted {
		if _, ok := price[gpu]; ok && !failed[gpu] {
			out = append(out, gpu)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return price[out[i]] < price[out[j]] })
	return out
}

func dashboardStatus(dep *deployment) string {
	if dep == nil {
		return "scaled-to-zero"
	}
	switch dep.Status {
	case "running":
		return "running"
	case "stopped":
		return "scaled-to-zero"
	case "downloading", "deploying", "initializing":
		return dep.Status
	case "failed":
		return "failed"
	default:
		return dep.Status
	}
}
