package main

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"regexp"
	"slices"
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

var (
	// errReplace tells core to recreate the deployment without marking its GPU failed.
	errReplace = errors.New("replace deployment")
	// errKeepDeployment tells core to keep the deployment and report the start error without marking its GPU failed.
	errKeepDeployment = errors.New("keep deployment")
)

type startDispositionError struct {
	err    error
	target error
}

func (e *startDispositionError) Error() string   { return e.err.Error() }
func (e *startDispositionError) Unwrap() []error { return []error{e.err, e.target} }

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

func lookupProvider(id string) (provider, error) {
	providersMu.RLock()
	p, ok := providersByID[id]
	providersMu.RUnlock()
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

type providerHTTPError struct {
	providerID string
	status     int
	message    string
	body       []byte
}

func (e *providerHTTPError) Error() string {
	return fmt.Sprintf("%s %d: %s", e.providerID, e.status, e.message)
}

func providerError(providerID string, status int, body []byte) error {
	message := strings.TrimSpace(string(body))
	if len(message) > 300 {
		message = message[:300]
	}
	return &providerHTTPError{providerID: providerID, status: status, message: message, body: body}
}

func isHTTPStatus(err error, status int) bool {
	var httpErr *providerHTTPError
	return errors.As(err, &httpErr) && httpErr.status == status
}

// Strip providerHTTPError on non-4xx create failures so createOn treats them as unknown outcomes.
func classifyCreateError(err error) error {
	var httpErr *providerHTTPError
	if errors.As(err, &httpErr) && (httpErr.status < 400 || httpErr.status >= 500) {
		return errors.New(err.Error())
	}
	return err
}

func classifyStartError(err error) error {
	var httpErr *providerHTTPError
	if !errors.As(err, &httpErr) ||
		httpErr.status == http.StatusConflict ||
		httpErr.status == http.StatusTooManyRequests ||
		httpErr.status >= http.StatusInternalServerError {
		return &startDispositionError{err: err, target: errKeepDeployment}
	}
	return err
}

func missingCredentialError(p provider) error {
	return fmt.Errorf("%s API key not configured", p.label())
}

func bearerAuthHeader(p provider) (map[string][]string, error) {
	key := providerCredential(p.id())
	if key == "" {
		return nil, missingCredentialError(p)
	}
	return map[string][]string{"Authorization": {"Bearer " + key}}, nil
}

func doJSON(do httpDoFunc, providerID, callbackID, method, rawURL string, headers map[string][]string, body, out any) error {
	var raw []byte
	if body != nil {
		var err error
		raw, err = json.Marshal(body)
		if err != nil {
			return fmt.Errorf("marshal %s request: %w", providerID, err)
		}
		headers = maps.Clone(headers)
		if headers == nil {
			headers = map[string][]string{}
		}
		headers["Content-Type"] = []string{"application/json"}
	}

	resp, err := do(context.Background(), callbackID, method, rawURL, headers, raw)
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return providerError(providerID, resp.StatusCode, resp.Body)
	}
	if out != nil {
		if err := json.Unmarshal(resp.Body, out); err != nil {
			return fmt.Errorf("decode %s response: %w", providerID, err)
		}
	}
	return nil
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

func compareGPUPrice(a, b float64) int {
	switch {
	case a <= 0 && b <= 0:
		return 0
	case a <= 0:
		return 1
	case b <= 0:
		return -1
	default:
		return cmp.Compare(a, b)
	}
}

func rankGPUs(wanted []string, catalog []gpuOption, failed map[string]bool) []string {
	price := map[string]float64{}
	for _, option := range catalog {
		if option.Available {
			price[option.Name] = option.USDPerHour
		}
	}

	out := []string{}
	for _, gpu := range wanted {
		if _, ok := price[gpu]; ok && !failed[gpu] {
			out = append(out, gpu)
		}
	}

	slices.SortStableFunc(out, func(a, b string) int {
		return compareGPUPrice(price[a], price[b])
	})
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
	case "downloading", "deploying", "initializing", "stopping":
		return dep.Status
	case "failed":
		return "failed"
	default:
		return dep.Status
	}
}
