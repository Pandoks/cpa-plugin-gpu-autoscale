package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"path"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	runPodAPI             = "https://api.runpod.io/v2"
	runPodProxyPattern    = "https://%s-%d.proxy.runpod.net"
	runPodMinCudaVersion  = "13.0"
	runPodContainerDiskGB = 60
	runPodMinPersistentGB = 10
	runPodPersistentMount = "/workspace"
	runPodNetworkMount    = "/runpod-volume"
)

var runPodCatalogCounts = []int{1, 2, 4, 8}

type runPodCatalogEntry struct {
	gpus      []rpCatalogGPU
	fetchedAt time.Time
}

type runPodProvider struct {
	baseURL      string
	proxyPattern string
	do           httpDoFunc

	ready readinessCache

	cacheMu               sync.Mutex
	catalogCache          map[int]runPodCatalogEntry
	volumeDataCenterCache map[string]string
}

func init() {
	registerProvider(&runPodProvider{
		baseURL:      runPodAPI,
		proxyPattern: runPodProxyPattern,
		do:           httpDo,
	})
}

func (p *runPodProvider) id() string                          { return providerRunPod }
func (p *runPodProvider) label() string                       { return "RunPod" }
func (p *runPodProvider) coldStart() string                   { return "~5-10 min" }
func (p *runPodProvider) validateCredential(raw string) error { return validateBearerKey(raw) }

func (p *runPodProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	return selfHostedUpstream(m, anthropic)
}

func (p *runPodProvider) resetCache() {
	p.cacheMu.Lock()
	clear(p.catalogCache)
	clear(p.volumeDataCenterCache)
	p.cacheMu.Unlock()
	p.ready.reset()
}

type rpCreatePodRequest struct {
	Name          string            `json:"name"`
	Image         string            `json:"image"`
	Entrypoint    []string          `json:"entrypoint,omitempty"`
	Cmd           []string          `json:"cmd,omitempty"`
	Disk          int               `json:"disk"`
	Ports         []string          `json:"ports"`
	Env           map[string]string `json:"env,omitempty"`
	Cloud         string            `json:"cloud"`
	DataCenterIDs []string          `json:"dataCenterIds,omitempty"`
	GPU           rpCreateGPUConfig `json:"gpu"`
	Mounts        *rpMounts         `json:"mounts,omitempty"`
}

type rpCreateGPUConfig struct {
	ID             string `json:"id"`
	Count          int    `json:"count"`
	MinCudaVersion string `json:"minCudaVersion,omitempty"`
}

type rpMounts struct {
	Persistent *rpPersistentMount `json:"persistent,omitempty"`
	Network    []rpNetworkMount   `json:"network,omitempty"`
}

type rpPersistentMount struct {
	Size int    `json:"size"`
	Path string `json:"path"`
}

type rpNetworkMount struct {
	VolumeID string `json:"volumeId"`
	Path     string `json:"path"`
}

type rpPod struct {
	ID        string    `json:"id"`
	Name      string    `json:"name"`
	Status    string    `json:"status"`
	GPU       *rpPodGPU `json:"gpu"`
	CreatedAt string    `json:"createdAt"`
	StartedAt string    `json:"startedAt"`
}

type rpPodGPU struct {
	ID    string `json:"id"`
	Count int    `json:"count"`
}

type rpListPodsResponse struct {
	Pods       []rpPod      `json:"pods"`
	Pagination rpPagination `json:"pagination"`
}

type rpPagination struct {
	NextCursor  string `json:"nextCursor"`
	HasNextPage bool   `json:"hasNextPage"`
}

type rpCatalogGPU struct {
	ID           string                     `json:"id"`
	Name         string                     `json:"name"`
	Manufacturer string                     `json:"manufacturer"`
	Memory       int                        `json:"memory"`
	Secure       bool                       `json:"secure"`
	Price        rpGPUPrice                 `json:"price"`
	MaxCount     rpGPUMaxCount              `json:"maxCount"`
	Availability string                     `json:"availability"`
	DataCenters  []rpDataCenterAvailability `json:"dataCenters"`
}

type rpGPUPrice struct {
	Secure float64 `json:"secure"`
}

type rpGPUMaxCount struct {
	Secure int `json:"secure"`
}

type rpDataCenterAvailability struct {
	ID           string `json:"id"`
	Availability string `json:"availability"`
}

type rpListGPUsResponse struct {
	GPUs []rpCatalogGPU `json:"gpus"`
}

type rpNetworkVolume struct {
	ID         string `json:"id"`
	DataCenter string `json:"dataCenter"`
}

func (p *runPodProvider) authHeaders(jsonBody bool) (map[string][]string, error) {
	key := providerCredential(providerRunPod)
	if key == "" {
		return nil, missingCredentialError(p)
	}
	headers := map[string][]string{
		"Authorization": {"Bearer " + key},
	}
	if jsonBody {
		headers["Content-Type"] = []string{"application/json"}
	}
	return headers, nil
}

func (p *runPodProvider) podEndpoint(podID string) string {
	if podID == "" {
		return ""
	}
	return fmt.Sprintf(p.proxyPattern, podID, runtimePort)
}

func (p *runPodProvider) deploymentFromPod(callbackID string, m *Model, pod *rpPod, probe bool) *deployment {
	if pod == nil || pod.Status == "TERMINATED" {
		if pod != nil && pod.ID != "" {
			p.ready.drop(pod.ID)
		}
		return nil
	}

	endpoint := p.podEndpoint(pod.ID)
	var status, failReason string
	switch pod.Status {
	case "PROVISIONING", "STARTING":
		p.ready.drop(pod.ID)
		status = "deploying"
	case "RUNNING":
		if probe && p.ready.check(p.do, callbackID, pod.ID, endpoint, m.EndpointKey) {
			status = "running"
		} else {
			status = "initializing"
		}
	case "EXITED":
		p.ready.drop(pod.ID)
		status = "stopped"
	case "ERROR":
		p.ready.drop(pod.ID)
		status = "failed"
		failReason = "pod error"
	default:
		status = strings.ToLower(pod.Status)
	}

	var updatedAt int64
	if t, err := time.Parse(time.RFC3339, pod.StartedAt); err == nil {
		updatedAt = t.Unix()
	} else if t, err := time.Parse(time.RFC3339, pod.CreatedAt); err == nil {
		updatedAt = t.Unix()
	}

	gpu := ""
	if pod.GPU != nil && pod.GPU.ID != "" && pod.GPU.Count > 0 {
		gpu = fmt.Sprintf("%dx%s", pod.GPU.Count, pod.GPU.ID)
	}

	return &deployment{
		ID:         pod.ID,
		Name:       pod.Name,
		Status:     status,
		FailReason: failReason,
		UpdatedAt:  updatedAt,
		Endpoint:   endpoint,
		GPU:        gpu,
	}
}

func (p *runPodProvider) getPod(callbackID string, headers map[string][]string, podID string) (*rpPod, error) {
	resp, err := p.do(context.Background(), callbackID, "GET", p.baseURL+"/pods/"+url.PathEscape(podID), headers, nil)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil, nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, providerError(providerRunPod, resp.StatusCode, resp.Body)
	}
	var pod rpPod
	if err := json.Unmarshal(resp.Body, &pod); err != nil {
		return nil, fmt.Errorf("decode runpod pod: %w", err)
	}
	return &pod, nil
}

func (p *runPodProvider) listPods(callbackID string, headers map[string][]string) ([]rpPod, error) {
	var all []rpPod
	cursor := ""
	for {
		endpoint := p.baseURL + "/pods"
		if cursor != "" {
			endpoint += "?cursor=" + url.QueryEscape(cursor)
		}
		resp, err := p.do(context.Background(), callbackID, "GET", endpoint, headers, nil)
		if err != nil {
			return nil, err
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, providerError(providerRunPod, resp.StatusCode, resp.Body)
		}
		var page rpListPodsResponse
		if err := json.Unmarshal(resp.Body, &page); err != nil {
			return nil, fmt.Errorf("decode runpod pod list: %w", err)
		}
		all = append(all, page.Pods...)
		if !page.Pagination.HasNextPage || page.Pagination.NextCursor == "" || page.Pagination.NextCursor == cursor {
			break
		}
		cursor = page.Pagination.NextCursor
	}
	return all, nil
}

func (p *runPodProvider) status(callbackID string, models []*Model) (map[string]*deployment, error) {
	headers, err := p.authHeaders(false)
	if err != nil {
		return nil, err
	}

	out := make(map[string]*deployment, len(models))
	var byName []*Model

	for _, m := range models {
		if m.DeployID != "" {
			pod, err := p.getPod(callbackID, headers, m.DeployID)
			if err != nil {
				return nil, err
			}
			if pod == nil {
				p.ready.drop(m.DeployID)
				continue
			}
			if dep := p.deploymentFromPod(callbackID, m, pod, true); dep != nil {
				out[m.ID] = dep
			}
		} else if m.DeployName != "" {
			byName = append(byName, m)
		}
	}

	if len(byName) == 0 {
		return out, nil
	}

	pods, err := p.listPods(callbackID, headers)
	if err != nil {
		return nil, err
	}
	for _, m := range byName {
		for i := range pods {
			if pods[i].Name == m.DeployName && pods[i].Status != "TERMINATED" {
				if dep := p.deploymentFromPod(callbackID, m, &pods[i], true); dep != nil {
					out[m.ID] = dep
				}
				break
			}
		}
	}
	return out, nil
}

func (p *runPodProvider) volumeDataCenter(callbackID string, headers map[string][]string, volumeID string) (string, error) {
	p.cacheMu.Lock()
	if dataCenter, ok := p.volumeDataCenterCache[volumeID]; ok {
		p.cacheMu.Unlock()
		return dataCenter, nil
	}
	p.cacheMu.Unlock()

	resp, err := p.do(context.Background(), callbackID, "GET", p.baseURL+"/network-volumes/"+url.PathEscape(volumeID), headers, nil)
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", providerError(providerRunPod, resp.StatusCode, resp.Body)
	}
	var volume rpNetworkVolume
	if err := json.Unmarshal(resp.Body, &volume); err != nil {
		return "", fmt.Errorf("decode runpod network volume: %w", err)
	}
	if volume.DataCenter == "" {
		return "", fmt.Errorf("runpod network volume %q has no data center", volumeID)
	}

	p.cacheMu.Lock()
	if p.volumeDataCenterCache == nil {
		p.volumeDataCenterCache = map[string]string{}
	}
	p.volumeDataCenterCache[volumeID] = volume.DataCenter
	p.cacheMu.Unlock()
	return volume.DataCenter, nil
}

func (p *runPodProvider) create(callbackID string, m *Model, gpu string) (*deployment, error) {
	headers, err := p.authHeaders(true)
	if err != nil {
		return nil, err
	}
	gpuID, count, err := parseGPU(gpu)
	if err != nil {
		return nil, err
	}

	name := m.DeployName
	if name == "" {
		name = deploymentName(m.ID, time.Now())
	}

	var (
		cacheDir      string
		diskGB        int
		mounts        *rpMounts
		dataCenterIDs []string
	)
	if m.Volume != "" {
		getHeaders := map[string][]string{"Authorization": headers["Authorization"]}
		dataCenter, err := p.volumeDataCenter(callbackID, getHeaders, m.Volume)
		if err != nil {
			return nil, err
		}
		dataCenterIDs = []string{dataCenter}
		diskGB = m.DiskGB
		cacheDir = path.Join(runPodNetworkMount, ".cache")
		mounts = &rpMounts{
			Network: []rpNetworkMount{{VolumeID: m.Volume, Path: runPodNetworkMount}},
		}
	} else {
		// Weights live on the host-local persistent volume; container disk only holds the unpacked image.
		diskGB = runPodContainerDiskGB
		cacheDir = path.Join(runPodPersistentMount, ".cache")
		mounts = &rpMounts{
			Persistent: &rpPersistentMount{
				Size: max(m.DiskGB, runPodMinPersistentGB),
				Path: runPodPersistentMount,
			},
		}
	}

	spec := buildRuntime(m, count, cacheDir)
	reqBody := rpCreatePodRequest{
		Name:          name,
		Image:         spec.Image,
		Entrypoint:    spec.Entrypoint,
		Cmd:           spec.Args,
		Disk:          diskGB,
		Ports:         []string{strconv.Itoa(runtimePort) + "/http"},
		Env:           spec.Env,
		Cloud:         "SECURE",
		DataCenterIDs: dataCenterIDs,
		GPU: rpCreateGPUConfig{
			ID:             gpuID,
			Count:          count,
			MinCudaVersion: runPodMinCudaVersion,
		},
		Mounts: mounts,
	}

	rawBody, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal runpod create pod: %w", err)
	}
	resp, err := p.do(context.Background(), callbackID, "POST", p.baseURL+"/pods", headers, rawBody)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, providerError(providerRunPod, resp.StatusCode, resp.Body)
	}
	var pod rpPod
	if err := json.Unmarshal(resp.Body, &pod); err != nil {
		return nil, fmt.Errorf("decode runpod create response: %w", err)
	}
	dep := p.deploymentFromPod(callbackID, m, &pod, false)
	if dep == nil {
		return nil, fmt.Errorf("runpod create returned terminated pod %q", pod.ID)
	}
	if dep.GPU == "" {
		dep.GPU = gpu
	}
	return dep, nil
}

func (p *runPodProvider) podAction(callbackID, podID, action string) error {
	headers, err := p.authHeaders(true)
	if err != nil {
		return err
	}
	p.ready.drop(podID)

	body, _ := json.Marshal(struct {
		Action string `json:"action"`
	}{Action: action})
	resp, err := p.do(context.Background(), callbackID, "POST", p.baseURL+"/pods/"+url.PathEscape(podID)+"/action", headers, body)
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		err := providerError(providerRunPod, resp.StatusCode, resp.Body)
		if action == "start" && resp.StatusCode == http.StatusBadRequest {
			// A 400 on start means another tenant took the stopped pod's host GPUs.
			return fmt.Errorf("%w: %w", err, errReplace)
		}
		return err
	}
	return nil
}

func (p *runPodProvider) start(callbackID string, _ *Model, dep *deployment) error {
	return p.podAction(callbackID, dep.ID, "start")
}

func (p *runPodProvider) stop(callbackID string, m *Model, dep *deployment) error {
	if m != nil && m.Volume != "" {
		// Weights live on the network volume, so terminating stops all billing and avoids host pinning.
		return p.remove(callbackID, m, dep.ID)
	}
	return p.podAction(callbackID, dep.ID, "stop")
}

func (p *runPodProvider) remove(callbackID string, _ *Model, deployID string) error {
	headers, err := p.authHeaders(false)
	if err != nil {
		return err
	}
	p.ready.drop(deployID)

	resp, err := p.do(context.Background(), callbackID, "DELETE", p.baseURL+"/pods/"+url.PathEscape(deployID), headers, nil)
	if err != nil {
		return err
	}
	if resp.StatusCode == http.StatusNotFound {
		return nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return providerError(providerRunPod, resp.StatusCode, resp.Body)
	}
	return nil
}

func (p *runPodProvider) catalogForCount(callbackID string, headers map[string][]string, count int, fresh bool) ([]rpCatalogGPU, error) {
	if !fresh {
		p.cacheMu.Lock()
		if entry, ok := p.catalogCache[count]; ok && time.Since(entry.fetchedAt) < gpuCacheTTL {
			cached := entry.gpus
			p.cacheMu.Unlock()
			return cached, nil
		}
		p.cacheMu.Unlock()
	}

	query := url.Values{
		"include":        {"AVAILABILITY"},
		"product":        {"POD"},
		"count":          {strconv.Itoa(count)},
		"cloud":          {"SECURE"},
		"minCudaVersion": {runPodMinCudaVersion},
	}
	resp, err := p.do(context.Background(), callbackID, "GET", p.baseURL+"/catalog/gpus?"+query.Encode(), headers, nil)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, providerError(providerRunPod, resp.StatusCode, resp.Body)
	}
	var parsed rpListGPUsResponse
	if err := json.Unmarshal(resp.Body, &parsed); err != nil {
		return nil, fmt.Errorf("decode runpod gpu catalog: %w", err)
	}

	p.cacheMu.Lock()
	if p.catalogCache == nil {
		p.catalogCache = map[int]runPodCatalogEntry{}
	}
	p.catalogCache[count] = runPodCatalogEntry{gpus: parsed.GPUs, fetchedAt: time.Now()}
	p.cacheMu.Unlock()
	return parsed.GPUs, nil
}

func (p *runPodProvider) gpus(callbackID string, m *Model, fresh bool) ([]gpuOption, error) {
	headers, err := p.authHeaders(false)
	if err != nil {
		return nil, err
	}

	counts := runPodCatalogCounts
	if m != nil && len(m.GPUs) > 0 {
		if c := distinctGPUCounts(m.GPUs); len(c) > 0 {
			counts = c
		}
	}

	var dataCenter string
	if m != nil && m.Volume != "" {
		dataCenter, err = p.volumeDataCenter(callbackID, headers, m.Volume)
		if err != nil {
			return nil, err
		}
	}

	out := []gpuOption{}
	for _, count := range counts {
		catalog, err := p.catalogForCount(callbackID, headers, count, fresh)
		if err != nil {
			return nil, err
		}
		for _, g := range catalog {
			if !g.Secure || g.MaxCount.Secure < count {
				continue
			}
			if g.Manufacturer != "" && g.Manufacturer != "NVIDIA" {
				continue
			}
			available := g.Availability != "" && g.Availability != "NONE"
			if dataCenter != "" {
				available = dataCenterAvailable(g.DataCenters, dataCenter)
			}
			label := ""
			if g.Name != "" {
				label = fmt.Sprintf("%dx %s", count, g.Name)
			}
			out = append(out, gpuOption{
				Name:       fmt.Sprintf("%dx%s", count, g.ID),
				Label:      label,
				MemoryGB:   g.Memory * count,
				USDPerHour: math.Round(g.Price.Secure*float64(count)*1e4) / 1e4,
				Available:  available,
			})
		}
	}
	return out, nil
}

func distinctGPUCounts(gpus []string) []int {
	seen := map[int]bool{}
	var counts []int
	for _, spec := range gpus {
		if _, n, err := parseGPU(spec); err == nil && !seen[n] {
			seen[n] = true
			counts = append(counts, n)
		}
	}
	slices.Sort(counts)
	return counts
}

func dataCenterAvailable(dataCenters []rpDataCenterAvailability, dataCenter string) bool {
	for _, entry := range dataCenters {
		if entry.ID == dataCenter {
			return entry.Availability != "" && entry.Availability != "NONE"
		}
	}
	return false
}
