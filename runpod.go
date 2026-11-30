package main

import (
	"cmp"
	"errors"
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
	gpus      []runPodCatalogGPU
	fetchedAt time.Time
}

type runPodPod struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Status string `json:"status"`
	GPU    *struct {
		ID    string `json:"id"`
		Count int    `json:"count"`
	} `json:"gpu"`
	CreatedAt string `json:"createdAt"`
	StartedAt string `json:"startedAt"`
}

type runPodCatalogGPU struct {
	ID           string `json:"id"`
	Name         string `json:"name"`
	Manufacturer string `json:"manufacturer"`
	Memory       int    `json:"memory"`
	Secure       bool   `json:"secure"`
	Price        struct {
		Secure float64 `json:"secure"`
	} `json:"price"`
	MaxCount struct {
		Secure int `json:"secure"`
	} `json:"maxCount"`
	Availability string `json:"availability"`
	DataCenters  []struct {
		ID           string `json:"id"`
		Availability string `json:"availability"`
	} `json:"dataCenters"`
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

// Empty callback id keeps endpoint keys in pod commands out of CPA request logs.
func (p *runPodProvider) doJSON(method, endpointPath string, reqBody, out any) error {
	headers, err := bearerAuthHeader(p)
	if err != nil {
		return err
	}
	return doJSON(p.do, providerRunPod, "", method, p.baseURL+endpointPath, headers, reqBody, out)
}

func (p *runPodProvider) deploymentFromPod(m *Model, pod *runPodPod, probe bool) *deployment {
	if pod.Status != "RUNNING" && pod.ID != "" {
		p.ready.drop(pod.ID)
	}
	if pod.Status == "TERMINATED" {
		return nil
	}

	endpoint := ""
	if pod.ID != "" {
		endpoint = fmt.Sprintf(p.proxyPattern, pod.ID, runtimePort)
	}

	var status, failReason string
	switch pod.Status {
	case "PROVISIONING", "STARTING":
		status = "deploying"
	case "RUNNING":
		if probe && p.ready.check(p.do, pod.ID, endpoint, m.EndpointKey) {
			status = "running"
		} else {
			status = "initializing"
		}
	case "EXITED":
		status = "stopped"
	case "ERROR":
		status = "failed"
		failReason = "pod error"
	default:
		status = strings.ToLower(pod.Status)
	}

	var updatedAt int64
	if parsed, err := time.Parse(time.RFC3339, pod.StartedAt); err == nil {
		updatedAt = parsed.Unix()
	} else if parsed, err := time.Parse(time.RFC3339, pod.CreatedAt); err == nil {
		updatedAt = parsed.Unix()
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

func (p *runPodProvider) getPod(podID string) (*runPodPod, error) {
	var pod runPodPod
	err := p.doJSON("GET", "/pods/"+url.PathEscape(podID), nil, &pod)
	if isHTTPStatus(err, http.StatusNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &pod, nil
}

func (p *runPodProvider) listPods() ([]runPodPod, error) {
	var all []runPodPod
	cursor := ""
	for {
		endpointPath := "/pods"
		if cursor != "" {
			endpointPath += "?cursor=" + url.QueryEscape(cursor)
		}
		var page struct {
			Pods       []runPodPod `json:"pods"`
			Pagination struct {
				NextCursor  string `json:"nextCursor"`
				HasNextPage bool   `json:"hasNextPage"`
			} `json:"pagination"`
		}
		if err := p.doJSON("GET", endpointPath, nil, &page); err != nil {
			return nil, err
		}
		all = append(all, page.Pods...)
		if !page.Pagination.HasNextPage || page.Pagination.NextCursor == "" || page.Pagination.NextCursor == cursor {
			break
		}
		cursor = page.Pagination.NextCursor
	}
	return all, nil
}

func (p *runPodProvider) status(_ string, models []*Model) (map[string]*deployment, error) {
	if providerCredential(providerRunPod) == "" {
		return nil, missingCredentialError(p)
	}

	out := make(map[string]*deployment, len(models))
	var byName []*Model

	for _, m := range models {
		if m.DeployID != "" {
			if p.ready.isReady(m.DeployID) {
				out[m.ID] = &deployment{
					ID:       m.DeployID,
					Name:     m.DeployName,
					Status:   "running",
					Endpoint: cmp.Or(m.Endpoint, fmt.Sprintf(p.proxyPattern, m.DeployID, runtimePort)),
					GPU:      m.GPU,
				}
				continue
			}

			pod, err := p.getPod(m.DeployID)
			if err != nil {
				return nil, err
			}
			if pod == nil {
				p.ready.drop(m.DeployID)
				continue
			}
			if dep := p.deploymentFromPod(m, pod, true); dep != nil {
				out[m.ID] = dep
			}
		} else if m.DeployName != "" {
			byName = append(byName, m)
		}
	}

	if len(byName) == 0 {
		return out, nil
	}

	pods, err := p.listPods()
	if err != nil {
		return nil, err
	}
	for _, m := range byName {
		for i := range pods {
			if pods[i].Name == m.DeployName && pods[i].Status != "TERMINATED" {
				if dep := p.deploymentFromPod(m, &pods[i], true); dep != nil {
					out[m.ID] = dep
				}
				break
			}
		}
	}
	return out, nil
}

func (p *runPodProvider) volumeDataCenter(volumeID string) (string, error) {
	p.cacheMu.Lock()
	if dataCenter, ok := p.volumeDataCenterCache[volumeID]; ok {
		p.cacheMu.Unlock()
		return dataCenter, nil
	}
	p.cacheMu.Unlock()

	var volume struct {
		DataCenter string `json:"dataCenter"`
	}
	if err := p.doJSON("GET", "/network-volumes/"+url.PathEscape(volumeID), nil, &volume); err != nil {
		return "", err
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

func (p *runPodProvider) create(_ string, m *Model, gpu string) (*deployment, error) {
	if providerCredential(providerRunPod) == "" {
		return nil, missingCredentialError(p)
	}
	gpuID, count, err := parseGPU(gpu)
	if err != nil {
		return nil, err
	}

	var (
		cacheDir      string
		diskGB        int
		mounts        map[string]any
		dataCenterIDs []string
	)
	if m.Volume != "" {
		dataCenter, err := p.volumeDataCenter(m.Volume)
		if err != nil {
			return nil, err
		}
		dataCenterIDs = []string{dataCenter}
		diskGB = m.DiskGB
		cacheDir = path.Join(runPodNetworkMount, ".cache")
		mounts = map[string]any{
			"network": []map[string]any{{"volumeId": m.Volume, "path": runPodNetworkMount}},
		}
	} else {
		// Weights live on the host-local persistent volume; container disk only holds the unpacked image.
		diskGB = runPodContainerDiskGB
		cacheDir = path.Join(runPodPersistentMount, ".cache")
		mounts = map[string]any{
			"persistent": map[string]any{
				"size": max(m.DiskGB, runPodMinPersistentGB),
				"path": runPodPersistentMount,
			},
		}
	}

	spec := buildRuntime(m, count, cacheDir, m.EndpointKey)
	payload := map[string]any{
		"name":   m.DeployName,
		"image":  spec.Image,
		"disk":   diskGB,
		"ports":  []string{strconv.Itoa(runtimePort) + "/http"},
		"cloud":  "SECURE",
		"mounts": mounts,
		"gpu": map[string]any{
			"id":             gpuID,
			"count":          count,
			"minCudaVersion": runPodMinCudaVersion,
		},
	}
	if len(spec.Entrypoint) > 0 {
		payload["entrypoint"] = spec.Entrypoint
	}
	if len(spec.Args) > 0 {
		payload["cmd"] = spec.Args
	}
	if len(spec.Env) > 0 {
		payload["env"] = spec.Env
	}
	if len(dataCenterIDs) > 0 {
		payload["dataCenterIds"] = dataCenterIDs
	}

	var pod runPodPod
	if err := p.doJSON("POST", "/pods", payload, &pod); err != nil {
		var httpErr *providerHTTPError
		if errors.As(err, &httpErr) && (httpErr.status < 400 || httpErr.status >= 500) {
			return nil, errors.New(err.Error())
		}
		return nil, err
	}

	dep := p.deploymentFromPod(m, &pod, false)
	if dep == nil {
		return nil, fmt.Errorf("runpod create returned terminated pod %q", pod.ID)
	}
	if dep.GPU == "" {
		dep.GPU = gpu
	}
	return dep, nil
}

func (p *runPodProvider) podAction(podID, action string) error {
	if providerCredential(providerRunPod) == "" {
		return missingCredentialError(p)
	}
	p.ready.drop(podID)

	err := p.doJSON("POST", "/pods/"+url.PathEscape(podID)+"/action", map[string]string{"action": action}, nil)
	if err == nil || action != "start" {
		return err
	}

	var httpErr *providerHTTPError
	if !errors.As(err, &httpErr) {
		return &startDispositionError{err: err, target: errKeepDeployment}
	}
	switch {
	case httpErr.status == http.StatusBadRequest:
		// A 400 on start means another tenant took the stopped pod's host GPUs.
		return &startDispositionError{err: err, target: errReplace}
	case httpErr.status == http.StatusConflict || httpErr.status == http.StatusTooManyRequests || httpErr.status >= http.StatusInternalServerError:
		return &startDispositionError{err: err, target: errKeepDeployment}
	default:
		return err
	}
}

func (p *runPodProvider) start(_ string, _ *Model, dep *deployment) error {
	return p.podAction(dep.ID, "start")
}

func (p *runPodProvider) stop(callbackID string, m *Model, dep *deployment) error {
	if m.Volume != "" {
		// Weights live on the network volume, so terminating stops all billing and avoids host pinning.
		return p.remove(callbackID, m, dep.ID)
	}
	return p.podAction(dep.ID, "stop")
}

func (p *runPodProvider) remove(_ string, _ *Model, deployID string) error {
	if providerCredential(providerRunPod) == "" {
		return missingCredentialError(p)
	}
	p.ready.drop(deployID)

	err := p.doJSON("DELETE", "/pods/"+url.PathEscape(deployID), nil, nil)
	if isHTTPStatus(err, http.StatusNotFound) {
		return nil
	}
	return err
}

func (p *runPodProvider) catalogForCount(count int, fresh bool) ([]runPodCatalogGPU, error) {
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
	var parsed struct {
		GPUs []runPodCatalogGPU `json:"gpus"`
	}
	if err := p.doJSON("GET", "/catalog/gpus?"+query.Encode(), nil, &parsed); err != nil {
		return nil, err
	}

	p.cacheMu.Lock()
	if p.catalogCache == nil {
		p.catalogCache = map[int]runPodCatalogEntry{}
	}
	p.catalogCache[count] = runPodCatalogEntry{gpus: parsed.GPUs, fetchedAt: time.Now()}
	p.cacheMu.Unlock()
	return parsed.GPUs, nil
}

func (p *runPodProvider) gpus(_ string, m *Model, fresh bool) ([]gpuOption, error) {
	if providerCredential(providerRunPod) == "" {
		return nil, missingCredentialError(p)
	}

	counts := runPodCatalogCounts
	if m != nil && len(m.GPUs) > 0 {
		if distinct := distinctGPUCounts(m.GPUs); len(distinct) > 0 {
			counts = distinct
		}
	}

	var dataCenter string
	if m != nil && m.Volume != "" {
		var err error
		dataCenter, err = p.volumeDataCenter(m.Volume)
		if err != nil {
			return nil, err
		}
	}

	out := []gpuOption{}
	for _, count := range counts {
		catalog, err := p.catalogForCount(count, fresh)
		if err != nil {
			return nil, err
		}

		for _, gpu := range catalog {
			if !gpu.Secure || gpu.MaxCount.Secure < count {
				continue
			}
			if gpu.Manufacturer != "" && gpu.Manufacturer != "NVIDIA" {
				continue
			}

			available := gpu.Availability != "" && gpu.Availability != "NONE"
			if dataCenter != "" {
				available = false
				for _, entry := range gpu.DataCenters {
					if entry.ID == dataCenter {
						available = entry.Availability != "" && entry.Availability != "NONE"
						break
					}
				}
			}

			label := ""
			if gpu.Name != "" {
				label = fmt.Sprintf("%dx %s", count, gpu.Name)
			}

			out = append(out, gpuOption{
				Name:       fmt.Sprintf("%dx%s", count, gpu.ID),
				Label:      label,
				MemoryGB:   gpu.Memory * count,
				USDPerHour: math.Round(gpu.Price.Secure*float64(count)*1e4) / 1e4,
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
		if _, count, err := parseGPU(spec); err == nil && !seen[count] {
			seen[count] = true
			counts = append(counts, count)
		}
	}
	slices.Sort(counts)
	return counts
}
