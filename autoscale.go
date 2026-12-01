package main

import (
	"cmp"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

const (
	gpuRetryAfter     = int64(10 * 60)
	createGracePeriod = int64(2 * 60)
)

var errNoGPU = errors.New("no GPU available")

func findDeployment(callbackID string, p provider, m *Model) (*deployment, error) {
	deps, err := p.status(callbackID, []*Model{m})
	if err != nil {
		return nil, err
	}
	return deps[m.ID], nil
}

func syncDeployment(m *Model, dep *deployment) {
	m.DeployID = cmp.Or(dep.ID, m.DeployID)
	m.DeployName = cmp.Or(dep.Name, m.DeployName)
	m.GPU = cmp.Or(dep.GPU, m.GPU)
	m.Endpoint = cmp.Or(dep.Endpoint, m.Endpoint)
	_ = modelStore.setDeployment(m.ID, m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey)
}

func unlinkDeployment(m *Model) {
	_ = modelStore.setDeployment(m.ID, "", "", "", "", "")
	m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = "", "", "", "", ""
}

// Already-running models bypass the per-id lock so concurrent requests do not serialize.
func ensureRunning(callbackID, id string) (string, error) {
	m, ok := modelStore.get(id)
	if !ok {
		return "", fmt.Errorf("model %q not found", id)
	}
	p, err := lookupProvider(m.Provider)
	if err != nil {
		return "", err
	}

	dep, err := findDeployment(callbackID, p, m)
	if err != nil {
		return "", err
	}

	now := time.Now().Unix()
	if dep != nil && dep.Status == "running" {
		matched, _ := modelStore.setDeploymentIf(
			m.ID, m.DeployID, m.DeployName,
			cmp.Or(dep.ID, m.DeployID), cmp.Or(dep.Name, m.DeployName),
			cmp.Or(dep.GPU, m.GPU), cmp.Or(dep.Endpoint, m.Endpoint), m.EndpointKey,
		)
		if matched {
			modelStore.clearCreateUncertain(m.ID)
			modelStore.markLastRunning(m.ID, now)
			if _, runStart := modelStore.activity(m.ID); runStart == 0 {
				modelStore.markRunning(m.ID, now)
			}
			return "running", nil
		}
	}
	return ensureRunningLocked(callbackID, id)
}

func ensureRunningLocked(callbackID, id string) (string, error) {
	unlock := modelStore.lock(id)
	defer unlock()

	m, ok := modelStore.get(id)
	if !ok {
		return "", fmt.Errorf("model %q was removed", id)
	}
	p, err := lookupProvider(m.Provider)
	if err != nil {
		return "", err
	}
	dep, err := findDeployment(callbackID, p, m)
	if err != nil {
		return "", err
	}
	status, err := transition(callbackID, p, m, dep, time.Now().Unix())
	if err != nil {
		modelStore.setProvisionError(id, err.Error())
	} else {
		modelStore.setProvisionError(id, "")
	}
	return status, err
}

func transition(callbackID string, p provider, m *Model, dep *deployment, now int64) (string, error) {
	if dep == nil {
		if m.DeployID == "" && m.DeployName != "" {
			since := modelStore.createUncertainAt(m.ID)
			if since == 0 {
				since = now
				modelStore.markCreateUncertain(m.ID, now)
			}
			if now-since < createGracePeriod {
				return "deploying", nil
			}
			if modelStore.gpuFailedAt(m.ID, m.GPU) < since {
				modelStore.markGPUFailed(m.ID, m.GPU, now)
			}
		}

		gpus, err := availableGPUs(callbackID, p, m, now)
		if err != nil {
			return "", err
		}
		return createOn(callbackID, p, m, gpus, now)
	}

	modelStore.clearCreateUncertain(m.ID)
	syncDeployment(m, dep)
	_, runStart := modelStore.activity(m.ID)

	switch {
	case dep.Status == "failed":
		failedOn(m, dep, now)
		if delErr := p.remove(callbackID, m, dep.ID); delErr != nil {
			return "", delErr
		}
		unlinkDeployment(m)
		gpus, err := availableGPUs(callbackID, p, m, now)
		if err != nil {
			return "", err
		}
		return createOn(callbackID, p, m, gpus, now)

	case dep.stopped():
		if dep.startFailed(runStart) {
			failedOn(m, dep, now)
			modelStore.clearRunning(m.ID)
		}
		gpus, err := availableGPUs(callbackID, p, m, now)
		if err != nil {
			return "", err
		}
		if len(gpus) == 0 {
			return "", noGPUError(p, m, now) // keep the stopped deployment for when its GPU frees up
		}
		if gpus[0] == m.GPU {
			startErr := p.start(callbackID, m, dep)
			if startErr == nil {
				modelStore.markRunning(m.ID, now)
				return "deploying", nil
			}
			if errors.Is(startErr, errKeepDeployment) {
				hostLog("warn", fmt.Sprintf("gpu-autoscale: start %s on %s deferred: %v", m.ID, m.GPU, startErr))
				return "", startErr
			}
			if errors.Is(startErr, errReplace) {
				hostLog("warn", fmt.Sprintf("gpu-autoscale: start %s on %s needs replacement: %v", m.ID, m.GPU, startErr))
			} else {
				hostLog("warn", fmt.Sprintf("gpu-autoscale: start %s on %s failed: %v", m.ID, m.GPU, startErr))
				modelStore.markGPUFailed(m.ID, m.GPU, now)
				if gpus = gpus[1:]; len(gpus) == 0 {
					return "", noGPUError(p, m, now)
				}
			}
		}
		if delErr := p.remove(callbackID, m, dep.ID); delErr != nil {
			return "", delErr
		}
		unlinkDeployment(m)
		return createOn(callbackID, p, m, gpus, now)

	case dep.Status == "running":
		modelStore.markLastRunning(m.ID, now)
		if runStart == 0 {
			modelStore.markRunning(m.ID, now)
		}
		return "running", nil

	default:
		return dashboardStatus(dep), nil
	}
}

func availableGPUs(callbackID string, p provider, m *Model, now int64) ([]string, error) {
	catalog, err := p.gpus(callbackID, m, true)
	if err != nil {
		return nil, fmt.Errorf("read GPU availability: %w", err)
	}
	return rankGPUs(m.GPUs, catalog, modelStore.recentlyFailed(m.ID, now)), nil
}

func createOn(callbackID string, p provider, m *Model, gpus []string, now int64) (string, error) {
	if len(gpus) == 0 {
		return "", noGPUError(p, m, now)
	}
	var rejected []string
	for i, gpu := range gpus {
		name := deploymentName(m.ID, time.Now().Add(time.Duration(i)*time.Second))
		key := randomEndpointKey()

		// Persist before create so a crash after the provider accepts can still match by name.
		staged := cloneModel(m)
		staged.DeployID, staged.DeployName, staged.GPU, staged.Endpoint, staged.EndpointKey = "", name, gpu, "", key
		if err := modelStore.update(staged); err != nil {
			return "", fmt.Errorf("persist deploy linkage: %w", err)
		}
		m.DeployID, m.DeployName, m.GPU, m.Endpoint, m.EndpointKey = "", name, gpu, "", key

		created, err := p.create(callbackID, m, gpu)
		if err != nil {
			hostLog("warn", fmt.Sprintf("gpu-autoscale: create %s on %s failed: %v", m.ID, gpu, err))
			var httpErr *providerHTTPError
			if !errors.As(err, &httpErr) {
				modelStore.markCreateUncertain(m.ID, now)
				return "", err
			}
			// A concurrent create may have won; adopt a live deployment under the saved name.
			if existing, findErr := findDeployment(callbackID, p, m); findErr == nil && existing != nil {
				return finishCreate(m, existing, now), nil
			}
			rejected = append(rejected, gpu+": "+err.Error())
			continue
		}

		return finishCreate(m, created, now), nil
	}
	modelStore.clearCreateUncertain(m.ID)
	unlinkDeployment(m)
	return "", fmt.Errorf("could not create %s on any of its GPUs: %s", m.ID, strings.Join(rejected, "; "))
}

func finishCreate(m *Model, dep *deployment, now int64) string {
	modelStore.clearCreateUncertain(m.ID)
	syncDeployment(m, dep)
	modelStore.markRunning(m.ID, now)
	if dep.Status == "running" {
		modelStore.markLastRunning(m.ID, now)
	}
	return dashboardStatus(dep)
}

func failedOn(m *Model, dep *deployment, now int64) {
	modelStore.markGPUFailed(m.ID, m.GPU, now)
	hostLog("warn", fmt.Sprintf("gpu-autoscale: %s failed on %s (%s); trying its next GPU", m.ID, m.GPU, dep.FailReason))
}

func noGPUError(p provider, m *Model, now int64) error {
	failed := modelStore.recentlyFailed(m.ID, now)
	var unavailable, failedNames []string
	for _, gpu := range m.GPUs {
		if failed[gpu] {
			failedNames = append(failedNames, gpu)
		} else {
			unavailable = append(unavailable, gpu)
		}
	}
	var parts []string
	if len(unavailable) > 0 {
		parts = append(parts, p.label()+" has none free of "+strings.Join(unavailable, ", "))
	}
	if len(failedNames) > 0 {
		parts = append(parts, fmt.Sprintf("%s just failed to start (retried after %d min)", strings.Join(failedNames, ", "), gpuRetryAfter/60))
	}
	return fmt.Errorf("%w for %s: %s", errNoGPU, m.ID, strings.Join(parts, "; "))
}

func wakeModel(callbackID, id string) error {
	if !modelStore.has(id) {
		return fmt.Errorf("model %q not found", id)
	}
	if _, err := ensureRunning(callbackID, id); err != nil {
		return err
	}
	modelStore.markUsed(id, time.Now().Unix())
	return nil
}

func sleepModel(callbackID, id string) error {
	unlock := modelStore.lock(id)
	defer unlock()

	m, ok := modelStore.get(id)
	if !ok {
		return fmt.Errorf("model %q not found", id)
	}
	p, err := lookupProvider(m.Provider)
	if err != nil {
		return err
	}

	dep, err := findDeployment(callbackID, p, m)
	if err != nil {
		return err
	}
	if dep == nil || dep.stopped() || dep.Status == "stopping" {
		modelStore.clearRunning(id)
		return nil
	}

	if err := p.stop(callbackID, m, dep); err != nil {
		return err
	}
	modelStore.clearRunning(id)
	return nil
}

// Prefer the recorded deploy id so list lag cannot orphan a just-created deployment.
func deleteDeployment(callbackID string, m *Model) error {
	if m.DeployID == "" && m.DeployName == "" {
		return nil
	}
	p, err := lookupProvider(m.Provider)
	if err != nil {
		return err
	}
	if m.DeployID != "" {
		return p.remove(callbackID, m, m.DeployID)
	}
	dep, err := findDeployment(callbackID, p, m)
	if err != nil {
		return err
	}
	if dep == nil {
		return nil
	}
	return p.remove(callbackID, m, dep.ID)
}

// --- idle autoscaler (restartable) ---

var (
	autoscaleMu   sync.Mutex
	autoscaleOn   bool
	autoscaleStop chan struct{}
	autoscaleWG   sync.WaitGroup
)

const autoscaleInterval = 60 * time.Second

func startAutoscaler() {
	autoscaleMu.Lock()
	defer autoscaleMu.Unlock()
	if autoscaleOn {
		return
	}
	autoscaleOn = true
	stop := make(chan struct{})
	autoscaleStop = stop
	autoscaleWG.Add(1)
	go func() {
		defer autoscaleWG.Done()
		ticker := time.NewTicker(autoscaleInterval)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				runIdleSweep()
			}
		}
	}()
}

// stopAutoscaler stops the ticker and waits for its goroutine to fully exit. It is called only from
// the plugin.quiesce RPC handler (host alive), so the goroutine can never run after the plugin's
// .so is detached/unloaded, which would crash.
func stopAutoscaler() {
	autoscaleMu.Lock()
	if !autoscaleOn {
		autoscaleMu.Unlock()
		return
	}
	autoscaleOn = false
	close(autoscaleStop)
	autoscaleMu.Unlock()
	autoscaleWG.Wait()
}

const stuckProvisionLimit = int64(2 * 60 * 60)

func runIdleSweep() {
	defer func() {
		if v := recover(); v != nil {
			hostLog("warn", fmt.Sprintf("gpu-autoscale: idle sweep panic: %v", v))
		}
	}()

	cfg := getConfig()
	models := modelStore.list()
	if len(models) == 0 {
		return
	}
	now := time.Now().Unix()
	idleCutoff := int64(cfg.IdleMinutes) * 60

	byProvider := map[string][]*Model{}
	for _, m := range models {
		byProvider[m.Provider] = append(byProvider[m.Provider], m)
	}

	for providerID, group := range byProvider {
		p, err := lookupProvider(providerID)
		if err != nil {
			continue
		}
		byID, err := p.status("", group)
		if err != nil {
			sweepFallback(p, group, now, idleCutoff)
			continue
		}
		for _, m := range group {
			dep := byID[m.ID]
			if dep == nil {
				continue
			}
			lastUsed, runStart := modelStore.activity(m.ID)

			if (dep.Status == "failed" || dep.startFailed(runStart)) && lastUsed > 0 && now-lastUsed <= idleCutoff {
				if _, err := ensureRunningLocked("", m.ID); err != nil {
					hostLog("warn", fmt.Sprintf("gpu-autoscale: provision %s: %v", m.ID, err))
				}
				continue
			}

			if isProvisioning(dep.Status) {
				since := max(runStart, modelStore.lastRunningAt(m.ID))
				if since == 0 {
					modelStore.markRunning(m.ID, now)
				} else if now-since > stuckProvisionLimit {
					deleteStuck(p, m.ID, dep.ID)
				}
				continue
			}
			if dep.Status != "running" {
				continue
			}

			modelStore.markLastRunning(m.ID, now)

			// Orphan adoption: start the idle clock on a running deployment seen after restart.
			if lastUsed == 0 && runStart == 0 {
				modelStore.markRunning(m.ID, now)
				continue
			}

			if shouldStop(lastUsed, runStart, now, idleCutoff) {
				stopIdle(p, m.ID, dep, idleCutoff)
			}
		}
	}
}

func isProvisioning(status string) bool {
	return status == "deploying" || status == "downloading" || status == "initializing"
}

func deleteStuck(p provider, id, deployID string) {
	unlock := modelStore.lock(id)
	defer unlock()

	m, ok := modelStore.get(id)
	if !ok || m.Provider != p.id() || (m.DeployID != "" && m.DeployID != deployID) {
		return
	}
	_, runStart := modelStore.activity(id)
	since := max(runStart, modelStore.lastRunningAt(id))
	if since == 0 || time.Now().Unix()-since <= stuckProvisionLimit {
		return
	}

	dep, err := findDeployment("", p, m)
	if err != nil || dep == nil || dep.ID != deployID || dep.stopped() || dep.Status == "stopping" {
		return
	}
	if dep.Status == "running" {
		modelStore.markLastRunning(id, time.Now().Unix())
		return
	}

	if err := p.remove("", m, deployID); err == nil {
		unlinkDeployment(m)
		modelStore.clearRunning(id)
		hostLog("warn", fmt.Sprintf("gpu-autoscale: deleted %s, stuck %s for over 2h", id, dep.Status))
	}
}

func shouldStop(lastUsed, runStart, now, idleCutoff int64) bool {
	idle := lastUsed > 0 && now-lastUsed > idleCutoff
	neverUsed := lastUsed == 0 && runStart > 0 && now-runStart > idleCutoff
	return idle || neverUsed
}

func stopIdle(p provider, id string, dep *deployment, idleCutoff int64) {
	unlock := modelStore.lock(id)
	defer unlock()
	m, ok := modelStore.get(id)
	if !ok || m.Provider != p.id() {
		return
	}
	lastUsed, runStart := modelStore.activity(id)
	if !shouldStop(lastUsed, runStart, time.Now().Unix(), idleCutoff) {
		return
	}
	if err := p.stop("", m, dep); err != nil {
		hostLog("warn", fmt.Sprintf("gpu-autoscale: stop %s failed: %v", id, err))
		return
	}
	modelStore.clearRunning(id)
	hostLog("info", fmt.Sprintf("gpu-autoscale: stopped %s (idle)", id))
}

func sweepFallback(p provider, models []*Model, now, idleCutoff int64) {
	hostLog("warn", fmt.Sprintf("gpu-autoscale: %s status failed; stopping idle models by recorded deploy id", p.id()))
	for _, m := range models {
		if m.DeployID == "" {
			continue
		}
		lastUsed, runStart := modelStore.activity(m.ID)
		if runStart == 0 {
			continue
		}
		if shouldStop(lastUsed, runStart, now, idleCutoff) {
			dep := &deployment{ID: m.DeployID, Name: m.DeployName, Endpoint: m.Endpoint, GPU: m.GPU}
			if err := p.stop("", m, dep); err == nil {
				modelStore.clearRunning(m.ID)
			}
		}
	}
}
