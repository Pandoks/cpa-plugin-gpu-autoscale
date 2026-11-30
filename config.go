package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"
)

// pluginConfig is the plugin's own config block under plugins.configs.gpu-autoscale,
// delivered as base64 YAML in every plugin.register / plugin.reconfigure call.
type pluginConfig struct {
	IdleMinutes     int    `yaml:"idle-minutes"`
	StateFile       string `yaml:"state-file"`
	NebiusProjectID string `yaml:"nebius-project-id"`
}

const defaultIdleMinutes = 30

var (
	configMu    sync.RWMutex
	configCache pluginConfig
)

// applyConfigYAML parses the delivered YAML config block and replaces the cache. Missing
// values fall back to defaults. Returns the parsed config.
func applyConfigYAML(yamlBytes []byte) pluginConfig {
	var cfg pluginConfig
	if len(yamlBytes) > 0 {
		_ = yaml.Unmarshal(yamlBytes, &cfg)
	}
	if cfg.IdleMinutes <= 0 {
		cfg.IdleMinutes = defaultIdleMinutes
	}
	cfg.StateFile = strings.TrimSpace(cfg.StateFile)
	if cfg.StateFile == "" {
		cfg.StateFile = defaultStateFile()
	}
	cfg.NebiusProjectID = strings.TrimSpace(cfg.NebiusProjectID)

	configMu.Lock()
	configCache = cfg
	configMu.Unlock()
	return cfg
}

func getConfig() pluginConfig {
	configMu.RLock()
	defer configMu.RUnlock()
	return configCache
}

// Provider credentials are entered on the plugin page and kept in per-provider 0600 files next to
// the state file, not in config.yaml: CPA config fields render as plain text.
var (
	credMu   sync.RWMutex
	credDir  string
	credVals = map[string]string{}
)

func providerCredential(providerID string) string {
	credMu.RLock()
	defer credMu.RUnlock()
	return credVals[providerID]
}

func credentialPath(dir, providerID string) string {
	return filepath.Join(dir, "gpu-autoscale-"+providerID+".key")
}

// loadCredentials reads each registered provider's key file beside stateFile. For DeepInfra, a
// missing new file falls back to the legacy deepinfra-autoscale.key in the same directory.
func loadCredentials(stateFile string) {
	dir := filepath.Dir(stateFile)
	vals := map[string]string{}
	for _, p := range allProviders() {
		id := p.id()
		data, err := os.ReadFile(credentialPath(dir, id))
		if err != nil && errors.Is(err, os.ErrNotExist) && id == providerDeepInfra {
			data, err = os.ReadFile(filepath.Join(dir, "deepinfra-autoscale.key"))
		}
		if err == nil {
			vals[id] = strings.TrimSpace(string(data))
		}
	}
	credMu.Lock()
	credDir, credVals = dir, vals
	credMu.Unlock()
}

// saveProviderCredential persists a provider credential atomically to its new-name 0600 file and
// resets that provider's caches.
func saveProviderCredential(providerID, value string) error {
	credMu.Lock()
	dir := credDir
	if dir == "" {
		dir = filepath.Dir(getConfig().StateFile)
	}
	path := credentialPath(dir, providerID)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		credMu.Unlock()
		return fmt.Errorf("mkdir key dir: %w", err)
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(value+"\n"), 0o600); err != nil {
		credMu.Unlock()
		return fmt.Errorf("write key: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		credMu.Unlock()
		return fmt.Errorf("rename key: %w", err)
	}
	if credVals == nil {
		credVals = map[string]string{}
	}
	credVals[providerID] = value
	credMu.Unlock()
	if p, ok := getProvider(providerID); ok {
		p.resetCache()
	}
	return nil
}

// defaultStateFile resolves the default path for the persisted model set.
func defaultStateFile() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return "gpu-autoscale-state.json"
	}
	return filepath.Join(home, ".cli-proxy-api", "gpu-autoscale-state.json")
}
