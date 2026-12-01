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

// Keep credentials in 0600 files rather than config.yaml, which CPA renders in plain text.
var (
	credentialsMu  sync.RWMutex
	credentialsDir string
	credentials    = map[string]string{}
)

func providerCredential(providerID string) string {
	credentialsMu.RLock()
	defer credentialsMu.RUnlock()
	return credentials[providerID]
}

func credentialPath(dir, providerID string) string {
	return filepath.Join(dir, "gpu-autoscale-"+providerID+".key")
}

func loadCredentials(stateFile string) {
	dir := filepath.Dir(stateFile)
	loaded := map[string]string{}
	for _, p := range allProviders() {
		id := p.id()
		data, err := os.ReadFile(credentialPath(dir, id))
		if err != nil && errors.Is(err, os.ErrNotExist) && id == providerDeepInfra {
			data, err = os.ReadFile(filepath.Join(dir, "deepinfra-autoscale.key"))
		}
		if err == nil {
			loaded[id] = strings.TrimSpace(string(data))
		}
	}

	credentialsMu.Lock()
	credentialsDir, credentials = dir, loaded
	credentialsMu.Unlock()
}

func saveProviderCredential(providerID, value string) error {
	credentialsMu.Lock()
	dir := credentialsDir
	path := credentialPath(dir, providerID)

	if err := os.MkdirAll(dir, 0o755); err != nil {
		credentialsMu.Unlock()
		return fmt.Errorf("mkdir key dir: %w", err)
	}

	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(value+"\n"), 0o600); err != nil {
		credentialsMu.Unlock()
		return fmt.Errorf("write key: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		credentialsMu.Unlock()
		return fmt.Errorf("rename key: %w", err)
	}

	credentials[providerID] = value
	credentialsMu.Unlock()

	if p, err := lookupProvider(providerID); err == nil {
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
