package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

type nebiusProvider struct{}

func init() {
	registerProvider(&nebiusProvider{})
}

var errNebiusNotImplemented = errors.New("nebius provider not implemented")

func (p *nebiusProvider) id() string        { return providerNebius }
func (p *nebiusProvider) label() string     { return "Nebius" }
func (p *nebiusProvider) coldStart() string { return "~5-10 min" }
func (p *nebiusProvider) resetCache()       {}

func (p *nebiusProvider) validateCredential(raw string) error {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || !json.Valid([]byte(trimmed)) {
		return fmt.Errorf("invalid Nebius credentials JSON")
	}
	return nil
}

func (p *nebiusProvider) status(string, []*Model) (map[string]*deployment, error) {
	return nil, errNebiusNotImplemented
}

func (p *nebiusProvider) create(string, *Model, string) (*deployment, error) {
	return nil, errNebiusNotImplemented
}

func (p *nebiusProvider) start(string, *Model, *deployment) error {
	return errNebiusNotImplemented
}

func (p *nebiusProvider) stop(string, *Model, *deployment) error {
	return errNebiusNotImplemented
}

func (p *nebiusProvider) remove(string, *Model, string) error {
	return errNebiusNotImplemented
}

func (p *nebiusProvider) gpus(string, *Model, bool) ([]gpuOption, error) {
	return nil, errNebiusNotImplemented
}

func (p *nebiusProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	return selfHostedUpstream(m, anthropic)
}
