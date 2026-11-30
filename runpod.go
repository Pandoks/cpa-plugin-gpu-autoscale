package main

import "errors"

type runPodProvider struct{}

func init() {
	registerProvider(&runPodProvider{})
}

var errRunPodNotImplemented = errors.New("runpod provider not implemented")

func (p *runPodProvider) id() string                          { return providerRunPod }
func (p *runPodProvider) label() string                       { return "RunPod" }
func (p *runPodProvider) coldStart() string                   { return "~5-10 min" }
func (p *runPodProvider) validateCredential(raw string) error { return validateBearerKey(raw) }
func (p *runPodProvider) resetCache()                         {}

func (p *runPodProvider) status(string, []*Model) (map[string]*deployment, error) {
	return nil, errRunPodNotImplemented
}

func (p *runPodProvider) create(string, *Model, string) (*deployment, error) {
	return nil, errRunPodNotImplemented
}

func (p *runPodProvider) start(string, *Model, *deployment) error {
	return errRunPodNotImplemented
}

func (p *runPodProvider) stop(string, *Model, *deployment) error {
	return errRunPodNotImplemented
}

func (p *runPodProvider) remove(string, *Model, string) error {
	return errRunPodNotImplemented
}

func (p *runPodProvider) gpus(string, *Model, bool) ([]gpuOption, error) {
	return nil, errRunPodNotImplemented
}

func (p *runPodProvider) upstream(m *Model, anthropic bool) (string, map[string][]string, string) {
	return selfHostedUpstream(m, anthropic)
}
