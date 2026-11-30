# cpa-plugin-gpu-autoscale

A [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) plugin that serves your **own Hugging Face weights** on [DeepInfra](https://deepinfra.com) dedicated deployments, [RunPod](https://www.runpod.io) dedicated pods, or [Nebius](https://nebius.com) Serverless AI Endpoints and autoscales them, so you pay for GPUs only while a model is actually in use. Each model is assigned to one provider: DeepInfra uses its managed vLLM deploy API, while RunPod and Nebius run a vLLM or SGLang container started by the plugin. Models are added, removed, and managed from the CLIProxyAPI dashboard or management API.

## What it does

- **Serve** a managed model through CLIProxyAPI as an ordinary model id (e.g. `red-snow`), forwarding chat to the deployment behind it. OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) clients are both supported, including streaming (SSE) — DeepInfra translates `/anthropic/v1/messages`, and both vLLM (`v0.34.0`) and SGLang (`v0.5.23`) serve `/v1/chat/completions` and `/v1/messages` natively.
- **Provision on demand**: the first request to a model creates (or restarts) its deployment and returns `503 warming up` during the cold start (the warming message reports ~12 min on DeepInfra and ~5–10 min on RunPod and Nebius). On RunPod and Nebius the plugin probes `GET <endpoint>/v1/models` with the deployment's bearer key and reports `initializing` until the server answers `200`. Subsequent requests are served normally.
- **Scale to zero when idle**: a background sweep (every 60 s) stops a deployment after it has been idle for `idle-minutes` (default 30). What scaling to zero halts — and whether downloaded weights survive — differs by provider (see [Providers](#providers)). A model in use stays up; a deployment stuck starting (`deploying`, `downloading`, or `initializing`) for over 2 hours is deleted.
- **Fall back across GPUs**: each model has a list of GPU configs. Provisioning checks live availability and creates on the cheapest available one; if create is rejected with an HTTP error, or the deployment fails to start, it moves to the next, skipping a GPU that failed for 10 minutes. On RunPod, if starting a stopped pod fails with HTTP 400 (another tenant took the host's GPUs), the plugin deletes and recreates the pod without marking that GPU failed. When none is left, requests get `503 no GPU available` and the dashboard shows why.
- **Add, edit and remove models on the fly** from the dashboard or the JSON management API.

Because the plugin is in the request path, **activity is tracked automatically** — no client hooks, no external state store, no separate worker. Model definitions are persisted so they survive a CLIProxyAPI restart (which also re-adopts any still-running deployment so it is never left billing).

## Providers

Prices and quotas below were verified against provider docs on 2026-11-30 and are stated as of that date.

| | [DeepInfra](https://deepinfra.com) (`deepinfra`) | [RunPod](https://docs.runpod.io/api-reference-v2/overview) (`runpod`) | [Nebius](https://docs.nebius.com/serverless/overview) (`nebius`) |
|---|---|---|---|
| **Resource created** | Managed LLM deployment (`POST /deploy/llm`, 1 instance) | Secure Cloud dedicated [pod](https://docs.runpod.io/pods/manage-pods) (`POST /v2/pods`, `cloud: SECURE`, `minCudaVersion: 13.0`) | [Serverless AI Endpoint](https://docs.nebius.com/serverless/endpoints/manage) (`POST /ai/v1/endpoints`, on-demand, `publicIp: false`, `NETWORK_SSD`, 16 GiB `/dev/shm` for 1 GPU / 32 GiB for >1) |
| **Deploy (create)** | `POST /deploy/llm` with HF repo, `kv_cache_dtype: fp8`, and args | `POST /v2/pods` with container image, entrypoint/cmd, port `8000/http`, persistent `/workspace` disk (min 10 GB) + 60 GB container disk, or attached network `volume` at `/runpod-volume` + `disk_gb` container disk | `POST /ai/v1/endpoints` with container image, `containerCommand`/`args`, port `8000` HTTP, `disk_gb` `NETWORK_SSD`, optional `volume` at `/hf-cache` |
| **Wake (start)** | `POST /deploy/{id}/start` if its GPU is still cheapest free; else delete and recreate | Without `volume`: `POST /v2/pods/{id}/action` (`start`); HTTP 400 replaces the pod. With `volume`: always a new `POST /v2/pods` | `POST /ai/v1/endpoints/start` if its GPU is still cheapest free; else delete and recreate |
| **Sleep (stop), billing & weights** | `POST /deploy/{id}/stop` — halts GPU billing; keeps weights for restart | Without `volume`: `action: stop` (`EXITED`) — halts GPU and container-disk billing; container disk wiped; `/workspace` persistent disk keeps weights and bills at the stopped rate ($0.20/GB/mo as of 2026-11-30, [pricing](https://docs.runpod.io/pods/pricing)).<br>With `volume`: `DELETE /v2/pods/{id}` — halts all pod billing; network volume keeps weights and bills ($0.07/GB/mo Standard as of 2026-11-30, [network volumes](https://docs.runpod.io/storage/network-volumes)) | [`POST /ai/v1/endpoints/stop`](https://docs.nebius.com/serverless/maintenance/stop-start) — halts compute **and** container-disk billing ($0/hr on endpoint), **releases container disk**; weights survive only on a mounted shared filesystem `volume` ($0.08/GiB/mo as of 2026-11-30), otherwise every wake redownloads |
| **Delete (remove)** | `DELETE /deploy/{id}` (404 = ok) | `DELETE /v2/pods/{id}` (404 = ok); never deletes a network volume | `DELETE /ai/v1/endpoints/{id}` (404 = ok); never deletes a shared filesystem |
| **GPU catalog** | Live availability and live prices (`GET /deploy/llm/gpu_availability`, cached 5 min; fresh on provision) | Live availability and live Secure Cloud prices (`GET /v2/catalog/gpus`, NVIDIA, `minCudaVersion=13.0`, cached 5 min; fresh on provision; filtered to the volume's data center when `volume` is set) | Live quota-clipped availability in the project's region ([Capacity Advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor) `GET /capacity/v1/resource-advice`, cached 5 min; fresh on provision); **static** USD/GPU-hr on-demand table in `nebius.go` ([pricing](https://docs.nebius.com/compute/resources/pricing) as of 2026-11-30; L40S CPU/RAM not included; unlisted platforms show `$0/hr`) |
| **Runtime** | Managed vLLM only (`runtime`, `image`, `disk_gb`, `volume` rejected) | Self-hosted container: `vllm` (default, `vllm/vllm-openai:v0.34.0`) or `sglang` (`lmsysorg/sglang:v0.5.23-cu130`); overridable with `image` | Self-hosted container: `vllm` (default, `vllm/vllm-openai:v0.34.0`) or `sglang` (`lmsysorg/sglang:v0.5.23-cu130`); overridable with `image` |
| **Chat endpoint & auth** | Fixed `https://api.deepinfra.com/v1/openai/chat/completions` & `/anthropic/v1/messages`; account `Authorization: Bearer <key>` | Per-pod HTTPS `https://<podId>-8000.proxy.runpod.net/v1/chat/completions` & `/v1/messages`; per-deployment random 64-hex-char bearer key via `--api-key` | Per-endpoint managed HTTPS URL (`status.publicEndpoints`) + `/v1/chat/completions` & `/v1/messages`; per-deployment random 64-hex-char bearer key set on both `spec.authToken` and `--api-key` |
| **Known limits** | Managed vLLM only; fixed `kv_cache_dtype: fp8`; deleted names stay reserved (plugin appends a timestamp) | [Proxy](https://docs.runpod.io/pods/configuration/expose-ports) cuts any response with no bytes for **100 s** (HTTP 524 — streaming works if TTFT and token gaps stay < 100 s, long non-streaming fails); host CUDA ≥ 13.0 always required; on-demand pod needs ≥ 1 hr account credit (HTTP 402); public HF repos only (no `HF_TOKEN` passed); `volume` pins fallback to one data center | Only 1-GPU and 8-GPU presets on B300/B200/H200/H100/RTX PRO 6000 (no 2x/4x); default PAYG [quota](https://docs.nebius.com/compute/resources/quotas-limits) is 0 for B300 and B200 (as of 2026-11-30); on no capacity an endpoint can stay `PROVISIONING` up to 30 min before reporting `NotEnoughResources`; managed HTTPS [tunnel](https://docs.nebius.com/tunnels/resources/quotas-limits) capped at 120 Mbps per endpoint; one project = one region; public HF repos only |

## Install from the plugin panel (recommended)

Everything is done in the CLIProxyAPI management panel; no file edits unless you use Nebius (which also needs `nebius-project-id` in config).

1. **Config Panel → Advanced & Experimental → Plugins → Third-party Plugin Sources**: add
   `https://raw.githubusercontent.com/Pandoks/cpa-plugin-gpu-autoscale/main/registry.json`
   and save.
2. **Plugin Store**: search `gpu-autoscale`, click **Install**, and confirm. It downloads the `.so`/`.dylib` from
   the latest GitHub Release and loads it without a restart.
3. **PLUGINS → GPU Autoscale** in the sidebar: open **Settings** to save credentials for the provider(s) you use, then add models. The page uses your panel login if you ticked **Remember password**; otherwise it asks for the management key once.

## Install manually

Drop the built library at `<plugins.dir>/linux/amd64/gpu-autoscale.so` (or `<plugins.dir>/darwin/arm64/gpu-autoscale.dylib` on macOS) and enable it in `config.yaml`:

```yaml
plugins:
  enabled: true
  dir: "~/.cli-proxy-api/plugins"
  configs:
    gpu-autoscale:
      enabled: true
      priority: 1
      idle-minutes: 30                  # scale to zero after this many idle minutes (default 30)
      # state-file: "/path/to/gpu-autoscale-state.json"  # default: ~/.cli-proxy-api/gpu-autoscale-state.json
      # nebius-project-id: "project-..."                 # required only if using Nebius (one project = one region)
```

`make build` produces `dist/gpu-autoscale.$(EXT)`. Only `idle-minutes`, `state-file`, and `nebius-project-id` are read by the plugin. If you set `state-file`, use an absolute path (Go does not expand `~`).

## Provider setup

Credentials are stored in one mode-`0600` file per provider next to `state-file` (`gpu-autoscale-deepinfra.key`, `gpu-autoscale-runpod.key`, `gpu-autoscale-nebius.key`) — never in `config.yaml`, because CLIProxyAPI displays plugin config fields in plain text. They are never logged or returned by any API. Save them in the dashboard's **Settings** or via `PUT /v0/management/gpu-autoscale/api-key` (`{"provider": "<id>", "api_key": "..."}`).

### DeepInfra

Paste a DeepInfra API key from your [DeepInfra](https://deepinfra.com) account. No extra config keys are needed.

### RunPod

- **Credential**: create an API key in RunPod Account Settings ([API v2 overview](https://docs.runpod.io/api-reference-v2/overview)) with `pods` (`read`, `write`), `catalog` (`read`), and — if using a network volume — `volumes` (`read`). Accounts must hold at least one hour of credit to create an on-demand pod (HTTP `402` otherwise).
- **Network volume (optional, recommended for large weights)**: create a Secure Cloud [Network Volume](https://docs.runpod.io/storage/network-volumes) in a data center that carries your target GPUs (as of 2026-11-30: `EU-NL-1`, `EUR-IS-1`, `US-NC-3` for `NVIDIA B300 SXM6 AC`; `US-CA-2`, `EU-RO-1`, `US-NC-2`, `US-NE-1` for `NVIDIA B200`) and put its id in the model's `volume` field. With `volume` set, weights cache under `/runpod-volume/.cache/huggingface`, sleep terminates the pod (avoiding the $0.20/GB/mo stopped persistent-disk rate and host-GPU pinning), and GPU fallback is scoped to that volume's data center.

### Nebius

Nebius has no long-lived static API key for Serverless AI Endpoints; authentication uses a service account with an authorized RSA key ([REST API authentication](https://docs.nebius.com/rest-api/authentication), [authorized keys](https://docs.nebius.com/iam/service-accounts/authorized-keys)). The plugin signs 5-minute RS256 JWTs and exchanges them at `https://auth.eu.nebius.com/oauth2/token/exchange` for 12-hour bearer tokens.

1. **Project**: note your `project-...` id in the [region](https://docs.nebius.com/overview/regions) hosting your GPUs (one project = one region) and set `nebius-project-id` under `plugins.configs.gpu-autoscale`.
2. **Service account & IAM roles**: Nebius assigns [roles](https://docs.nebius.com/iam/authorization/roles) via groups. Add the service account to a group with `editor` on the project (e.g. the tenant `editors` group, or a custom group with `editor` on `project-...`) **plus** `viewer` on the tenant (needed by Capacity Advisor for GPU availability).
3. **Authorized key JSON**: with the Nebius CLI:
   ```bash
   nebius iam service-account create --name cpa-autoscale
   export SA_ID=$(nebius iam service-account get-by-name --name cpa-autoscale --format jsonpath='{.metadata.id}')
   export EDITORS_ID=$(nebius iam group get-by-name --name editors --parent-id <tenant_ID> --format jsonpath='{.metadata.id}')
   nebius iam group-membership create --parent-id "$EDITORS_ID" --member-id "$SA_ID"
   nebius iam auth-public-key generate --service-account-id "$SA_ID" --output nebius-sa-creds.json
   ```
   (Or generate an RSA-4096 keypair with `openssl`, upload the public key in **Administration → IAM → Service accounts**, and assemble the `subject-credentials` JSON with `alg`, `private-key`, `kid`, `iss`, `sub`.) Paste the full JSON as the Nebius credential.
4. **Quotas** (as of 2026-11-30, [compute quotas](https://docs.nebius.com/compute/resources/quotas-limits)): default pay-as-you-go quota is **0** for B300 (`compute.instance.gpu.b300`) and B200 (`compute.instance.gpu.b200`), and **8** for RTX PRO 6000, H200 (except `eu-north2`), H100, and L40S. Request increases in **Administration → Limits → Quotas → Compute** (requires `admin` role).
5. **Shared filesystem (optional, recommended)**: create a Shared Filesystem (`computefilesystem-...`) in the same project and put its id in `volume` so weights survive endpoint stops (mounted at `/hf-cache`).

## Dashboard and management API

- UI (no auth): `GET /v0/resource/plugins/gpu-autoscale/dashboard`
- JSON API (management-authenticated, `Authorization: Bearer <management secret-key>`):
  - `GET /v0/management/gpu-autoscale/models` — list models, per-provider GPU catalogs + prices (`providers[]`), `idle_minutes`, `nebius_project_id`
  - `POST .../models` — add a model (fields below)
  - `PUT .../models` — edit a model; same body as add, `id` picks the model
  - `DELETE .../models?id=<id>` — remove and tear down
  - `POST .../models/wake?id=<id>` / `.../models/sleep?id=<id>` — manual start / scale-to-zero
  - `PUT /v0/management/gpu-autoscale/api-key` — set a provider credential `{provider?, api_key}` (`provider` defaults to `deepinfra`; for `nebius`, `api_key` is the credentials JSON)

### Model settings

| Field | Type | Rules & behavior |
|---|---|---|
| `id` | string (required) | Model id served by CLIProxyAPI (`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`). |
| `provider` | string | `deepinfra` (default when omitted), `runpod`, or `nebius`. |
| `display_name` | string | Name in Claude Code (max 64 chars; defaults to `id`). |
| `hf_repo` | string (required) | Hugging Face repo `owner/name`. |
| `revision` | string | Optional HF branch, tag, or commit. |
| `gpus` | string[] (required) | Non-empty, no duplicates, `<count>x<gpu>`. Order does not matter (cheapest available is tried first). Formats:<br>• DeepInfra: `1xB300-270GB`, `2xH200-141GB`<br>• RunPod ([GPU types](https://docs.runpod.io/references/gpu-types)): `1xNVIDIA B300 SXM6 AC`, `2xNVIDIA B200`<br>• Nebius: `<count>x<platform>/<preset>`, e.g. `1xgpu-b300-sxm/1gpu-24vcpu-346gb`, `8xgpu-rtx6000/8gpu-192vcpu-1744gb` |
| `context` | integer (required) | Positive max context length (`max_context_size` / `--max-model-len` / `--context-length`). |
| `runtime` | string | **RunPod & Nebius only** (rejected on `deepinfra`): `vllm` (default) or `sglang`. |
| `image` | string | **RunPod & Nebius only** (rejected on `deepinfra`; no whitespace). Overrides `vllm/vllm-openai:v0.34.0` or `lmsysorg/sglang:v0.5.23-cu130`. |
| `extra_args` | string[] | Extra server CLI flags appended verbatim. Supported on **all** providers. |
| `disk_gb` | integer | **Required (> 0) on RunPod & Nebius; rejected on `deepinfra`.** RunPod without `volume`: persistent `/workspace` disk (min 10 GB; container disk is fixed at 60 GB). RunPod with `volume`: container disk (≥ 80 GB recommended for SGLang/vLLM images). Nebius: endpoint `NETWORK_SSD` size in GiB. |
| `volume` | string | **RunPod & Nebius only** (rejected on `deepinfra`; no whitespace). RunPod network volume id (`/runpod-volume`) or Nebius shared filesystem id (`/hf-cache`). |
| `quantization` | string | Passed to `standard_args.quantization` (DeepInfra) or `--quantization` (vLLM/SGLang). |
| `tool_parser` | string | Passed to `--tool-call-parser` (DeepInfra and vLLM also add `--enable-auto-tool-choice`). |
| `reasoning_parser` | string | Passed to `--reasoning-parser`. |
| `enable_thinking` | bool | Default `false`. When `true`, adds `--default-chat-template-kwargs '{"enable_thinking":true}'`; when `false`, requests also pass thinking-disabled fields upstream. |
| `max_batch_size` | integer | Default `64` (`max_batch_size` / `--max-num-seqs` / `--max-running-requests`). |
| `generation_config` | object | **DeepInfra and `runtime: "vllm"` only (rejected on `sglang`).** Map of numeric sampling keys (`repetition_penalty`, `presence_penalty`, `frequency_penalty`, `temperature`, `top_k`, `top_p`, `min_p`, `max_new_tokens`). |
| `speculative_config` | object | **DeepInfra and `runtime: "vllm"` only (rejected on `sglang`).** Must include `"method"`. On SGLang, pass speculative flags in `extra_args`. |
| `loop_guard` | string | `off` (default), `observe`, or `on`. |
| `max_input_tokens` | integer | Optional non-negative Anthropic/Claude Code input-token cap. |

Adding a model does **not** provision GPUs; it becomes routable immediately and spins up on first use (or an explicit Wake). A stopped deployment is restarted only when its GPU is still the cheapest free one; otherwise it is replaced on the cheaper GPU.

Editing `display_name`, `loop_guard`, `max_input_tokens`, or `gpus` keeps the deployment (a new GPU list applies at the next wake, unless the deployment's active GPU was removed). Editing anything else — including `provider` — deletes the existing deployment (through the old provider), and the next request provisions one with the new settings.

`generation_config` sets the deployment's default sampling through vLLM's `--override-generation-config`,
e.g. `{"presence_penalty":1.5}`. Claude Code sends no sampling fields, so this is how you tune it for
Claude Code. It applies when a deployment is created, so editing it deletes the model's deployment. SGLang has no server-wide sampling override, so `generation_config` is rejected when `runtime` is `sglang`.

`speculative_config` is passed to vLLM's `--speculative-config`, also at deployment creation. A draft
model runs on the same GPUs and vLLM downloads it from Hugging Face itself, e.g.
`{"method":"dflash","model":"Blackfrost-AI/RED-SNOW-5.3-FLASH-DFlash2-STAGE2","num_speculative_tokens":8}`. When `runtime` is `sglang`, `speculative_config` is rejected; pass SGLang's speculative flags in `extra_args` instead.

`loop_guard` watches a model's streamed responses for degeneration: the same 128 characters recurring
6 times, each copy within 24576 bytes of the last (whitespace runs and digit runs each count as one
character, so a counter like "pass 67", "pass 68" doesn't hide a repeat), or, in thinking, 1500 bytes with no sentence break or
newline (the endless word lists a presence penalty produces). With `on`, streamed text is held back only
while a loop could be forming: from the second copy of any 128 characters still recurring, the last 128
characters, and in thinking the text since the last sentence break. So a loop is cut before its second
copy is sent (for a repeat shorter than 128 characters, after its first copy), and other output is about
130 bytes behind. The request is then sent again with the output so far and a note, worded as a system
reminder so the model doesn't narrate it, asking the model to finish, at most twice and never after a
tool call. The retry is checked against what the client already has, so a copy of the loop just cut ends
it at once. A Claude Code
compaction whose reply has no text (the summary went into thinking) is sent again once with thinking off.
`observe` only logs loops; `off` is the default.

`max_input_tokens` makes Claude Code compact a long conversation: a Claude Code request whose estimated
input is larger gets `400 prompt is too long: N tokens > M maximum` without reaching the provider, and
Claude Code compacts and retries on that message. The estimate is the request's size divided by 3
bytes, which overestimates RED-SNOW's tokens (by about 1.3 times on real Claude Code requests). Claude
Code's compaction request is never rejected. A compacted conversation cannot shrink below its summary,
last turn and re-read files (62-71k estimated tokens in testing), so it is rejected only once it grows
by more than a quarter of `max_input_tokens` past its first request.

## Worked example: `Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop`

> **Not deployed live:** Neither example below has been deployed, and the plugin's RunPod and Nebius paths have not been run against real accounts.

[`Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop`](https://huggingface.co/Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop) is ~204.5 GB of Blackwell NVFP4 weights (`model_type: glm5_next`, 1M context) and ships an SGLang recipe. The plugin already sets `--model-path`, `--tp-size`, `--context-length`, `--max-running-requests` (from `max_batch_size`), `--quantization`, `--tool-call-parser`, `--reasoning-parser`, `--default-chat-template-kwargs`, `--host`, `--port`, `--served-model-name`, and `--api-key`, so `extra_args` only carries the remaining recipe flags. The default SGLang image is `lmsysorg/sglang:v0.5.23-cu130`; set `"image": "lmsysorg/sglang:v0.5.20-cu130"` to match the model card's pinned version if needed.

### RunPod (`POST /v0/management/gpu-autoscale/models`)

```json
{
  "id": "red-snow",
  "provider": "runpod",
  "display_name": "RED-SNOW 5.3 Flash",
  "hf_repo": "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop",
  "gpus": ["1xNVIDIA B300 SXM6 AC", "2xNVIDIA B200"],
  "context": 1048576,
  "runtime": "sglang",
  "disk_gb": 300,
  "quantization": "modelopt_fp4",
  "tool_parser": "glm47",
  "reasoning_parser": "glm45",
  "enable_thinking": true,
  "max_batch_size": 16,
  "extra_args": [
    "--dtype", "bfloat16",
    "--attention-backend", "dsa",
    "--dsa-prefill-backend", "tilelang",
    "--dsa-decode-backend", "tilelang",
    "--linear-attn-backend", "triton",
    "--moe-runner-backend", "flashinfer_cutlass",
    "--kv-cache-dtype", "bfloat16",
    "--mamba-ssm-dtype", "float32",
    "--max-mamba-cache-size", "128",
    "--chunked-prefill-size", "8192",
    "--max-prefill-tokens", "8192",
    "--mem-fraction-static", "0.85",
    "--disable-cuda-graph",
    "--mm-feature-transport", "cpu"
  ]
}
```

As of 2026-11-30 on RunPod Secure Cloud, `1xNVIDIA B300 SXM6 AC` (288 GB, $10.49/hr) is cheaper than `2xNVIDIA B200` (360 GB, $17.98/hr), so provisioning tries B300 first and falls back to 2× B200. If you attach a 300 GB network volume (`"volume": "<volume-id>"`), lower `disk_gb` to `80`–`100` (it then sizes the container disk) and list only GPUs available in that volume's data center.

### Nebius (`POST /v0/management/gpu-autoscale/models`)

```json
{
  "id": "red-snow-nebius",
  "provider": "nebius",
  "display_name": "RED-SNOW 5.3 Flash (Nebius)",
  "hf_repo": "Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop",
  "gpus": ["1xgpu-b300-sxm/1gpu-24vcpu-346gb"],
  "context": 1048576,
  "runtime": "sglang",
  "disk_gb": 350,
  "quantization": "modelopt_fp4",
  "tool_parser": "glm47",
  "reasoning_parser": "glm45",
  "enable_thinking": true,
  "max_batch_size": 16,
  "extra_args": [
    "--dtype", "bfloat16",
    "--attention-backend", "dsa",
    "--dsa-prefill-backend", "tilelang",
    "--dsa-decode-backend", "tilelang",
    "--linear-attn-backend", "triton",
    "--moe-runner-backend", "flashinfer_cutlass",
    "--kv-cache-dtype", "bfloat16",
    "--mamba-ssm-dtype", "float32",
    "--max-mamba-cache-size", "128",
    "--chunked-prefill-size", "8192",
    "--max-prefill-tokens", "8192",
    "--mem-fraction-static", "0.85",
    "--disable-cuda-graph",
    "--mm-feature-transport", "cpu"
  ]
}
```

Nebius has no 2× or 4× GPU presets on B300, B200, or RTX PRO 6000, and each project is single-region. `1xgpu-b300-sxm/1gpu-24vcpu-346gb` (270 GB, $9.50/hr on-demand as of 2026-11-30) requires a B300 region (`us-north1`, `uk-south1`, or `eu-west2`) and a quota increase from the default `0`. In an RTX PRO 6000 region without a quota request, use `["8xgpu-rtx6000/8gpu-192vcpu-1744gb"]` (`us-central1`) or `["8xgpu-rtx6000-a/8gpu-192vcpu-1744gb"]` (`uk-south2`, `eu-south1`; 768 GB total, $14.40/hr on-demand, default quota 8 as of 2026-11-30). Add `"volume": "computefilesystem-..."` to keep the weights across sleeps and lower `disk_gb` (e.g. to `100`).

## Using it from Claude Code

With `ANTHROPIC_BASE_URL` pointing at CLIProxyAPI and `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`,
every model you add shows up in `/model` under its **Name in Claude Code** after the next Claude
Code restart, and disappears when you remove it.

CLIProxyAPI lists non-Claude models to Claude clients as `claude-fable-5-dd-<reversed id>` and
decodes that back when routing, so Claude Code treats every managed model as Fable 5, including a
1M context window. That matches 1M-context models; for a smaller model Claude Code will not compact
before the model's real limit.

The first request to a scaled-to-zero model starts its deployment and returns `503 warming up`
(Claude Code retries) while it starts (~12 min on DeepInfra, ~5–10 min on RunPod and Nebius).

## Migrating from `deepinfra-autoscale`

This plugin was renamed from `deepinfra-autoscale` to `gpu-autoscale`. CLIProxyAPI identifies plugins by filename and config key, so upgrading is a replace rather than an in-place update:

1. **Wait for a `gpu-autoscale` release**: a new GitHub Release must be tagged before the Plugin Store can install `gpu-autoscale` (releases before the rename only ship `deepinfra-autoscale_*` assets).
2. **Note custom config values**: uninstalling removes `plugins.configs.deepinfra-autoscale` from `config.yaml`, and CLIProxyAPI does not pass the old config block to `gpu-autoscale`. Record your `idle-minutes` and any custom `state-file` path first.
3. **Update the store source URL**: in **Config Panel → Advanced & Experimental → Plugins → Third-party Plugin Sources** (or `plugins.store-sources` in `config.yaml`), change the URL from `.../cpa-plugin-deepinfra-autoscale/main/registry.json` to `https://raw.githubusercontent.com/Pandoks/cpa-plugin-gpu-autoscale/main/registry.json`.
4. **Uninstall or disable `deepinfra-autoscale` before enabling `gpu-autoscale`**: do not run both at once. Both would load concurrently; at equal priority `"deepinfra-autoscale"` sorts alphabetically ahead of `"gpu-autoscale"` and wins routing ties for overlapping models, while both run idle sweeps against the same deployments. Uninstalling removes the old library and its config block, **leaving `deepinfra-autoscale-state.json` and `deepinfra-autoscale.key` on disk**. Note that during the brief window between disabling the old plugin and enabling the new one, nothing is watching running deployments (keep the switch short or sleep active models first).
5. **Install and enable `gpu-autoscale`** from the Plugin Store (or manually), and re-enter any custom `idle-minutes` or `state-file` under `plugins.configs.gpu-autoscale`.
6. **Automatic file carry-over**: when `gpu-autoscale-state.json` does not exist yet, the plugin reads `deepinfra-autoscale-state.json` from the same directory (loading legacy `deepinfra_name` as `deploy_name` and defaulting omitted `provider` to `deepinfra`); when `gpu-autoscale-deepinfra.key` does not exist yet, it reads `deepinfra-autoscale.key` from the same directory. Subsequent writes go to the new filenames, and any running DeepInfra deployment is re-adopted on the next sweep.
7. **Update paths in bookmarks and scripts**: the dashboard moved to `/v0/resource/plugins/gpu-autoscale/dashboard` and the management API moved to `/v0/management/gpu-autoscale/...`.

## Cost safety

- **Idle scale-to-zero**: every 60 s the sweep stops deployments idle past `idle-minutes`. If a provider's status call fails, the sweep falls back to stopping idle models by their recorded `deploy_id`.
- **Stuck-provisioning limit**: deployments stuck in `deploying`, `downloading`, or `initializing` for over 2 hours are deleted on all three providers.
- **Orphan re-adoption**: deployment linkage is persisted before `create`, so after a CLIProxyAPI restart any still-running deployment is matched by recorded id or exact `deploy_name`, given a fresh idle clock, and stopped after `idle-minutes`.
- **Remove**: deleting a model tears down its deployment by recorded `deploy_id` (falling back to `deploy_name`). User-created RunPod network volumes and Nebius shared filesystems are never deleted.
- **Clean shutdown / config reload**: quiescing or shutting down the plugin stops the autoscaler ticker cleanly and intentionally leaves running deployments up so config reloads do not interrupt active GPUs; the restarted instance re-adopts them.
- **Residual risks**: because the idle sweep runs inside CLIProxyAPI and shutdown does not stop deployments, a crash or shutdown that does not restart CLIProxyAPI leaves running GPUs billing until it returns (run under a supervisor such as `systemd` with `Restart=always`). Persistent storage (RunPod `/workspace` stopped disk, RunPod network volumes, Nebius shared filesystems) continues billing while models are asleep. Set spending limits or billing alerts directly at each provider as a backstop.

## Not yet verified

RunPod and Nebius code paths are unit-tested against local mock HTTP servers built from each provider's official OpenAPI specification, plus one live request each with a dummy credential (RunPod returned HTTP `401` on `/v2/catalog/gpus`; Nebius rejected the unknown key id at `/oauth2/token/exchange`). Nothing has been run against real RunPod or Nebius accounts. Specifically unconfirmed against live providers:

- **RunPod**: live pod create/start/stop/delete, `/v2/catalog/gpus` decoding with a real key, network volume attachment and data-center pinning, `proxy.runpod.net` readiness probing and SSE streaming under load, and host `/dev/shm` sizing on multi-GPU pods.
- **Nebius**: whether a real service-account key is issued a token without a JWT `aud` claim (omitted per Nebius's REST auth docs; `gosdk` sets one), how Nebius parses the single-string `containerCommand` and `args` fields (the plugin POSIX single-quotes arguments containing quotes or spaces), live Serverless AI Endpoint create/start/stop/delete, `publicEndpoints` / `authToken` behavior, shared filesystem mounting at `/hf-cache`, and live `/capacity/v1/resource-advice` responses.

## License

MIT
