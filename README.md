# cpa-plugin-gpu-autoscale

A [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) plugin that serves your **own Hugging Face weights** on [DeepInfra](https://deepinfra.com) dedicated deployments, [RunPod](https://www.runpod.io) dedicated pods, or [Nebius](https://nebius.com) Serverless AI Endpoints and autoscales them, so you pay for GPUs only while a model is actually in use. Each model is assigned to one provider: DeepInfra uses its managed vLLM deploy API, while RunPod and Nebius run a vLLM or SGLang container started by the plugin. Models are added, removed, and managed from the CLIProxyAPI dashboard or management API.

## What it does

- **Serve** a managed model through CLIProxyAPI as an ordinary model id (e.g. `red-snow`), forwarding chat to its deployment. OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) clients are both supported, including streaming (SSE): DeepInfra translates `/anthropic/v1/messages`, and vLLM (`v0.34.0`) and SGLang (`v0.5.23`) serve both endpoints natively.
- **Provision on demand**: the first request creates or restarts the deployment and returns `503 warming up` during cold start (reported as ~12 min on DeepInfra, ~5–10 min on RunPod and Nebius). RunPod and Nebius probe `GET <endpoint>/v1/models` (5 s timeout) with the deployment's bearer key and report `initializing` until `200`; passed probes are cached 15 s (skipping the provider status call while fresh, once Nebius has recorded the endpoint URL) and failed probes are cached 5 s.
- **Scale to zero when idle**: a 60 s background sweep stops deployments idle past `idle-minutes` (default 30) and deletes deployments stuck provisioning for over 2 hours (see [Cost safety](#cost-safety)).
- **Fall back across GPUs**: each model lists one or more GPU configs. Provisioning checks live availability and tries the cheapest available priced GPU first (unpriced GPUs with `usd_per_hour: 0` rank after priced ones), retrying on the next GPU when a create is rejected or a GPU fails to start (10-minute cooldown per failed GPU). When none is left, requests get `503 no GPU available` and the dashboard shows why.
- **Add, edit, and remove models on the fly** from the dashboard or the JSON management API.

Because the plugin is in the request path, **activity is tracked automatically** — no client hooks, no external state store, no separate worker. Model definitions are persisted so they survive a CLIProxyAPI restart, which re-adopts any still-running deployment so it is never left billing.

## Providers

Prices and quotas in this README were verified against provider docs on 2026-11-30 and are stated as of that date. See [Provider setup](#provider-setup) for storage, billing, auth, and limit details, and [Cost safety](#cost-safety) for failure handling.

| | [DeepInfra](https://deepinfra.com) (`deepinfra`) | [RunPod](https://docs.runpod.io/api-reference-v2/overview) (`runpod`) | [Nebius](https://docs.nebius.com/serverless/overview) (`nebius`) |
|---|---|---|---|
| **Resource** | Managed LLM deployment (1 instance) | Secure Cloud pod (`minCudaVersion: 13.0`, port `8000/http`) | Serverless AI Endpoint (on-demand, `publicIp: false`, port `8000`) |
| **Runtime** | Managed vLLM only | `vllm` (`v0.34.0`) or `sglang` (`v0.5.23-cu130`), overridable | `vllm` (`v0.34.0`) or `sglang` (`v0.5.23-cu130`), overridable |
| **Sleep & weights** | Stop halts GPU billing; weights kept | No `volume`: stop keeps `/workspace` (billed). With `volume`: delete pod; volume keeps weights | Stop (`stopping` → `stopped`) halts compute + disk ($0/hr) and releases disk; weights kept only on `volume` |
| **Wake** | Start if GPU still cheapest free, else recreate | No `volume`: start if cheapest free (400 recreates). With `volume`: new pod | Start if GPU still cheapest free, else recreate; waits while `stopping` |
| **Delete** | `DELETE /deploy/{id}` (404 = ok) | `DELETE /v2/pods/{id}` (404 = ok); keeps network volume | `DELETE /ai/v1/endpoints/{id}` (404 = ok); keeps shared filesystem |
| **GPU catalog** | Live availability & prices (5 min cache) | Live availability & Secure Cloud prices (5 min cache) | Live quota-clipped availability (5 min cache); static prices in `nebius.go` |
| **Endpoint & auth** | Fixed DeepInfra URLs; account Bearer key | `https://<podId>-8000.proxy.runpod.net`; per-deploy `--api-key` | Managed HTTPS URL; per-deploy `authToken` only (no `--api-key`) |
| **CPA request log** | Control-plane + chat logged | Chat only (control-plane & probes excluded) | Chat only (control-plane, token exchange & probes excluded) |

## Install from the plugin panel (recommended)

Everything can be done in the CLIProxyAPI management panel — no config file edits required (Settings also writes `idle-minutes` and `nebius-project-id` to CLIProxyAPI's config).

1. **Config Panel → Advanced & Experimental → Plugins → Third-party Plugin Sources**: add `https://raw.githubusercontent.com/Pandoks/cpa-plugin-gpu-autoscale/main/registry.json` and save.
2. **Plugin Store**: search `gpu-autoscale`, click **Install**, and confirm. It downloads the `.so`/`.dylib` from the latest GitHub Release and loads it without a restart.
3. **PLUGINS → GPU Autoscale** in the sidebar: open **Settings** to save credentials (and `nebius-project-id` if using Nebius), then add models. The page uses your panel login if you ticked **Remember password**; otherwise it asks for the management key once.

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
      # nebius-project-id: "project-..."                 # required only for Nebius create, name lookup, and GPU catalog
```

`make build` produces `dist/gpu-autoscale.$(EXT)`. Only `idle-minutes`, `state-file`, and `nebius-project-id` are read by the plugin. If you set `state-file`, use an absolute path (Go does not expand `~`).

## Provider setup

Credentials are stored in one mode-`0600` file per provider next to `state-file` (`gpu-autoscale-deepinfra.key`, `gpu-autoscale-runpod.key`, `gpu-autoscale-nebius.key`) — never in `config.yaml`, because CLIProxyAPI displays plugin config fields in plain text. They are never logged or returned by any API. Save them in the dashboard's **Settings** or via `PUT /v0/management/gpu-autoscale/api-key` (`{"provider": "<id>", "api_key": "..."}`).

**CLIProxyAPI request log**: RunPod and Nebius control-plane calls, the Nebius token exchange, and readiness probes are made outside CLIProxyAPI's request log so they never write per-deployment endpoint keys, Nebius access tokens, or signed JWTs into request or error logs. Because those calls are detached from the inbound request scope, a client disconnect does not cancel an in-flight RunPod or Nebius create. DeepInfra control-plane calls and chat inference requests on all providers still appear in CLIProxyAPI's request log.

### DeepInfra

Paste a DeepInfra API key from your [DeepInfra](https://deepinfra.com) account. No extra config is needed.

- **Deployment & auth**: 1-instance managed vLLM deployment (`POST /deploy/llm`, `min_instances: 1`, `max_instances: 1`, fixed `kv_cache_dtype: fp8`; `runtime`/`image`/`disk_gb`/`volume` rejected). Chat goes to `https://api.deepinfra.com/v1/openai/chat/completions` and `/anthropic/v1/messages` with the account bearer key.
- **Lifecycle & catalog**: live availability and prices from `GET /deploy/llm/gpu_availability` (5 min cache; fresh on provision). Sleep calls `POST /deploy/{id}/stop` (halts GPU billing, keeps weights); wake calls `POST /deploy/{id}/start`. Deleted names stay reserved on DeepInfra, so every create appends a timestamp.

### RunPod

- **Credential**: create an API key in RunPod Account Settings ([API v2 overview](https://docs.runpod.io/api-reference-v2/overview)) with `pods` (`read`, `write`), `catalog` (`read`), and — if using a network volume — `volumes` (`read`). On-demand pods require at least 1 hour of account credit (HTTP `402` otherwise).
- **Storage & sleep** (`POST /v2/pods`, `cloud: SECURE`, `minCudaVersion: 13.0`, port `8000/http`):
  - **Without `volume`**: `/workspace` persistent disk (`disk_gb`, min 10 GB) + fixed 60 GB container disk; sets `HF_HOME=/workspace/.cache/huggingface`. Sleep (`POST /v2/pods/{id}/action`, `stop` → `EXITED`) halts GPU and container-disk billing and wipes the container disk; `/workspace` keeps weights and bills at the stopped rate ($0.20/GB/mo as of 2026-11-30, [pricing](https://docs.runpod.io/pods/pricing)).
  - **With `volume` (optional, recommended for large weights)**: create a Secure Cloud [Network Volume](https://docs.runpod.io/storage/network-volumes) in a data center carrying your target GPUs (as of 2026-11-30: `EU-NL-1`, `EUR-IS-1`, `US-NC-3` for `NVIDIA B300 SXM6 AC`; `US-CA-2`, `EU-RO-1`, `US-NC-2`, `US-NE-1` for `NVIDIA B200`) and set its id in `volume`. Mounted at `/runpod-volume` (`HF_HOME=/runpod-volume/.cache/huggingface`), while `disk_gb` sizes the container disk (≥ 80 GB recommended). Sleep deletes the pod (halting all pod billing; network volume bills $0.07/GB/mo Standard as of 2026-11-30) and wake creates a new pod. GPU fallback is pinned to the volume's data center.
- **Catalog**: live Secure Cloud availability and prices come from `GET /v2/catalog/gpus` (NVIDIA, `minCudaVersion=13.0`, 5 min cache; fresh on provision). The dashboard lists provider-wide availability, whereas wake for a model with `volume` checks only that volume's data center — a GPU shown available in the form can still be unavailable at wake.
- **Endpoint, auth & key visibility**: serves `https://<podId>-8000.proxy.runpod.net/v1/chat/completions` and `/v1/messages` with a per-deployment random 64-hex-char bearer key passed via `--api-key`. Because it is on the server command line, that key is visible in RunPod's pod `cmd` (to anyone who can read the account's pods) and in the container's process list.
- **Limits**: RunPod's [proxy](https://docs.runpod.io/pods/configuration/expose-ports) cuts any response with no bytes for **100 s** (HTTP `524` — streaming works while TTFT and token gaps stay under 100 s, long non-streaming replies fail); host CUDA ≥ 13.0 is required; public HF repos only (no `HF_TOKEN` passed).

### Nebius

Nebius has no long-lived static API key for Serverless AI Endpoints; authentication uses a service account with an authorized RSA key ([REST API authentication](https://docs.nebius.com/rest-api/authentication), [authorized keys](https://docs.nebius.com/iam/service-accounts/authorized-keys)). The plugin signs 5-minute RS256 JWTs and exchanges them at `https://auth.eu.nebius.com/oauth2/token/exchange` for bearer tokens (12 hours per Nebius docs, refreshed up to 5 min before expiry).

1. **Project**: note your `project-...` id in the [region](https://docs.nebius.com/overview/regions) hosting your GPUs (one project = one region) and set `nebius-project-id` in **Settings** (or `plugins.configs.gpu-autoscale` in `config.yaml`). It is needed only to create an endpoint, look one up by name, or fetch the GPU catalog; status-by-id, start, stop, and remove work without it.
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
5. **Shared filesystem (optional, recommended)**: create a Shared Filesystem (`computefilesystem-...`) in the same project ($0.08/GiB/mo as of 2026-11-30) and put its id in `volume` so weights survive stops (mounted at `/hf-cache`).

- **Endpoint & auth**: creates an on-demand [Serverless AI Endpoint](https://docs.nebius.com/serverless/endpoints/manage) (`POST /ai/v1/endpoints`, `publicIp: false`, `NETWORK_SSD` sized to `disk_gb` GiB, 16 GiB `/dev/shm` for 1 GPU / 32 GiB for >1 GPU, port `8000` HTTP). The server runs **without** `--api-key`; the managed HTTPS URL (`status.publicEndpoints`) is protected solely by `spec.authToken` (per-deployment random 64-hex-char bearer key), keeping the key out of `spec.args` and the process list.
- **Storage & sleep**: `HF_HOME` (`/hf-cache/huggingface`) is set only when `volume` is configured. [`POST /ai/v1/endpoints/stop`](https://docs.nebius.com/serverless/maintenance/stop-start) transitions through `stopping` to `stopped`, halts compute and container-disk billing ($0/hr on the endpoint), and releases the container disk, so without a `volume` every wake redownloads.
- **Catalog & errors**: live quota-clipped availability in the project's region comes from [Capacity Advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor) (`GET /capacity/v1/resource-advice`, 5 min cache; fresh on provision), paired with a **static** USD/GPU-hr on-demand table in `nebius.go` ([pricing](https://docs.nebius.com/compute/resources/pricing) as of 2026-11-30; L40S CPU/RAM not included; unlisted platforms have unknown price `usd_per_hour: 0` and rank after priced GPUs). HTTP errors report `nebius <status>: <message>` and failed operations report `nebius: <message>` (no status code); on quota failures, `<message>` includes each violation's quota name, limit, requested amount, and region.
- **Limits**: only 1-GPU and 8-GPU presets on B300/B200/H200/H100/RTX PRO 6000 (no 2×/4×); on no capacity an endpoint can stay `PROVISIONING` up to 30 min before reporting `NotEnoughResources`; the managed HTTPS [tunnel](https://docs.nebius.com/tunnels/resources/quotas-limits) is capped at 120 Mbps per endpoint; one project = one region; public HF repos only.

## Dashboard and management API

- UI (no auth): `GET /v0/resource/plugins/gpu-autoscale/dashboard`
- JSON API (management-authenticated, `Authorization: Bearer <management secret-key>`):
  - `GET /v0/management/gpu-autoscale/models` — list models (with `status`: `running`, `scaled-to-zero`, `deploying`, `downloading`, `initializing`, `stopping`, `failed`, or `unknown`), per-provider GPU catalogs + prices (`providers[]`), `idle_minutes`, `nebius_project_id`
  - `POST .../models` — add a model (fields below)
  - `PUT .../models` — edit a model; same body as add, `id` picks the model
  - `DELETE .../models?id=<id>` — remove and tear down
  - `POST .../models/wake?id=<id>` / `.../models/sleep?id=<id>` — manual start / scale-to-zero (`sleep` is a no-op if already `stopped` or `stopping`)
  - `PUT /v0/management/gpu-autoscale/api-key` — set a provider credential `{provider?, api_key}` (`provider` defaults to `deepinfra`; for `nebius`, `api_key` is the credentials JSON)

### Model settings

| Field | Type | Rules & behavior |
|---|---|---|
| `id` | string (required) | Model id served by CLIProxyAPI (`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`). |
| `provider` | string | `deepinfra` (default when omitted), `runpod`, or `nebius`. |
| `display_name` | string | Name in Claude Code (max 64 chars; defaults to `id`). |
| `hf_repo` | string (required) | Hugging Face repo `owner/name`. |
| `revision` | string | Optional HF branch, tag, or commit. |
| `gpus` | string[] (required) | Non-empty, no duplicates, `<count>x<gpu>`. Order does not matter (cheapest available priced GPU is tried first). Formats:<br>• DeepInfra: `1xB300-270GB`, `2xH200-141GB`<br>• RunPod ([GPU types](https://docs.runpod.io/references/gpu-types)): `1xNVIDIA B300 SXM6 AC`, `2xNVIDIA B200`<br>• Nebius: `<count>x<platform>/<preset>` (rejected with `400` on add/edit without `/<preset>`), e.g. `1xgpu-b300-sxm/1gpu-24vcpu-346gb`, `8xgpu-rtx6000/8gpu-192vcpu-1744gb` |
| `context` | integer (required) | Positive max context length (`max_context_size` / `--max-model-len` / `--context-length`). |
| `runtime` | string | **RunPod & Nebius only** (rejected on `deepinfra`): `vllm` (default) or `sglang`. |
| `image` | string | **RunPod & Nebius only** (rejected on `deepinfra`; no whitespace). Overrides `vllm/vllm-openai:v0.34.0` or `lmsysorg/sglang:v0.5.23-cu130`. |
| `extra_args` | string[] | Extra server CLI flags appended verbatim. Supported on **all** providers. |
| `disk_gb` | integer | **Required (> 0) on RunPod & Nebius; rejected on `deepinfra`.** RunPod without `volume`: `/workspace` persistent disk (min 10 GB). RunPod with `volume`: container disk. Nebius: endpoint `NETWORK_SSD` in GiB. |
| `volume` | string | **RunPod & Nebius only** (rejected on `deepinfra`; no whitespace). RunPod network volume id (`/runpod-volume`) or Nebius shared filesystem id (`/hf-cache`). |
| `quantization` | string | Passed to `standard_args.quantization` (DeepInfra) or `--quantization` (vLLM/SGLang). |
| `tool_parser` | string | Passed to `--tool-call-parser` (DeepInfra and vLLM also add `--enable-auto-tool-choice`). |
| `reasoning_parser` | string | Passed to `--reasoning-parser`. |
| `enable_thinking` | bool | Default `false`. When `true`, adds `--default-chat-template-kwargs '{"enable_thinking":true}'`; when `false`, requests also pass thinking-disabled fields upstream. |
| `max_batch_size` | integer | Default `64` (`max_batch_size` / `--max-num-seqs` / `--max-running-requests`). |
| `generation_config` | object | **DeepInfra and `runtime: "vllm"` only (rejected on `sglang`).** Numeric sampling keys: `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `temperature`, `top_k`, `top_p`, `min_p`, `max_new_tokens`. |
| `speculative_config` | object | **DeepInfra and `runtime: "vllm"` only (rejected on `sglang`).** Must include `"method"`. On SGLang, pass speculative flags in `extra_args`. |
| `loop_guard` | string | `off` (default), `observe`, or `on`. |
| `max_input_tokens` | integer | Optional non-negative Anthropic/Claude Code input-token cap. |

Adding a model does **not** provision GPUs; it becomes routable immediately and spins up on first use or Wake. Editing `display_name`, `loop_guard`, `max_input_tokens`, or `gpus` keeps the deployment (a new GPU list applies at the next wake unless the active GPU was removed); editing anything else — including `provider` — deletes the deployment through the old provider, clears failed-GPU memory, and provisions fresh on the next request.

`generation_config` sets default sampling via vLLM's `--override-generation-config` (e.g. `{"presence_penalty":1.5}`), which is how you tune sampling for Claude Code (Claude Code sends no sampling fields). `speculative_config` passes vLLM's `--speculative-config` (e.g. `{"method":"dflash","model":"Blackfrost-AI/RED-SNOW-5.3-FLASH-DFlash2-STAGE2","num_speculative_tokens":8}`), running the draft model on the same GPUs. Both apply at deployment creation and are rejected on `sglang`.

`loop_guard` watches streamed responses for degeneration: the same 128 characters recurring 6 times, each copy within 24576 bytes of the last (whitespace runs and digit runs each count as one character, so counters like "pass 67", "pass 68" don't hide a repeat), or, in thinking, 1500 bytes with no sentence break or newline (the endless word lists a presence penalty produces). With `on`, streamed text is held back only while a loop could be forming: from the second copy of any 128 characters still recurring, the last 128 characters, and in thinking the text since the last sentence break. A loop is cut before its second copy is sent (for a repeat shorter than 128 characters, after its first copy), and normal output stays about 130 bytes behind. The request is then resent with the output so far and a system-reminder note asking the model to finish, at most twice and never after a tool call. Retries are checked against what the client already received, so repeating the cut loop ends it immediately. A Claude Code compaction reply with no text (summary went into thinking) is retried once with thinking off. `observe` only logs loops; `off` is the default.

`max_input_tokens` makes Claude Code compact a long conversation: a Claude Code request whose estimated input exceeds the cap gets `400 prompt is too long: N tokens > M maximum` without reaching the provider, triggering Claude Code's compaction and retry. The estimate is request size divided by 3 bytes (overestimating RED-SNOW tokens by ~1.3× on real Claude Code requests). Compaction requests are never rejected. Because a compacted conversation cannot shrink below its summary, last turn, and re-read files (62–71k estimated tokens in testing), it is rejected only once it grows by more than a quarter of `max_input_tokens` past its first request.

## Worked example: `Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop`

> **Not deployed live:** Neither example below has been deployed, and the plugin's RunPod and Nebius paths have not been run against real accounts.

[`Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop`](https://huggingface.co/Pandoks/RED-SNOW-5.3-Flash-NVFP4-noloop) is ~204.5 GB of Blackwell NVFP4 weights (`model_type: glm5_next`, 1M context) and ships an SGLang recipe. The plugin already sets `--model-path`, `--tp-size`, `--context-length`, `--max-running-requests` (from `max_batch_size`), `--quantization`, `--tool-call-parser`, `--reasoning-parser`, `--default-chat-template-kwargs`, `--host`, `--port`, `--served-model-name`, and (on RunPod only) `--api-key`, so `extra_args` only carries the remaining recipe flags. Nebius omits `--api-key` and authenticates at its managed proxy via `authToken`. The default SGLang image is `lmsysorg/sglang:v0.5.23-cu130`; set `"image": "lmsysorg/sglang:v0.5.20-cu130"` to match the model card's pinned version if needed.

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

Nebius has no 2× or 4× GPU presets on B300, B200, or RTX PRO 6000, and each project is single-region. `1xgpu-b300-sxm/1gpu-24vcpu-346gb` (270 GB, $9.50/hr on-demand as of 2026-11-30) requires a B300 region (`us-north1`, `uk-south1`, or `eu-west2`) and a quota increase from the default `0`. In an RTX PRO 6000 region without a quota request, use `["8xgpu-rtx6000/8gpu-192vcpu-1744gb"]` (`us-central1`) or `["8xgpu-rtx6000-a/8gpu-192vcpu-1744gb"]` (`uk-south2`, `eu-south1`; 768 GB total, $14.40/hr on-demand, default quota 8 as of 2026-11-30). Add `"volume": "computefilesystem-..."` to keep weights across sleeps and lower `disk_gb` (e.g. to `100`).

## Using it from Claude Code

With `ANTHROPIC_BASE_URL` pointing at CLIProxyAPI and `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`, every model you add appears in `/model` under its **Display name** after the next Claude Code restart, and disappears when removed.

CLIProxyAPI lists non-Claude models to Claude clients as `claude-fable-5-dd-<reversed id>` and decodes that back when routing, so Claude Code treats every managed model as Fable 5 with a 1M context window. That matches 1M-context models; for a smaller model, set `max_input_tokens` so Claude Code compacts before the model's real limit. The first request to a scaled-to-zero model starts its deployment and returns `503 warming up`, which Claude Code retries until it is ready.

## Migrating from `deepinfra-autoscale`

This plugin was renamed from `deepinfra-autoscale` to `gpu-autoscale`. CLIProxyAPI identifies plugins by filename and config key, so upgrading is a replace rather than an in-place update:

1. **Wait for a `gpu-autoscale` release**: a new GitHub Release must be tagged before the Plugin Store can install `gpu-autoscale` (pre-rename releases only ship `deepinfra-autoscale_*` assets).
2. **Note custom config values**: uninstalling removes `plugins.configs.deepinfra-autoscale` from `config.yaml`, and CLIProxyAPI does not pass the old config block to `gpu-autoscale`. Record your `idle-minutes` and any custom `state-file` path first.
3. **Update the store source URL**: in **Config Panel → Advanced & Experimental → Plugins → Third-party Plugin Sources** (or `plugins.store-sources` in `config.yaml`), change `.../cpa-plugin-deepinfra-autoscale/main/registry.json` to `https://raw.githubusercontent.com/Pandoks/cpa-plugin-gpu-autoscale/main/registry.json`.
4. **Uninstall or disable `deepinfra-autoscale` before enabling `gpu-autoscale`**: do not run both at once. Both load concurrently; at equal priority `"deepinfra-autoscale"` sorts ahead of `"gpu-autoscale"` and wins routing ties for overlapping models, while both run idle sweeps against the same deployments. Uninstalling removes the old library and its config block, **leaving `deepinfra-autoscale-state.json` and `deepinfra-autoscale.key` on disk**. Nothing watches running deployments during the brief switch window (keep it short or sleep active models first).
5. **Install and enable `gpu-autoscale`** from the Plugin Store (or manually), and re-enter any custom `idle-minutes` or `state-file` under `plugins.configs.gpu-autoscale`.
6. **Automatic file carry-over**: when `gpu-autoscale-state.json` (or your configured `state-file`) does not exist yet, the plugin reads `deepinfra-autoscale-state.json` from the same directory (loading legacy `deepinfra_name` as `deploy_name`, defaulting omitted `provider` to `deepinfra`, and migrating a single legacy `gpu` into `gpus`). When `gpu-autoscale-deepinfra.key` does not exist yet, it reads `deepinfra-autoscale.key` from the same directory. Subsequent writes go to the new filenames, and any running DeepInfra deployment is re-adopted on the next sweep.
7. **Update bookmarks and scripts**: the dashboard moved to `/v0/resource/plugins/gpu-autoscale/dashboard` and the management API moved to `/v0/management/gpu-autoscale/...`.

## Cost safety

- **Idle scale-to-zero**: every 60 s the sweep stops deployments idle past `idle-minutes`. If a provider's status call fails, the sweep falls back to stopping idle models by their recorded `deploy_id`. On Nebius, status-by-id, stop, and remove do not require `nebius-project-id`, so a missing project id cannot strand a running endpoint.
- **Stuck-provisioning limit**: deployments stuck in `deploying`, `downloading`, or `initializing` for over 2 hours — measured from the later of wake time and when the deployment was last seen running — are deleted on all three providers. Measuring from last-running ensures an active model is not deleted if a readiness probe transiently fails.
- **Uncertain creates (2-minute wait)**: if a create has an unknown outcome (RunPod/Nebius `5xx`, a transport error on any provider, or a Nebius create whose returned operation failed), the plugin keeps the persisted `deploy_name`, waits 2 minutes without trying the next GPU or marking it failed — returning `503 warming up` to requests and reporting `deploying` in `GET .../models` — while looking for the deployment under that name. If it appears, it is adopted rather than creating a second billing deployment. If nothing is found after 2 minutes, that GPU is marked failed (the usual 10-minute cooldown) so the retry moves down the model's GPU list under a new name, and the 2-minute wait does not restart if the retry cannot create anything. Definite create rejections (`4xx`; any non-2xx on DeepInfra) also check for an existing deployment under the saved name before trying the next GPU.
- **Start failures & `stopping`**: a start failure unrelated to the GPU (RunPod `409`/`429`/`5xx` or transport error; Nebius conflicting operation, bad resource state, `409`/`429`/`5xx`, or transport error) keeps the stopped deployment and its weights, marks no GPU failed, and reports the error. On RunPod, HTTP `400` on start (another tenant took the host's GPUs) deletes and recreates the pod without marking the GPU failed. While a Nebius endpoint is `stopping`, wake and chat requests get `503 warming up`, sleep is a no-op, and nothing is started or replaced until it reaches `stopped`.
- **Orphan re-adoption**: deployment linkage is persisted before `create`, so after a CLIProxyAPI restart any still-running deployment is matched by recorded id or exact `deploy_name`, given a fresh idle clock, and stopped after `idle-minutes`.
- **Remove**: deleting a model tears down its deployment by recorded `deploy_id` (falling back to `deploy_name`). User-created RunPod network volumes and Nebius shared filesystems are never deleted.
- **Clean shutdown / config reload**: quiescing or shutting down stops the autoscaler ticker cleanly and intentionally leaves running deployments up so config reloads do not interrupt active GPUs; the restarted instance re-adopts them.
- **Residual risks**: a crash or shutdown that does not restart CLIProxyAPI leaves running GPUs billing until it returns (run under a supervisor such as `systemd` with `Restart=always`). Persistent storage (RunPod `/workspace` stopped disk, RunPod network volumes, Nebius shared filesystems) continues billing while models are asleep. Set spending limits or billing alerts directly at each provider as a backstop.

## Not yet verified

RunPod and Nebius paths are unit-tested against local mock servers built from each provider's OpenAPI spec, plus one live call each with a dummy credential (RunPod returned HTTP `401` on `/v2/catalog/gpus`; Nebius rejected the unknown key id at `/oauth2/token/exchange`). Nothing has been run against real RunPod or Nebius accounts. Unconfirmed against live providers:

- **RunPod**
  - Pod `gpu.id` equals the catalog GPU id (if not, every wake replaces the stopped pod).
  - B200/B300 hosts report CUDA ≥ 13.0 in `/v2/catalog/gpus` (if not, they all appear unavailable).
  - The fixed 60 GB container disk fits the default vLLM/SGLang image without a network volume, and host `/dev/shm` is large enough for 2+ GPUs (the RunPod API exposes no `/dev/shm` setting).
  - Exec-form `cmd` keeps JSON arguments such as `{"enable_thinking":true}` intact.
  - Crashing-server behavior: a pod that stays `RUNNING` reports `initializing` until the 2-hour stuck limit deletes it; one that moves to `EXITED` is restarted on each request.
  - Live pod create/start/stop/delete, `/v2/catalog/gpus` decoding with a real key, network volume attachment and immediate re-attachment after pod deletion, `proxy.runpod.net` readiness probing (quick `502` vs hanging while loading) and SSE streaming under load, whether `ERROR` pods bill, whether pod GET lags right after stop/delete, whether `POST /v2/pods` can return `5xx` after creating a pod, and the account's real rate-limit quota.
- **Nebius**
  - Token exchange without a JWT `aud` claim: omitted per Nebius's REST auth docs, while official gRPC SDKs send `aud: token-service.iam.new.nebiuscloud.net` (if rejected over audience, that claim must be added).
  - Single quotes in `spec.args`: Nebius docs show double quotes only; single quotes are assumed to parse in a shell-style splitter (if not, JSON args like `{"enable_thinking":true}` break).
  - Start during `STOPPING` error shape, and whether an asynchronously failed create leaves an `ERROR` endpoint or nothing behind.
  - Error status for a wrong `nebius-project-id` (if `403`, the dashboard blames credentials) and other token-exchange failure modes with an unknown key.
  - Live Serverless AI Endpoint create/start/stop/delete, `publicEndpoints` / `authToken` behavior, shared filesystem mounting at `/hf-cache`, live `/capacity/v1/resource-advice` responses, whether `ERROR` endpoints bill, whether stopping releases GPU quota, managed-URL timeouts on long non-streamed replies, and whether `metadata.updatedAt` updates on state changes.

## License

MIT
