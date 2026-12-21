# Agents Cloud (`matias.agents-cloud`)

**Run Omarchy's full AI stack — Agents (`pi`), Fantasi, and Flowtunes — on on-demand cloud GPUs from any laptop.**

Don't have a DGX Spark or a desktop GPU? **Already paying for Google AI Pro / Ultra (Gemini) or Colab Pro with unused Compute Units — or want affordable pay-as-you-go GPUs on RunPod starting around `$0.20–$0.35/h`?**

![Agents Cloud running Flowtunes on Google Colab](screenshots/04-flowtunes.png)

**Agents Cloud** brings on-demand cloud GPUs straight into Omarchy's native Agents bar panel alongside your AI subscriptions and local models. It's a self-contained drop-in fork of Omarchy's built-in `omarchy.agents` bar plugin (compatible with Omarchy 4.5 / 4.6+ / Qt 6.12).

Spin up a **Google Colab** GPU (`L4`, `A100`, `T4`, `G4`) or a **RunPod** Pod (`RTX A4000`, `RTX A5000`, `RTX 4000 Ada`, `RTX 4090`, `L4`, `A40`, `RTX A6000`, `L40`, `A100`, `RTX PRO 4000/4500/6000`) with one click, tunnel it straight to `127.0.0.1`, and use it seamlessly with **Pi**, **Fantasi** (image & video generation), and **Flowtunes** (music generation) — with zero-compile SHA-256-verified runtimes, live balance & GPU price metering, and automatic idle shutdown so you never burn credits by accident.

---

## Highlights

- **Native Omarchy experience** — Keeps every feature of `omarchy.agents` (Claude, Codex, Grok, Gemini, Cursor, Copilot, OpenRouter, local & paired models) and adds a **Use a cloud model** section in the `+` menu, with added cloud recipes visually grouped directly beneath their provider's live balance.
- **Two cloud GPU providers out of the box**:
  - **Google Colab** — Put existing Gemini Pro/Ultra or Colab Pro Compute Units (`CU`) to work with OAuth sign-in.
  - **RunPod** — Zero-CLI pure stdlib HTTPS integration against **RunPod REST API v2** with inline masked API key sign-in (`0600` local storage), live `USD` balance metering, and two-pool **Secure → Community Cloud** allocation (trying all compatible in-stock Secure Cloud GPUs cheapest-first before falling back to Community Cloud with an explicit desktop notice and UI badge).
- **Live RunPod pricing & cheapest in-stock GPU selection** — Refreshes RunPod's live GPU catalog alongside your balance, automatically selecting the cheapest in-stock curated Secure Cloud GPU for each recipe and displaying the actual allocated tier rate (`Secure` vs `Community`) while running.
- **Coding, Images, Video & Music out of the box** — Curated TOML recipes grouped under **Coding**, **Fantasi**, and **Flowtunes**, with automatic GPU fallback and a polite auto-wait queue when capacity is temporarily busy.
- **Omarchy Skills, Star (`★`) & Sparkles (`✨`)** — Active cloud coding models support starring as default (with automatic fallback when stopped or removed) and inline `✨` actions to build Omarchy themes, plugins, apps, and games with `pi`.
- **Hardened lifecycle & billing protection** — Atomic lock-protected state transitions, cooperative cancellation during in-flight allocation, polling, and SSH bootstrap, ambiguous create reconciliation by unique Pod name, confirmed remote stops (`DELETE /v2/pods/{id}` / `colab stop` with wake-from-sleep retries and automatic `stop_failed` reconciliation — never dropping an unconfirmed billable session ID), a suspend-aware local watchdog (`CLOCK_BOOTTIME`) with 2-min idle warning, remote dead-man's-switches on both Colab and RunPod that verify live SSH keepalive traffic via `/proc/<pid>/io` (`rchar`) so suspended laptops cannot keep an orphaned `sshd` billing, and reboot orphan reconciliation.
- **Zero-compile, SHA-256-verified runtimes** — Coding runs on official **TensorFold `v1.3.8`** (`linux-x86_64`, Apache-2.0) and official **Ollama `v0.40.19`** (with `q8_0` KV cache and pre-ready prefill+decode warmup); Fantasi (`sd-server`) and Flowtunes (`ace-server`) use portable prebuilt static `x86_64` CUDA (`sm_80/86/89/120`, AVX2/no-AVX-512) binaries from `runtimes-v2` with automatic CUDA 12 runtime discovery on CUDA 13 hosts. Every binary is verified with `sha256sum -c` before execution — zero `git clone`, zero `cmake`, zero `pip install` inside runtimes, and ~45s cold starts from the very first run.
- **Sticky, clickable provider notifications** — Desktop notifications carry the provider's icon and stay visible until you click to open Pi, Fantasi, or Flowtunes.
- **Fully localized in 50 languages** — UI labels, progress phases, and error messages translated across all 50 Omarchy shell locales.
- **Extensible `CloudDriver` architecture** — Clean provider interface ready for Vast.ai, DigitalOcean, GCP, and AWS.

---

## Requirements

- **Omarchy** with the native shell (`omarchy plugin` support; self-contained for Omarchy 4.5 / 4.6+ / Qt 6.12)
- At least one supported cloud GPU account:
  - **Google Colab:** A **Google AI Pro / Ultra (Gemini)** or **Google Colab** account with available Compute Units, plus `uv` or `python3` (used automatically on first Colab sign-in to install the hash-pinned `google-colab-cli==0.8.0` lockfile into an isolated venv under `~/.local/share/omarchy/cloud-models/colab-venv-<sha16>`; set `OMARCHY_COLAB_BIN` to opt in to a separately managed `colab` binary).
  - **RunPod:** A **RunPod** account with prepaid balance and a REST API v2 key (**Settings → API Keys**). **No external CLI or SDK is required.** For least-privilege security, create a Developer API key with only four permissions:
    - **Pods:** Read & Write
    - **Billing:** Read
    - **Catalog:** Read
    - **Account:** Read

---

## Install

Add the plugin, disable the built-in `omarchy.agents` widget so you don't get two icons on the bar, and restart the shell:

```bash
omarchy plugin add https://github.com/edneymatias/agents-cloud --enable
omarchy plugin disable omarchy.agents
omarchy restart shell
```

### First-time setup

1. Click the **Agents** icon in the Omarchy bar and click **`+`**.
2. Under **Use a cloud model**, select **Google Colab** or **RunPod**:
   - **Google Colab:** Click **Sign in** — a browser window opens to authenticate your Google account (and installs hash-pinned `google-colab-cli` automatically if needed).
   - **RunPod:** Paste your RunPod API key directly into the masked field inside the panel and press **Enter** (stored locally with `0600` permissions in `~/.config/omarchy/cloud-models/runpod.key`, never sent to any remote Pod).
3. Pick any **Coding**, **Fantasi**, or **Flowtunes** recipe. A desktop notification lets you know the moment the GPU is ready; click the notification (or the icon on the model's row) to open **Pi**, **Fantasi**, or **Flowtunes**.

---

## Update

```bash
omarchy plugin update matias.agents-cloud
omarchy restart shell
```

---

## Remove

Remove the plugin and re-enable Omarchy's built-in `omarchy.agents`:

```bash
omarchy plugin remove matias.agents-cloud
omarchy plugin enable omarchy.agents
omarchy restart shell
```

*(Optional)* To also remove local state, cached pricing/binaries, and stored keys:

```bash
rm -rf ~/.local/state/omarchy/cloud-models ~/.cache/omarchy/cloud-models ~/.config/omarchy/cloud-models
```

---

## Included Recipes

RunPod recipes automatically pick the **cheapest in-stock curated GPU** from their target list using live RunPod REST API v2 pricing (falling back cleanly to static baselines when offline).

| Category | Model | Runtime | Google Colab GPUs | RunPod Curated GPUs | App |
|---|---|---|---|---|---|
| **Coding** | **Inkling 2 Mini** | TensorFold (`tensorfold-x86-cuda`) | A100 → G4 | A40 / RTX A6000 / RTX PRO 4500 / L40 / A100 SXM | Pi (`>_`) |
| **Coding** | **Qwen3.8 Flash Next** | TensorFold (`tensorfold-x86-cuda`) | G4 → A100 | A100 PCIe / A100 SXM / RTX PRO 6000 | Pi (`>_`) |
| **Coding** | **Qwen3.8 27B** | TensorFold (`tensorfold-x86-cuda`) | A100 → G4 | A40 / RTX A6000 / L40 / A100 SXM | Pi (`>_`) |
| **Coding** | **Qwen3-Coder 30B-A3B** | Ollama (`ollama-x86-cuda`) | L4 → A100 → G4 | RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 / A40 | Pi (`>_`) |
| **Coding** | **Qwen3 14B** | Ollama (`ollama-x86-cuda`) | T4 → L4 → A100 | — | Pi (`>_`) |
| **Fantasi** | **Z-Image Turbo** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | RTX A4000 / RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 | Fantasi |
| **Fantasi** | **FLUX.1 Dev** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 / A40 | Fantasi |
| **Fantasi** | **Qwen-Image 20B** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 / A40 | Fantasi |
| **Fantasi** | **FLUX.2 Klein 4B** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | RTX A4000 / RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 | Fantasi |
| **Fantasi** | **MiniMax H3** *(video)* | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 / A40 | Fantasi |
| **Flowtunes** | **ACE-Step 1.5 Turbo** | ACE-Step (`acestep-x86-cuda`) | L4 → A100 → G4 | RTX A4000 / RTX A5000 / RTX 4000 Ada / RTX PRO 4000 / L4 / RTX 4090 | Flowtunes |

---

## Configuration

Open the plugin settings in Omarchy Shell (or edit your plugin config):

| Setting | Default | Description |
|---|---|---|
| `cloudIdleStopMinutes` | `15` | Automatically stop an idle cloud GPU after N minutes without requests (`5`–`240`). |
| `cloudUsageRefreshSec` | `300` | How often to refresh Colab CU balance, RunPod USD balance, and live RunPod GPU pricing (`60`–`3600` seconds). |
| `refreshIntervalSec` | `900` | Standard Agents usage refresh interval. |

Optional CU progress bar: Google Colab's API reports remaining Compute Units without a plan cap. If you want a funded-credit progress meter on the Colab row, create `~/.config/omarchy/agents/colab.json`:

```json
{
  "fundedCU": 500
}
```

---

## How It Works

1. **Provision & zero-compile bootstrap** — `engine/cloud_ai.py` provisions either a Colab VM (via hash-verified `google-colab-cli`, working dir `/content/omarchy-cloud`) or a RunPod Pod (via stdlib HTTPS `POST /v2/pods` using `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` and a dedicated `PUBLIC_KEY` with zero API keys sent to the Pod, working dir `/workspace/omarchy-cloud`). Over SSH, the shared runtime bootstrap downloads the pinned prebuilt binary (TensorFold, Ollama, or static `sd-server`/`ace-server` from `runtimes-v1`), verifies `sha256sum -c`, fetches model weights from Hugging Face via stdlib Python + `curl` with LFS SHA-256 verification, and starts the inference server.
2. **Tunnel & billing protection** — A loopback-only SSH tunnel (`IdentitiesOnly=yes`, `BatchMode=yes`, isolated `known_hosts`) forwards the remote server to `127.0.0.1`, fronted by `engine/watchdog.py` (`CLOCK_BOOTTIME` suspend-aware idle auto-stop with PID/starttime-verified hold markers). Both providers also run a remote dead-man's-switch (Colab `/unassign` and RunPod `runpodctl remove pod` using only RunPod's Pod-scoped container environment, paired with `sshd` `ClientAliveInterval` so suspended laptops drop dead sessions promptly), and all stops verify provider confirmation (`DELETE /v2/pods/{id}` / `colab vm stop`) before clearing a session ID.
3. **Zero-patch Omarchy integration** — All state mutations are serialized under `status.lock` and bridged into `~/.local/state/omarchy/agent-local/status.json`, while generating a standard `pi` overlay — so **Pi**, **Fantasi**, and **Flowtunes** discover and use both Colab and RunPod GPUs without modifying any system files in `/usr/share/omarchy/`.

---

## Roadmap

Agents Cloud is built on a decoupled `CloudDriver` interface:

- ~~**RunPod provider**~~ — Shipped! REST API v2, live GPU pricing & cheapest in-stock auto-selection, USD balance metering, and Community → Secure Cloud fallback.
- **More cloud GPU providers** — **Vast.ai**, **DigitalOcean GPU Droplets**, **GCP**, and **AWS**
- **More model recipes** — New open coding, image, and music releases as TensorFold / `sd-server` / `ace-server` add support
- **Upstream contribution** — Bringing clean cloud GPU support to `omacom/omarchy`

---

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Built as a drop-in fork of Omarchy's built-in `omarchy.agents` plugin.
