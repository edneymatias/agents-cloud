# Agents Cloud (`matias.agents-cloud`)

**Run Omarchy's full AI stack — Agents (`pi`), Fantasi, and Flowtunes — on on-demand cloud GPUs from any laptop.**

Don't have a DGX Spark or a desktop GPU? **Already paying for Google AI Pro / Ultra (Gemini) or Colab Pro and sitting on unused Compute Units?**

![Agents Cloud running Flowtunes on Google Colab](screenshots/04-flowtunes.png)

**Agents Cloud** puts those Compute Units to work. It's a drop-in fork of Omarchy's built-in `omarchy.agents` bar plugin that brings on-demand cloud GPUs into the exact same native panel as your subscriptions and local models.

Spin up a **Google Colab** GPU (L4, A100, T4, or G4) with one click, tunnel it straight to `127.0.0.1`, and use it seamlessly with **Pi**, **Fantasi** (image generation), and **Flowtunes** (music generation) — with live Compute Unit metering, local binary caching, and automatic idle shutdown so you never burn credits by accident.

---

## Highlights

- **Native Omarchy experience** — Keeps every feature of `omarchy.agents` (Claude, Codex, Grok, Gemini, Cursor, Copilot, OpenRouter, local & paired models) and adds a **Use a cloud model** section in the `+` menu.
- **Coding, Images & Music out of the box** — Curated TOML recipes grouped under **Coding**, **Fantasi**, and **Flowtunes**, with automatic GPU fallback (`L4 → A100 → G4`) and a polite auto-wait queue when spot capacity is temporarily busy.
- **Omarchy Skills, Star (`★`) & Sparkles (`✨`)** — Active cloud coding models support starring as default (with automatic fallback when stopped or removed) and inline `✨` actions to build Omarchy themes, plugins, apps, and games with `pi`.
- **Live Compute Unit (CU) metering** — Shows your Google Colab CU balance right in the panel alongside your other AI subscriptions.
- **Triple-layer billing protection** — A suspend-aware local watchdog (`CLOCK_BOOTTIME`) shuts down idle GPUs after 15 min (configurable) with a 2-min warning, a remote dead-man's-switch self-unassigns the Colab VM if your laptop stays asleep or offline, and reboot reconciliation cleans up orphaned sessions.
- **Fast restarts with static binary caching** — Compiled CUDA servers (`sd-server` for Fantasi, `ace-server` for Flowtunes) are cached locally as self-contained binaries in `~/.cache/omarchy/cloud-models/bins/`, bringing restarts down to ~45 seconds.
- **Sticky, clickable provider notifications** — Desktop notifications carry the provider's icon and stay visible until you click to open Pi, Fantasi, or Flowtunes.
- **Fully localized in 50 languages** — UI labels, progress phases, and error messages translated across all 50 Omarchy shell locales.
- **Driver-based architecture** — Ships with Google Colab today via a clean `CloudDriver` interface (including optional `check_availability()` probing) ready for RunPod, GCP, AWS, and DigitalOcean.

---

## Requirements

- **Omarchy** with the native shell (`omarchy plugin` support)
- A **Google AI Pro / Ultra (Gemini)** or **Google Colab** account with available Compute Units (Colab Pro / Pro+ / Pay-As-You-Go)
- `uv` or `python3` (used automatically on first sign-in to install the hash-pinned `google-colab-cli==0.8.0` lockfile into an isolated venv under `~/.local/share/omarchy/cloud-models/colab-venv`; set `OMARCHY_COLAB_BIN` to opt in to a separately managed `colab` binary)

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
2. Under **Use a cloud model**, select **Google Colab**.
3. Click **Sign in** — a browser window opens to authenticate your Google account (and installs `google-colab-cli` automatically if needed).
4. Pick any **Coding**, **Fantasi**, or **Flowtunes** recipe. A desktop notification lets you know the moment the GPU is ready; click the notification (or the icon on the model's row) to open **Pi**, **Fantasi**, or **Flowtunes**.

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

*(Optional)* To also remove local state and cached compiled binaries:

```bash
rm -rf ~/.local/state/omarchy/cloud-models ~/.cache/omarchy/cloud-models ~/.config/omarchy/cloud-models
```

---

## Included Recipes

| Category | Model | Runtime | Preferred GPU(s) | App |
|---|---|---|---|---|
| **Coding** | **Inkling 2 Mini** | TensorFold (`tensorfold-x86-cuda`) | L4 → A100 → G4 | Pi (`>_`) |
| **Coding** | **Qwen3.8 Flash Next** | TensorFold (`tensorfold-x86-cuda`) | G4 → A100 | Pi (`>_`) |
| **Coding** | **Qwen3.8 27B** | TensorFold (`tensorfold-x86-cuda`) | L4 → A100 → G4 | Pi (`>_`) |
| **Coding** | **Qwen3-Coder 30B-A3B** | Ollama (`ollama-x86-cuda`) | L4 → A100 → G4 | Pi (`>_`) |
| **Coding** | **Qwen3 14B** | Ollama (`ollama-x86-cuda`) | T4 → L4 → A100 | Pi (`>_`) |
| **Fantasi** | **FLUX.1 Dev** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | Fantasi |
| **Fantasi** | **Qwen-Image 20B** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | Fantasi |
| **Fantasi** | **FLUX.2 Klein 4B** | `sd-server` (`sdcpp-x86-cuda`) | L4 → A100 → G4 | Fantasi |
| **Flowtunes** | **ACE-Step 1.5 Turbo** | ACE-Step (`acestep-x86-cuda`) | L4 → A100 → G4 | Flowtunes |

---

## Configuration

Open the plugin settings in Omarchy Shell (or edit your plugin config):

| Setting | Default | Description |
|---|---|---|
| `cloudIdleStopMinutes` | `15` | Automatically stop an idle cloud GPU after N minutes without requests (`5`–`240`). |
| `cloudUsageRefreshSec` | `300` | How often to refresh your Colab Compute Unit balance (`60`–`3600` seconds). |
| `refreshIntervalSec` | `900` | Standard Agents usage refresh interval. |

Optional CU progress bar: Google Colab's API reports remaining Compute Units without a plan cap. If you want a funded-credit progress meter on the Colab row, create `~/.config/omarchy/agents/colab.json`:

```json
{
  "fundedCU": 500
}
```

---

## How It Works

1. **Provision & bootstrap** — `engine/cloud_ai.py` provisions a Colab VM via `google-colab-cli`, uploads any cached runtime binary from `~/.cache/omarchy/cloud-models/bins/`, downloads the model weights on the remote VM, and starts the inference server.
2. **Tunnel & watchdog** — An auto-reconnecting SSH tunnel forwards the remote server to `127.0.0.1`, fronted by `engine/watchdog.py` to track activity and enforce idle auto-stop.
3. **Zero-patch Omarchy integration** — The engine bridges the active cloud endpoint into `~/.local/state/omarchy/agent-local/status.json` (under lock) and generates a standard `pi` overlay, so **Pi**, **Fantasi**, and **Flowtunes** discover and use the cloud GPU without modifying any system files in `/usr/share/omarchy/`.

---

## Roadmap

Agents Cloud is built on a decoupled `CloudDriver` interface — **Google Colab** is just the first provider:

- **More cloud GPU providers** — **RunPod** (next up, with real-time stock probing via `check_availability()` and USD balance metering), followed by **Vast.ai**, **DigitalOcean GPU Droplets**, **GCP**, and **AWS**
- **More model recipes** — Fast, lightweight coding/image/music recipes (such as **Inkling Mini** and new open releases)
- **Prebuilt CUDA runtime binaries** — Distributed via GitHub Releases for zero-compile first runs
- **Upstream contribution** — Bringing clean cloud GPU support to `omacom/omarchy`

---

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Built as a drop-in fork of Omarchy's built-in `omarchy.agents` plugin.
