# Third-Party Licenses & Notices

`matias.agents-cloud` is licensed under the MIT License (see [LICENSE](LICENSE)). This document records the licenses and attribution notices for third-party software incorporated into the plugin, redistributed in prebuilt runtime releases (`runtimes-v1`), or downloaded directly from upstream by the runtime bootstrap scripts.

---

## 1. Plugin Base

### Omarchy `omarchy.agents`
- **Source:** https://github.com/omacom/omarchy
- **License:** MIT License (Copyright Omacom)
- **Usage:** `matias.agents-cloud` is a drop-in fork of Omarchy's built-in `omarchy.agents` shell plugin, retaining its MIT license terms.

---

## 2. Prebuilt Static Runtime Releases (`runtimes-v1`)

The GitHub Release `runtimes-v1` distributes static `x86_64` CUDA (`sm_80;sm_89;sm_120`) builds of `sd-server` and `ace-server` compiled reproducibly via `.github/workflows/build-runtimes.yml`.

### `stable-diffusion.cpp` (`sd-server`)
- **Source:** https://github.com/leejet/stable-diffusion.cpp (pinned commit `f93d45bb33bccf15ccfd8df63202b63431c7dc83`)
- **License:** MIT License
- **Embedded third-party components:** `ggml` (MIT), `libwebp`/`libwebm` (BSD-3-Clause), `utf8proc` (MIT), `oniguruma` (BSD-2-Clause), `darts-clone` (BSD-2-Clause).

### `acestep.cpp` (`ace-server`)
- **Source:** https://github.com/ServeurpersoCom/acestep.cpp (pinned commit `973517be024ff8b6bbd50e0adc9e308ab2ed71b3`)
- **License:** MIT License
- **Embedded third-party components:** `ggml` (MIT), `cpp-httplib` (MIT), `yyjson` (MIT), `minimp3` (CC0).

### NVIDIA CUDA Runtime Redistributables
- **Components:** CUDA Runtime (`cudart`) and cuBLAS (`cublas`, `cublasLt`) linked into the `sd-server` and `ace-server` CUDA binaries from `nvidia/cuda:12.8.1-devel-ubuntu24.04`.
- **License:** Redistributed as part of a value-added application under the **NVIDIA CUDA Toolkit End User License Agreement (EULA), Attachment A**: https://docs.nvidia.com/cuda/eula/index.html

---

## 3. Upstream Binaries, CLIs & Remote Services (Not Redistributed)

These tools and container images are never redistributed by this repository; they are accessed directly from their official upstream sources by the user's machine or remote GPU session:

- **TensorFold (`tensorfold-native` v1.3.8)** — https://github.com/ashhart/TensorFold — **Apache License 2.0** (downloaded directly from official release and verified via `sha256sum -c`)
- **Ollama (`ollama` v0.40.19)** — https://github.com/ollama/ollama — **MIT License** (downloaded directly from official release and verified via `sha256sum -c`)
- **`google-colab-cli` (v0.8.0)** — https://pypi.org/project/google-colab-cli/ — **Apache License 2.0** (installed on demand into an isolated venv via `engine/providers/colab-cli.requirements.txt` with `--require-hashes --no-deps`)
- **RunPod REST API v2 & PyTorch Base Image (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`)** — https://www.runpod.io — Called directly over HTTPS using Python's standard library (`urllib.request`, zero third-party RunPod SDK or CLI installed). Pods launched in the user's own RunPod account pull RunPod's official Ubuntu 24.04 + CUDA 12.8.1 + PyTorch 2.8.0 container image (components subject to their respective open-source licenses and the NVIDIA CUDA EULA); use of RunPod infrastructure is governed by the RunPod Terms of Service (https://www.runpod.io/legal/terms-of-service).

---

## 4. Model Weights (Not Redistributed)

Model weights are never hosted or redistributed by this repository; they are downloaded directly from Hugging Face onto the user's own remote GPU session. Users are responsible for complying with each model's license:

- **Apache License 2.0:** `Inkling 2 Mini` (Thinking Machines) + `Inkling-2-Mini-DFlash2` (IncoAI), `Qwen3.8 Flash Next`, `Qwen3.8 27B`, `Qwen3-Coder 30B-A3B`, `Qwen3 14B`, `Qwen-Image 20B`, `ACE-Step 1.5 Turbo`.
- **FLUX Non-Commercial License:** `FLUX.1 Dev` and `FLUX.2 Klein 4B` (Black Forest Labs — non-commercial personal/research use; commercial use requires a separate license from Black Forest Labs).

---

## 5. Trademarks & Provider Marks

Product names, service names, and provider icons bundled in `assets/` (including Google Colab and RunPod) are trademarks or registered trademarks of their respective owners and are used solely to identify supported cloud GPU providers. This project is an independent open-source plugin and is not affiliated with, sponsored by, or endorsed by Google, RunPod, NVIDIA, or Hugging Face.
