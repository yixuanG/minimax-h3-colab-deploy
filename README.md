# minimax-h3-colab-deploy

One-click deployment & CLI orchestrator for **open-weights MiniMax H3** (video + native 32 kHz stereo audio) on **Google Colab GPUs** via `google-colab-cli` and official upstream **ComfyUI** — with **Google Drive persistence**, **native encrypted SSH port-forwarding** (`http://127.0.0.1:8188`), and **AI-agent natural-language control** (T2V / I2V / First-Last-Frame / Multi-Ref R2V / 3D Fun ControlNet Union 2.0).

![MiniMax H3 4-step Turbo 768p T2V + Stereo Audio Demo on Colab L4](assets/demo_t2v_1950_sheet.png)

---

## Highlights

- **100% Upstream & Turnkey**: Official [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (`0.48+`) + official [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) weights & 6 workflow templates — zero custom forks.
- **Fast Cold Start (< 3 min on Colab L4)**: Leverages Colab's preinstalled `CUDA 13.0 + PyTorch cu130` & `comfy_kitchen` native CUDA kernels (`int8_convrot`, `nvfp4_awq`, `w6a8`) + Hugging Face Xet multi-Gbps download (`~300 MB/s`).
- **All MiniMax H3 Modes Ready Out of the Box**:
  - `t2v`: Text-to-Video + native 32 kHz stereo audio (`FL2VA` + 4/8-step Turbo LoRA)
  - `i2v` / `fl2v`: First-Frame (and optional Last-Frame) Image-to-Video — ideal for animating **Blender 3D rendered keyframes**
  - `r2v`: Multi-image / video / audio Reference-to-Video (`Ref2VA`, `<Picture 1>`, `<Picture 2>`, ...)
  - `controlnet`: **Fun ControlNet Union 2.0** (`Ref2VA`) — feed Blender 3D depth/canny/pose video to lock hard-surface mechanical geometry
- **Zero-429 Local Web UI Tunnel**: Uses native encrypted `colab ssh --proxy-mode` to map remote ComfyUI directly to `http://127.0.0.1:8188` on your local machine (no public exposure, no Cloudflare 429 rate limits).
- **Google Drive Auto-Link**: Drop `gdrive_bundle/MiniMaxH3/` into `MyDrive/MiniMaxH3/`. Once mounted via `colab drivemount`, outputs persist automatically to Drive, workflows sync into ComfyUI, and local `236 GB` NVMe handles fast weight pulls without eating your Drive quota (opt-in `--cache-to-drive` available).

---

## Verified Benchmark (Colab L4 · 23 GB VRAM)

| Metric | Measured Result |
| :--- | :--- |
| GPU & Billing Rate | NVIDIA L4 (`23 GB VRAM`, `52 GB RAM`, `236 GB SSD`), `2.73 CU/hr` |
| Cold Start (ComfyUI + 41 GB FL2VA weights + server boot) | `< 3 min` (`~20s` install + `~2m15s` HF Xet download @ up to `349 MB/s`) |
| `1344×768 · 24fps · 5.17s (124f)` T2V + 32 kHz Stereo Audio (4-step Turbo) | `~4 min` warm (`332s` cold first run), `~0.20 CU/clip`, peak `22.2 GB` VRAM |
| `1344×768 · 24fps · 3.04s (73f)` Blender 3D I2V + 32 kHz Stereo Audio (4-step Turbo) | `141.4s` warm (`~26.5s/step`), `~0.11 CU/clip` |

---

## Prerequisites

1. Install and authenticate Google Colab CLI (`uv tool install google-colab-cli` or `pip install google-colab-cli`):
   ```bash
   colab whoami
   colab usage
   ```
2. Python 3.10+ and OpenSSH (`ssh`) on your local machine.

---

## Quick Start

### 1. One-Click GPU Provision + Deploy + Local Web UI Tunnel
```bash
# Instant L4 (2.73 CU/hr) + FL2VA (T2V/I2V + 4/8-step Turbo) + local http://127.0.0.1:8188
./start_colab_h3.sh --gpu L4 --preset fl2va --tunnel

# With interactive Google Drive mount:
./start_colab_h3.sh --gpu L4 --preset fl2va --drive --tunnel

# Install all presets (FL2VA + Ref2VA + Fun ControlNet Union 2.0):
./start_colab_h3.sh --gpu L4 --preset all --tunnel

# Auto-try A100 -> H100 -> G4 -> L4 fallback:
./start_colab_h3.sh --gpu auto --preset fl2va --tunnel
```

### 2. Google Drive Persistence (Optional, One-Time Setup)
1. Upload/copy [`gdrive_bundle/MiniMaxH3/`](gdrive_bundle/MiniMaxH3/) into the root of **the same Google account shown by `colab whoami`**, so its path is `MyDrive/MiniMaxH3/`.
2. Mount Drive into a running session (first time requires one browser consent click for that Google account):
   ```bash
   python3 h3ctl.py mount-drive
   ```
3. Put 3D renders, depth videos, or character sheets in `MyDrive/MiniMaxH3/inputs/` and reference them with `drive:<filename>`; all generated `.mp4` files save automatically to `MyDrive/MiniMaxH3/outputs/`.

### 3. Generate Videos via CLI (or via Coding Agent Natural Language)

```bash
# Text-to-Video + native stereo audio
python3 h3ctl.py gen \
  --mode t2v \
  --prompt "Realistic 35mm cinema film photography ... Audio: ..." \
  --seconds 5 --steps 4

# Image-to-Video from Blender 3D rendered first (and optional last) keyframe
python3 h3ctl.py gen \
  --mode i2v \
  --first-frame inputs/machine_f0.png \
  --prompt "Cinematic live-action shot starting from first frame ... Audio: ..." \
  --seconds 5 --steps 8

# Multi-Reference Video (3D mechanical turnarounds + character refs)
python3 h3ctl.py gen \
  --mode r2v \
  --ref-image inputs/prop_front.png \
  --ref-image inputs/character.png \
  --prompt "Use <Picture 1> and <Picture 2> ..." \
  --seconds 5 --steps 4

# 3D Blender Depth/Canny/Pose Video -> Photoreal Video via Fun ControlNet Union 2.0
python3 h3ctl.py gen \
  --mode controlnet \
  --control-video inputs/mechanical_depth.mp4 \
  --ref-image inputs/mechanical_hero.png \
  --prompt "..." \
  --strength 1.0 --seconds 5 --steps 4
```

### 4. Web UI Tunnel, Status & Clean Shutdown

```bash
# Open/re-open local SSH tunnel to http://127.0.0.1:8188
python3 h3ctl.py tunnel --bg

# Check active Colab sessions, GPU status, and CU balance
python3 h3ctl.py status

# Always stop the Colab GPU when finished to stop CU billing!
python3 h3ctl.py down
```

---

## Using with Natural-Language Coding Agents (e.g., Antigravity / AGY)

Point your agent at this repo and instruct it directly in natural language:

| Natural-Language Request | Executed Command |
| :--- | :--- |
| *"Spin up a Colab L4 with MiniMax H3 and forward ComfyUI to port 8188"* | `python3 h3ctl.py up --gpu L4 --preset fl2va --tunnel` |
| *"Animate my Blender render `inputs/bike_f0.png` into a 5s cinematic clip with flywheel SFX"* | `python3 h3ctl.py gen --mode i2v --first-frame inputs/bike_f0.png --prompt "..." --seconds 5 --steps 8` |
| *"Run 3D ControlNet on `drive:bike_depth.mp4` with reference `drive:bike_hero.png`"* | `python3 h3ctl.py gen --mode controlnet --control-video drive:bike_depth.mp4 --ref-image drive:bike_hero.png --prompt "..." --seconds 5 --steps 4` |
| *"Shut down the Colab GPU so it stops burning compute units"* | `python3 h3ctl.py down` |

---

## Repository Layout

```text
minimax-h3-colab-deploy/
├── h3ctl.py                         # Master local CLI (up / mount-drive / gen / tunnel / status / down)
├── start_colab_h3.sh                # One-line shell launcher wrapper
├── scripts/
│   ├── colab_bootstrap_h3.py        # Remote VM installer, Drive linker, HF Xet downloader & ComfyUI daemon
│   ├── colab_run_h3_job.py          # Remote ComfyUI API runner (T2V / I2V / FL2V / R2V / ControlNet)
│   └── colab_tunnel.py              # Optional Cloudflare Quick Tunnel fallback
├── workflows/                       # Official Comfy-Org MiniMax H3 workflow templates (6 JSONs)
├── gdrive_bundle/MiniMaxH3/         # Ready-to-drop Google Drive workspace folder template
├── assets/                          # Sample output contact sheet
├── inputs/                          # Local input staging folder (gitignored)
├── outputs/                         # Auto-downloaded output videos (gitignored)
└── docs/README.md                   # Detailed Chinese operations guide
```

## License & Credits

- Deployment scripts in this repository are released under the **MIT License**.
- MiniMax H3 model weights follow the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
- Repackaged weights and workflow templates are provided by [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) and [Comfy-Org/workflow_templates](https://github.com/Comfy-Org/workflow_templates).
