#!/usr/bin/env python3
"""Remote Google Colab VM bootstrapper for ComfyUI + MiniMax H3 (open-weights).

Runs inside a Colab runtime (either pushed via `colab exec -f` or directly from
`/content/drive/MyDrive/MiniMaxH3/bootstrap_from_drive.py`).

Environment variables (passed via `colab exec --env KEY=VAL` or defaults):
  H3_PRESET          : fl2va | ref2va | controlnet | all   (default: fl2va)
  H3_QUANT           : int8_convrot | w6a8 | bf16          (default: int8_convrot)
  H3_DRIVE_ROOT      : Drive workspace dir                 (default: /content/drive/MyDrive/MiniMaxH3)
  H3_CACHE_TO_DRIVE  : 1 to mirror downloaded weights to Drive if >=60GB free (default: 0)
  H3_PORT            : ComfyUI port                        (default: 8188)
  H3_START_TUNNEL    : 1 to also start cloudflared quick tunnel (default: 0)
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

REPO = "Comfy-Org/MiniMax-H3"
COMFY_DIR = Path("/content/ComfyUI")
MODELS_DIR = COMFY_DIR / "models"
DRIVE_ROOT = Path(os.environ.get("H3_DRIVE_ROOT", "/content/drive/MyDrive/MiniMaxH3"))
PRESET = os.environ.get("H3_PRESET", "fl2va").strip().lower()
QUANT = os.environ.get("H3_QUANT", "int8_convrot").strip().lower()
CACHE_TO_DRIVE = os.environ.get("H3_CACHE_TO_DRIVE", "0") == "1"
PORT = int(os.environ.get("H3_PORT", "8188"))
START_TUNNEL = os.environ.get("H3_START_TUNNEL", "0") == "1"

DIFFUSION_VARIANTS = {
    "int8_convrot": {
        "fl2va": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "ref2va": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "controlnet": "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
    },
    "w6a8": {
        "fl2va": "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
        "ref2va": "diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors",
        "controlnet": "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
    },
    "bf16": {
        "fl2va": "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
        "ref2va": "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors",
        "controlnet": "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors",
    },
}

COMMON_FILES = [
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_int8_convrot.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
]

PRESET_EXTRAS = {
    "fl2va": [
        "__DIFF_FL2VA__",
        "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    ],
    "ref2va": [
        "__DIFF_REF2VA__",
        "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    ],
    "controlnet": [
        "__DIFF_REF2VA__",
        "__CONTROLNET__",
        "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    ],
    "all": [
        "__DIFF_FL2VA__",
        "__DIFF_REF2VA__",
        "__CONTROLNET__",
        "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    ],
}


def run(cmd: str, check: bool = True) -> int:
    print(f">>> {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check).returncode


def resolve_files(preset: str, quant: str) -> list[str]:
    if quant not in DIFFUSION_VARIANTS:
        raise ValueError(f"Unsupported H3_QUANT={quant!r}; choose from {list(DIFFUSION_VARIANTS)}")
    if preset not in PRESET_EXTRAS:
        raise ValueError(f"Unsupported H3_PRESET={preset!r}; choose from {list(PRESET_EXTRAS)}")
    qmap = DIFFUSION_VARIANTS[quant]
    out = list(COMMON_FILES)
    for item in PRESET_EXTRAS[preset]:
        if item == "__DIFF_FL2VA__":
            out.append(qmap["fl2va"])
        elif item == "__DIFF_REF2VA__":
            out.append(qmap["ref2va"])
        elif item == "__CONTROLNET__":
            out.append(qmap["controlnet"])
        else:
            out.append(item)
    return out


def drive_is_mounted() -> bool:
    return Path("/content/drive/MyDrive").is_dir()


def setup_drive_links() -> bool:
    if not drive_is_mounted():
        print("[DRIVE] /content/drive/MyDrive not mounted (running in local NVMe mode).", flush=True)
        return False

    print(f"[DRIVE] Detected Google Drive! Linking workspace at {DRIVE_ROOT}", flush=True)
    for sub in ("inputs", "outputs", "workflows", "models"):
        (DRIVE_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # Link ComfyUI output -> Drive outputs so generated MP4s persist automatically
    comfy_out = COMFY_DIR / "output"
    drive_out = DRIVE_ROOT / "outputs"
    if comfy_out.is_symlink():
        comfy_out.unlink()
    elif comfy_out.exists():
        # Copy any existing files before replacing with symlink
        for item in comfy_out.iterdir():
            dst = drive_out / item.name
            if not dst.exists():
                if item.is_dir():
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)
        shutil.rmtree(comfy_out)
    comfy_out.symlink_to(drive_out)

    # Copy any Drive workflows into ComfyUI user workflows folder
    wf_dst = COMFY_DIR / "user" / "default" / "workflows"
    wf_dst.mkdir(parents=True, exist_ok=True)
    for wf in (DRIVE_ROOT / "workflows").glob("*.json"):
        shutil.copy2(wf, wf_dst / wf.name)

    # Report Drive free space
    du = shutil.disk_usage(DRIVE_ROOT)
    print(f"[DRIVE] Free space: {du.free / (1024**3):.1f} GB / {du.total / (1024**3):.1f} GB", flush=True)
    return True


def ensure_comfyui() -> None:
    if not COMFY_DIR.exists():
        run(f"git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git {COMFY_DIR}")
    else:
        print("[COMFY] /content/ComfyUI already present.", flush=True)

    # Ensure core deps installed while keeping Colab's preinstalled PyTorch+CUDA intact
    try:
        import comfy_kitchen  # noqa: F401
        import huggingface_hub  # noqa: F401
        print("[COMFY] Core Python deps already installed.", flush=True)
    except ImportError:
        run(
            f"uv pip install --system --quiet -r {COMFY_DIR}/requirements.txt "
            "huggingface_hub comfy-kitchen 2>&1 || "
            f"pip install -q -r {COMFY_DIR}/requirements.txt huggingface_hub comfy-kitchen"
        )


def download_weights(files: list[str], has_drive: bool) -> None:
    from huggingface_hub import hf_hub_download

    drive_models = DRIVE_ROOT / "models"
    drive_free_gb = (shutil.disk_usage(DRIVE_ROOT).free / (1024**3)) if has_drive else 0.0

    for rel in files:
        local_path = MODELS_DIR / rel
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if local_path.exists() and local_path.stat().st_size > 1024 * 1024:
            print(f"[SKIP] {rel} ({local_path.stat().st_size / (1024**3):.2f} GB)", flush=True)
            continue

        # Reuse cached weight from Google Drive if user pre-stored it there
        drive_path = drive_models / rel
        if has_drive and drive_path.exists() and drive_path.stat().st_size > 1024 * 1024:
            ts = time.time()
            print(f"[DRIVE->NVME] Copying cached {rel} to fast local SSD ...", flush=True)
            shutil.copy2(drive_path, local_path)
            dt = time.time() - ts
            gb = local_path.stat().st_size / (1024**3)
            print(f"[OK]   Copied {gb:.2f} GB in {dt:.1f}s", flush=True)
            continue

        ts = time.time()
        print(f"[HF]   Downloading {rel} ...", flush=True)
        downloaded = Path(hf_hub_download(repo_id=REPO, filename=rel, local_dir=str(MODELS_DIR)))
        dt = time.time() - ts
        gb = downloaded.stat().st_size / (1024**3)
        print(f"[OK]   {rel} ({gb:.2f} GB in {dt:.1f}s, {gb*1024/max(dt,0.1):.0f} MB/s)", flush=True)

        if CACHE_TO_DRIVE and has_drive and drive_free_gb > gb + 20.0:
            drive_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[CACHE] Mirroring {rel} to Google Drive ...", flush=True)
            shutil.copy2(downloaded, drive_path)
            drive_free_gb -= gb


def start_comfyui() -> None:
    # Check if already running and healthy
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=2) as r:
            if r.status == 200:
                print(f"[SERVER] ComfyUI already running on http://127.0.0.1:{PORT}", flush=True)
                return
    except Exception:
        pass

    subprocess.run("pkill -f 'ComfyUI/main.py' || true", shell=True)
    time.sleep(1)

    log_file = open("/content/comfyui.log", "ab")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(COMFY_DIR / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--disable-auto-launch",
        ],
        cwd=str(COMFY_DIR),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(f"[SERVER] Launched ComfyUI PID={proc.pid}, waiting for port {PORT} ...", flush=True)

    for _ in range(90):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=2) as r:
                stats = json.load(r)
                ver = stats.get("system", {}).get("comfyui_version", "unknown")
                devs = stats.get("devices", [])
                gpu = devs[0].get("name", "unknown") if devs else "unknown"
                print(f"[READY] ComfyUI {ver} LIVE on port {PORT} | GPU={gpu}", flush=True)
                return
        except Exception:
            time.sleep(1)

    print("[ERROR] ComfyUI failed to start! Log tail:", flush=True)
    print(Path("/content/comfyui.log").read_text(errors="ignore")[-3000:], flush=True)
    sys.exit(1)


def start_cloudflare_tunnel() -> None:
    cf = Path("/usr/local/bin/cloudflared")
    if not cf.exists():
        run(
            "curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"
        )
    subprocess.run("pkill -f 'cloudflared tunnel' || true", shell=True)
    time.sleep(1)
    log_path = Path("/content/cloudflared.log")
    if log_path.exists():
        log_path.unlink()
    log_f = open(log_path, "wb")
    subprocess.Popen(
        ["/usr/local/bin/cloudflared", "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    import re
    for _ in range(30):
        time.sleep(1)
        if log_path.exists():
            txt = log_path.read_text(errors="ignore")
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
            if m:
                print(f"[TUNNEL] ComfyUI Web UI URL: {m.group(0)}", flush=True)
                return
    print("[TUNNEL] Tunnel started but URL not detected yet; check /content/cloudflared.log", flush=True)


def main() -> None:
    t0 = time.time()
    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(
        f"[INIT] GPU={gpu_name} ({vram_gb:.1f} GB) | torch={torch.__version__} | "
        f"preset={PRESET} | quant={QUANT}",
        flush=True,
    )
    ensure_comfyui()
    has_drive = setup_drive_links()
    files = resolve_files(PRESET, QUANT)
    download_weights(files, has_drive)
    start_comfyui()
    if START_TUNNEL:
        start_cloudflare_tunnel()
    print(f"[BOOTSTRAPPED] Ready in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
