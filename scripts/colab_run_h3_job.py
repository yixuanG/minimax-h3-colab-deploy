#!/usr/bin/env python3
"""Remote MiniMax H3 ComfyUI API job runner executed on Colab VM.

Reads job spec JSON from /content/h3_job.json (uploaded by h3ctl.py),
auto-downloads any missing model files for the requested mode, submits the
workflow to local ComfyUI (127.0.0.1:8188), streams logs & GPU metrics, and
prints RESULT_FILE=<path> on success.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

COMFY_DIR = Path("/content/ComfyUI")
MODELS_DIR = COMFY_DIR / "models"
INPUT_DIR = COMFY_DIR / "input"
OUTPUT_DIR = COMFY_DIR / "output"
REPO = "Comfy-Org/MiniMax-H3"
JOB_PATH = Path(os.environ.get("H3_JOB_JSON", "/content/h3_job.json"))
PORT = int(os.environ.get("H3_PORT", "8188"))


def snap_frames(seconds: float) -> int:
    raw = max(5, round(seconds * 24))
    return raw + (5 - (raw % 17)) % 17


def ensure_file(rel: str) -> str:
    dst = MODELS_DIR / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        return dst.name

    drive_cache = Path("/content/drive/MyDrive/MiniMaxH3/models") / rel
    if drive_cache.exists() and drive_cache.stat().st_size > 1024 * 1024:
        print(f"[DRIVE->NVME] Copying {rel} ...", flush=True)
        shutil.copy2(drive_cache, dst)
        return dst.name

    from huggingface_hub import hf_hub_download

    ts = time.time()
    print(f"[HF] Auto-downloading required weight {rel} ...", flush=True)
    downloaded = Path(hf_hub_download(repo_id=REPO, filename=rel, local_dir=str(MODELS_DIR)))
    dt = time.time() - ts
    gb = downloaded.stat().st_size / (1024**3)
    print(f"[OK] {rel} ({gb:.2f} GB in {dt:.1f}s)", flush=True)
    return downloaded.name


def stage_input(path_str: str) -> str:
    """Ensure input file exists inside ComfyUI/input/ and return its basename."""
    src = Path(path_str)
    if not src.exists():
        # Also allow looking inside Google Drive inputs directory
        drive_candidate = Path("/content/drive/MyDrive/MiniMaxH3/inputs") / path_str
        if drive_candidate.exists():
            src = drive_candidate
        elif (INPUT_DIR / path_str).exists():
            return path_str
        else:
            raise FileNotFoundError(f"Input asset not found on VM: {path_str}")
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = INPUT_DIR / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst.name


def build_graph(job: dict) -> dict:
    mode = job.get("mode", "t2v").lower()
    quant = job.get("quant", "int8_convrot").lower()
    prompt = job["prompt"]
    width = int(job.get("width", 1344))
    height = int(job.get("height", 768))
    seconds = float(job.get("seconds", 5.0))
    length = int(job["length"]) if job.get("length") else snap_frames(seconds)
    steps = int(job.get("steps", 4))
    seed = int(job.get("seed", int(time.time()) % 2_000_000_000))
    prefix = job.get("prefix", f"video/h3_{mode}_{int(time.time())}")
    use_turbo = bool(job.get("turbo", True))

    clip_name = ensure_file("text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    vvae_name = ensure_file("vae/minimax_h3_video_vae_int8_convrot.safetensors")
    avae_name = ensure_file("vae/minimax_h3_audio_vae_fp32.safetensors")

    diff_suffix = {
        "int8_convrot": "pruned_int8_convrot.safetensors",
        "w6a8": "pruned_w6a8.safetensors",
        "bf16": "pruned_bf16.safetensors",
    }[quant]

    graph: dict[str, dict] = {
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vvae_name}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": avae_name}},
    }

    if mode in ("t2v", "i2v", "fl2v"):
        unet_name = ensure_file(f"diffusion_models/minimax_h3_fl2va_{diff_suffix}")
        graph["1"] = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        }
        model_ref = ["1", 0]
        if use_turbo:
            if steps <= 4:
                lora_rel = "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
            else:
                lora_rel = "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
            lora_name = ensure_file(lora_rel)
            graph["2"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": lora_name, "strength_model": 1.0},
            }
            model_ref = ["2", 0]

        cond_inputs: dict = {
            "clip": ["3", 0],
            "vae": ["4", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": length,
        }
        if job.get("first_frame"):
            fn = stage_input(job["first_frame"])
            graph["20"] = {"class_type": "LoadImage", "inputs": {"image": fn}}
            cond_inputs["first_frame"] = ["20", 0]
        if job.get("last_frame"):
            fn = stage_input(job["last_frame"])
            graph["21"] = {"class_type": "LoadImage", "inputs": {"image": fn}}
            cond_inputs["last_frame"] = ["21", 0]

        graph["6"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": cond_inputs}

    elif mode in ("r2v", "controlnet"):
        unet_name = ensure_file(f"diffusion_models/minimax_h3_ref2va_{diff_suffix}")
        graph["1"] = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        }
        model_ref = ["1", 0]
        if use_turbo:
            lora_name = ensure_file("loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
            graph["2"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": lora_name, "strength_model": 1.0},
            }
            model_ref = ["2", 0]

        if mode == "controlnet":
            if not job.get("control_video"):
                raise ValueError("mode=controlnet requires --control-video")
            patch_rel = (
                "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors"
                if quant == "bf16"
                else "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"
            )
            patch_name = ensure_file(patch_rel)
            ctrl_fn = stage_input(job["control_video"])
            graph["30"] = {"class_type": "ModelPatchLoader", "inputs": {"name": patch_name}}
            graph["31"] = {"class_type": "LoadVideo", "inputs": {"file": ctrl_fn}}
            graph["32"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["31", 0]}}
            graph["33"] = {
                "class_type": "MiniMaxH3FunControlNetApply",
                "inputs": {
                    "model": model_ref,
                    "model_patch": ["30", 0],
                    "vae": ["4", 0],
                    "control_video": ["32", 0],
                    "strength": float(job.get("control_strength", 1.0)),
                    "start_percent": float(job.get("control_start", 0.0)),
                    "end_percent": float(job.get("control_end", 1.0)),
                },
            }
            model_ref = ["33", 0]

        cond_inputs = {
            "clip": ["3", 0],
            "vae": ["4", 0],
            "audio_vae": ["5", 0],
            "prompt": prompt,
            "width": width,
            "height": height,
            "length": length,
            "ref_image_size": job.get("ref_image_size", "match"),
        }
        ref_images = job.get("ref_images") or []
        for idx, img_path in enumerate(ref_images):
            fn = stage_input(img_path)
            nid = str(40 + idx)
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": fn}}
            cond_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]

        if job.get("ref_video"):
            vfn = stage_input(job["ref_video"])
            graph["55"] = {"class_type": "LoadVideo", "inputs": {"file": vfn}}
            graph["56"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["55", 0]}}
            cond_inputs["ref_videos.ref_video_0"] = ["56", 0]

        graph["6"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond_inputs}
    else:
        raise ValueError(f"Unsupported mode={mode!r}")

    graph.update(
        {
            "7": {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["6", 0]}},
            "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
            "9": {
                "class_type": "BasicScheduler",
                "inputs": {"model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0},
            },
            "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
            "11": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["10", 0],
                    "guider": ["7", 0],
                    "sampler": ["8", 0],
                    "sigmas": ["9", 0],
                    "latent_image": ["6", 1],
                },
            },
            "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
            "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
            "14": {
                "class_type": "CreateVideo",
                "inputs": {
                    "images": ["12", 0],
                    "audio": ["13", 0],
                    "fps": 24,
                    "bit_depth": "auto",
                    "color_space": "sRGB",
                },
            },
            "15": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["14", 0],
                    "filename_prefix": prefix,
                    "format": "auto",
                    "codec": "auto",
                },
            },
        }
    )
    return graph


def main() -> None:
    job = json.loads(JOB_PATH.read_text())
    print(f"[JOB] mode={job.get('mode')} {job.get('width',1344)}x{job.get('height',768)} "
          f"seconds={job.get('seconds',5)} steps={job.get('steps',4)}", flush=True)
    graph = build_graph(job)

    payload = json.dumps({"prompt": graph, "client_id": "h3ctl"}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            res = json.load(r)
    except urllib.error.HTTPError as e:
        print(f"[ERROR] ComfyUI HTTP {e.code}: {e.read().decode()}", flush=True)
        sys.exit(1)

    pid = res["prompt_id"]
    print(f"[QUEUED] prompt_id={pid}", flush=True)
    t0 = time.time()
    log_path = Path("/content/comfyui.log")
    last_pos = log_path.stat().st_size if log_path.exists() else 0

    while True:
        time.sleep(5)
        if log_path.exists():
            with open(log_path, "rb") as f:
                f.seek(last_pos)
                chunk = f.read().decode(errors="ignore")
                last_pos = f.tell()
                if chunk.strip():
                    for line in chunk.strip().splitlines()[-6:]:
                        print(f"  [comfy] {line}", flush=True)

        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/history/{pid}", timeout=10) as r:
            hist = json.load(r)
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            dt = time.time() - t0
            print(f"[DONE in {dt:.1f}s] status={st.get('status_str')}", flush=True)
            if st.get("status_str") != "success":
                print(json.dumps(st, indent=2), flush=True)
                sys.exit(1)

            saved = []
            for _nid, out_dict in entry.get("outputs", {}).items():
                for key in ("images", "videos", "gifs"):
                    for item in out_dict.get(key, []):
                        sub = item.get("subfolder", "")
                        fn = item["filename"]
                        fp = (OUTPUT_DIR / sub / fn) if sub else (OUTPUT_DIR / fn)
                        if fp.exists():
                            saved.append(fp)
            if not saved:
                print("[ERROR] Job succeeded but no output file located in history:", entry.get("outputs"), flush=True)
                sys.exit(1)
            for fp in saved:
                print(f"RESULT_FILE={fp}", flush=True)
                print(f"[SIZE] {fp.name}: {fp.stat().st_size / (1024*1024):.2f} MB", flush=True)
            return

        elapsed = int(time.time() - t0)
        if elapsed % 20 < 5:
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip()
            print(f"  [{elapsed:4d}s] GPU: {gpu}", flush=True)


if __name__ == "__main__":
    main()
