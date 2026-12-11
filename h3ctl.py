#!/usr/bin/env python3
"""One-click Google Colab CLI orchestrator for Open-Weights MiniMax H3 (ComfyUI).

Designed for both direct terminal one-liners AND natural-language control via AGY.

Examples:
  # 1. One-click rent GPU + deploy ComfyUI + MiniMax H3 (auto-links Google Drive if mounted)
  python3 h3ctl.py up --gpu L4 --preset fl2va

  # 2. Mount Google Drive (first time requires one browser click for your Colab account)
  python3 h3ctl.py mount-drive

  # 3. Generate Text-to-Video + Native Stereo Audio
  python3 h3ctl.py gen --mode t2v --prompt "..." --seconds 5 --steps 4

  # 4. Generate Image-to-Video from Blender 3D rendered first (and optional last) frame
  python3 h3ctl.py gen --mode i2v --first-frame inputs/machine_f0.png --prompt "..." --seconds 5 --steps 8

  # 5. Multi-image Reference-to-Video (3D mechanical turnarounds + character refs)
  python3 h3ctl.py gen --mode r2v --ref-image inputs/box_front.png --ref-image inputs/linyan.png \\
      --prompt "Use <Picture 1> and <Picture 2> ..." --seconds 5 --steps 4

  # 6. 3D Blender Depth/Canny/Pose Video -> Photoreal Video via Fun ControlNet Union 2.0
  python3 h3ctl.py gen --mode controlnet --control-video inputs/bike_depth.mp4 \\
      --ref-image inputs/bike_hero.png --prompt "..." --strength 1.0 --seconds 5 --steps 4

  # 7. Open ComfyUI Web UI via Cloudflare Quick Tunnel
  python3 h3ctl.py tunnel

  # 8. Stop Colab GPU VM immediately (zero idle CU burn)
  python3 h3ctl.py down
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "scripts"
OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_SESSION = os.environ.get("H3_SESSION", "minimax-h3")
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/MiniMaxH3"


def run_cmd(cmd: list[str], *, timeout: int | None = None, check: bool = True, capture: bool = False):
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(
        cmd,
        timeout=timeout,
        check=check,
        text=True,
        capture_output=capture,
    )


def session_exists(session: str) -> bool:
    p = subprocess.run(["colab", "sessions"], text=True, capture_output=True)
    return f"[{session}]" in (p.stdout + p.stderr)


def provision_gpu(session: str, gpu: str) -> str:
    if session_exists(session):
        print(f"[h3ctl] Reusing active Colab session '{session}'.", flush=True)
        return gpu

    candidates = ["A100", "H100", "G4", "L4"] if gpu.lower() == "auto" else [gpu.upper()]
    for tier in candidates:
        print(f"[h3ctl] Provisioning Colab GPU '{tier}' (session={session}) ...", flush=True)
        try:
            p = subprocess.run(
                ["colab", "new", "-s", session, "--gpu", tier],
                timeout=35,
            )
            if p.returncode == 0:
                print(f"[h3ctl] Provisioned {tier} successfully!", flush=True)
                return tier
        except subprocess.TimeoutExpired:
            print(f"[h3ctl] GPU '{tier}' timed out (>35s, likely 503 capacity). Trying next tier...", flush=True)
            if session_exists(session):
                return tier
    raise SystemExit(f"[ERROR] Failed to provision any GPU from {candidates}. Try `--gpu L4` or check `colab usage`.")


def cmd_up(args: argparse.Namespace) -> None:
    provision_gpu(args.session, args.gpu)

    if args.drive:
        print("[h3ctl] Mounting Google Drive via `colab drivemount` ...", flush=True)
        print("[h3ctl] NOTE: Ensure browser consent uses the same Google account shown by `colab whoami`.", flush=True)
        run_cmd(["colab", "drivemount", "-s", args.session])

    env_flags = [
        "--env", f"H3_PRESET={args.preset}",
        "--env", f"H3_QUANT={args.quant}",
        "--env", f"H3_DRIVE_ROOT={args.drive_root}",
        "--env", f"H3_CACHE_TO_DRIVE={'1' if args.cache_to_drive else '0'}",
        "--env", "H3_START_TUNNEL=0",
    ]
    run_cmd([
        "colab", "exec", "-s", args.session, "--timeout", "0",
        *env_flags,
        "-f", str(SCRIPTS_DIR / "colab_bootstrap_h3.py"),
    ])
    if args.tunnel:
        tun_ns = argparse.Namespace(
            session=args.session,
            local_port=args.local_port,
            remote_port=8188,
            bg=True,
            cloudflare=False,
        )
        cmd_tunnel(tun_ns)
    run_cmd(["colab", "usage"], check=False)


def cmd_mount_drive(args: argparse.Namespace) -> None:
    if not session_exists(args.session):
        raise SystemExit(f"[ERROR] Session '{args.session}' is not running. Run `h3ctl.py up` first.")
    run_cmd(["colab", "whoami"], check=False)
    print("[h3ctl] Starting interactive `colab drivemount` (approve with the account above)...", flush=True)
    run_cmd(["colab", "drivemount", "-s", args.session])
    # Re-run bootstrap link stage so ComfyUI/output symlinks to Drive immediately
    run_cmd([
        "colab", "exec", "-s", args.session, "--timeout", "120",
        "--env", f"H3_DRIVE_ROOT={args.drive_root}",
        "--env", f"H3_PRESET={args.preset}",
        "-f", str(SCRIPTS_DIR / "colab_bootstrap_h3.py"),
    ])


def upload_if_local(session: str, path_str: str) -> str:
    """Upload a local asset to /content/ComfyUI/input/ unless prefixed with `drive:` or `/content/`."""
    if path_str.startswith("drive:"):
        rel = path_str[len("drive:"):].lstrip("/")
        return f"{DEFAULT_DRIVE_ROOT}/inputs/{rel}"
    if path_str.startswith("/content/"):
        return path_str

    local = Path(path_str).expanduser().resolve()
    if not local.exists():
        raise FileNotFoundError(f"Local input file not found: {local}")
    remote = f"/content/ComfyUI/input/{local.name}"
    run_cmd(["colab", "upload", "-s", session, str(local), remote])
    return remote


def cmd_gen(args: argparse.Namespace) -> None:
    if not session_exists(args.session):
        if args.auto_up:
            up_ns = argparse.Namespace(
                session=args.session,
                gpu=args.gpu,
                preset="controlnet" if args.mode == "controlnet" else ("ref2va" if args.mode == "r2v" else "fl2va"),
                quant=args.quant,
                drive=False,
                drive_root=DEFAULT_DRIVE_ROOT,
                cache_to_drive=False,
                tunnel=False,
            )
            cmd_up(up_ns)
        else:
            raise SystemExit(f"[ERROR] Session '{args.session}' is not running. Run `h3ctl.py up` first (or pass `--auto-up`).")

    prompt_text = args.prompt
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if not prompt_text:
        raise SystemExit("[ERROR] Provide --prompt or --prompt-file.")

    job: dict = {
        "mode": args.mode,
        "quant": args.quant,
        "prompt": prompt_text,
        "width": args.width,
        "height": args.height,
        "seconds": args.seconds,
        "steps": args.steps,
        "turbo": not args.no_turbo,
        "seed": args.seed if args.seed is not None else int(time.time()) % 2_000_000_000,
        "prefix": args.prefix or f"video/h3_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}",
        "ref_image_size": args.ref_image_size,
        "control_strength": args.strength,
    }
    if args.length:
        job["length"] = args.length
    if args.first_frame:
        job["first_frame"] = upload_if_local(args.session, args.first_frame)
    if args.last_frame:
        job["last_frame"] = upload_if_local(args.session, args.last_frame)
    if args.ref_image:
        job["ref_images"] = [upload_if_local(args.session, p) for p in args.ref_image]
    if args.ref_video:
        job["ref_video"] = upload_if_local(args.session, args.ref_video)
    if args.control_video:
        job["control_video"] = upload_if_local(args.session, args.control_video)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(job, tf, ensure_ascii=False, indent=2)
        tmp_job = tf.name

    try:
        run_cmd(["colab", "upload", "-s", args.session, tmp_job, "/content/h3_job.json"])
    finally:
        Path(tmp_job).unlink(missing_ok=True)

    proc = subprocess.Popen(
        [
            "colab", "exec", "-s", args.session, "--timeout", "0",
            "-f", str(SCRIPTS_DIR / "colab_run_h3_job.py"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    result_files: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        m = re.match(r"RESULT_FILE=(.+)", line.strip())
        if m:
            result_files.append(m.group(1).strip())
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(rc)

    if not args.no_download and result_files:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        for rf in result_files:
            out_name = args.out if (args.out and len(result_files) == 1) else Path(rf).name
            dst = Path(out_name) if Path(out_name).is_absolute() else (OUTPUTS_DIR / out_name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            run_cmd(["colab", "download", "-s", args.session, rf, str(dst)])
            print(f"[SAVED] {dst}", flush=True)


def cmd_tunnel(args: argparse.Namespace) -> None:
    if not session_exists(args.session):
        raise SystemExit(f"[ERROR] Session '{args.session}' is not running.")
    if args.cloudflare:
        run_cmd([
            "colab", "exec", "-s", args.session, "--timeout", "60",
            "-f", str(SCRIPTS_DIR / "colab_tunnel.py"),
        ])
        return

    local_port = args.local_port
    remote_port = args.remote_port
    ssh_cmd = [
        "ssh", "-N",
        "-L", f"{local_port}:127.0.0.1:{remote_port}",
        "-o", f"ProxyCommand=colab ssh --proxy-mode -s {args.session}",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ServerAliveInterval=30",
        "root@colab",
    ]
    if args.bg:
        pid_file = ROOT / f".tunnel_{args.session}.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text().strip()), 15)
            except Exception:
                pass
        proc = subprocess.Popen(ssh_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        pid_file.write_text(str(proc.pid))
        import urllib.request
        for _ in range(15):
            time.sleep(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{local_port}/system_stats", timeout=2) as r:
                    if r.status == 200:
                        print(f"[TUNNEL READY] Open ComfyUI Web UI at: http://127.0.0.1:{local_port} (PID={proc.pid})", flush=True)
                        return
            except Exception:
                pass
        print(f"[TUNNEL] SSH forward started (PID={proc.pid}) -> http://127.0.0.1:{local_port}", flush=True)
    else:
        print(f"[TUNNEL] Forwarding http://127.0.0.1:{local_port} -> Colab({args.session}):{remote_port} (Ctrl+C to close)", flush=True)
        run_cmd(ssh_cmd, check=False)


def cmd_status(args: argparse.Namespace) -> None:
    run_cmd(["colab", "sessions"], check=False)
    run_cmd(["colab", "usage"], check=False)
    if session_exists(args.session):
        run_cmd(["colab", "status", "-s", args.session], check=False)


def cmd_down(args: argparse.Namespace) -> None:
    pid_file = ROOT / f".tunnel_{args.session}.pid"
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text().strip()), 15)
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)
    if session_exists(args.session):
        run_cmd(["colab", "stop", "-s", args.session])
    else:
        print(f"[h3ctl] Session '{args.session}' already stopped.", flush=True)
    run_cmd(["colab", "sessions"], check=False)
    run_cmd(["colab", "usage"], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="One-click Colab CLI Controller for MiniMax H3 (ComfyUI)")
    ap.add_argument("-s", "--session", default=DEFAULT_SESSION, help=f"Colab session name (default: {DEFAULT_SESSION})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="Rent GPU + deploy ComfyUI + download MiniMax H3 + start server")
    p_up.add_argument("--gpu", default="L4", help="GPU tier: L4 (instant, 2.73 CU/hr), A100, H100, G4, or auto")
    p_up.add_argument("--preset", default="fl2va", choices=["fl2va", "ref2va", "controlnet", "all"])
    p_up.add_argument("--quant", default="int8_convrot", choices=["int8_convrot", "w6a8", "bf16"])
    p_up.add_argument("--drive", action="store_true", help="Mount Google Drive via `colab drivemount` before bootstrap")
    p_up.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    p_up.add_argument("--cache-to-drive", action="store_true", help="Mirror downloaded HF weights into Google Drive")
    p_up.add_argument("--tunnel", action="store_true", help="Also open native Colab SSH tunnel to http://127.0.0.1:<local-port>")
    p_up.add_argument("--local-port", type=int, default=8188, help="Local port for ComfyUI Web UI tunnel (default: 8188)")
    p_up.set_defaults(func=cmd_up)

    p_dm = sub.add_parser("mount-drive", help="Mount Google Drive into running Colab session and link outputs/workflows")
    p_dm.add_argument("--drive-root", default=DEFAULT_DRIVE_ROOT)
    p_dm.add_argument("--preset", default="fl2va")
    p_dm.set_defaults(func=cmd_mount_drive)

    p_gen = sub.add_parser("gen", help="Submit a MiniMax H3 generation job (T2V / I2V / R2V / 3D ControlNet)")
    p_gen.add_argument("--mode", default="t2v", choices=["t2v", "i2v", "fl2v", "r2v", "controlnet"])
    p_gen.add_argument("--prompt", default="", help="Prompt describing visuals, camera, and native stereo audio")
    p_gen.add_argument("--prompt-file", default="", help="Read prompt from UTF-8 text file")
    p_gen.add_argument("--first-frame", default="", help="First keyframe image (local path or drive:<rel>)")
    p_gen.add_argument("--last-frame", default="", help="Optional last keyframe image (local path or drive:<rel>)")
    p_gen.add_argument("--ref-image", action="append", default=[], help="Reference image(s) for r2v/controlnet (repeatable)")
    p_gen.add_argument("--ref-video", default="", help="Optional reference video for r2v")
    p_gen.add_argument("--control-video", default="", help="Blender 3D depth/canny/pose video for mode=controlnet")
    p_gen.add_argument("--strength", type=float, default=1.0, help="Fun ControlNet strength (default: 1.0)")
    p_gen.add_argument("--ref-image-size", default="match", choices=["match", "max"])
    p_gen.add_argument("--width", type=int, default=1344)
    p_gen.add_argument("--height", type=int, default=768)
    p_gen.add_argument("--seconds", type=float, default=5.0, help="Duration in seconds (auto-snapped to 17k+5 @ 24fps)")
    p_gen.add_argument("--length", type=int, default=0, help="Explicit frame count override")
    p_gen.add_argument("--steps", type=int, default=4, help="4 or 8 with Turbo LoRA; 20 with --no-turbo")
    p_gen.add_argument("--no-turbo", action="store_true", help="Disable Turbo LoRA (use full base 20-step schedule)")
    p_gen.add_argument("--quant", default="int8_convrot", choices=["int8_convrot", "w6a8", "bf16"])
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--prefix", default="", help="Output prefix inside ComfyUI/output/")
    p_gen.add_argument("--out", default="", help="Local output filename or absolute path")
    p_gen.add_argument("--no-download", action="store_true", help="Keep output only on Colab/Drive")
    p_gen.add_argument("--auto-up", action="store_true", help="Auto-provision & bootstrap if session not running")
    p_gen.add_argument("--gpu", default="L4")
    p_gen.set_defaults(func=cmd_gen)

    p_tun = sub.add_parser("tunnel", help="Forward Colab ComfyUI Web UI to local http://127.0.0.1:8188 via native Colab SSH")
    p_tun.add_argument("--local-port", type=int, default=8188)
    p_tun.add_argument("--remote-port", type=int, default=8188)
    p_tun.add_argument("--bg", action="store_true", help="Run SSH port-forward in background and return immediately")
    p_tun.add_argument("--cloudflare", action="store_true", help="Fallback to Cloudflare Quick Tunnel instead of native SSH")
    p_tun.set_defaults(func=cmd_tunnel)

    p_st = sub.add_parser("status", help="Show active Colab sessions, GPU status, and CU balance")
    p_st.set_defaults(func=cmd_status)

    p_dn = sub.add_parser("down", help="Stop Colab session immediately to stop CU billing")
    p_dn.set_defaults(func=cmd_down)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
