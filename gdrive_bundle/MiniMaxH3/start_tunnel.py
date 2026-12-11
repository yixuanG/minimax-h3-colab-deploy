#!/usr/bin/env python3
"""Launch a Cloudflare Quick Tunnel on Colab exposing ComfyUI Web UI (port 8188)."""

import os
import re
import subprocess
import time
from pathlib import Path

PORT = int(os.environ.get("H3_PORT", "8188"))
cf = Path("/usr/local/bin/cloudflared")
if not cf.exists():
    subprocess.run(
        "curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
        "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
        shell=True,
        check=True,
    )

subprocess.run("pkill -f 'cloudflared tunnel' || true", shell=True)
time.sleep(1)

log_path = Path("/content/cloudflared.log")
if log_path.exists():
    log_path.unlink()

with open(log_path, "wb") as lf:
    subprocess.Popen(
        [str(cf), "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

for _ in range(30):
    time.sleep(1)
    if log_path.exists():
        txt = log_path.read_text(errors="ignore")
        m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", txt)
        if m:
            print(f"TUNNEL_URL={m.group(0)}", flush=True)
            raise SystemExit(0)

print("[ERROR] Could not acquire Cloudflare tunnel URL. Log:", flush=True)
print(log_path.read_text(errors="ignore")[-2000:], flush=True)
raise SystemExit(1)
