# MiniMax H3 开源版 × Google Colab CLI 一键部署与 Agent 自然语言操控指南

> **架构原则**：采用 **100% 官方现成方案**（上游原版 **ComfyUI 0.48+** + Hugging Face 官方 **`Comfy-Org/MiniMax-H3`** 权重与工作流模板），零魔改、零第三方脆弱分支，由本地总控 CLI [h3ctl.py](../h3ctl.py) 通过 `colab` CLI 驱动，原生支持 **Google Drive 持久化**、**本地原生 SSH 映射 ComfyUI Web UI（`http://127.0.0.1:8188`）** 与 **自然语言 Agent 操控**。

---

## 一、 实测基准（Colab L4 实机验证）

- **实测环境**：Colab `L4`（`23 GB VRAM / 52 GB RAM / 236 GB SSD`），预装 `CUDA 13.0 / PyTorch 2.14.1+cu130` 与 `comfy_kitchen` CUDA 原生加速内核。
- **算力消耗率**：`L4` 仅 **`2.73 CU/hr`**（秒级分配，避免高峰期 `A100/H100/G4` 报 `503` 排队问题）。
- **冷启动耗时**：
  - 安装官方 ComfyUI：`~20 秒`
  - 高速下载核心权重（`41 GB`，含 `Qwen3-VL-32B NVFP4` + `FL2VA int8_convrot` + 音视频双 VAE + 4/8 步 Turbo LoRA）：`~2 分 15 秒`（Colab 内网实测峰值 **`349 MB/s`**）
  - 启动 ComfyUI 服务：`~10 秒`
  - **从零冷启动到可出片总耗时：`< 3 分钟`**
- **出片速度与成本（实测）**：
  - `1344×768 · 24fps · 5.17 秒（124 帧）` 文生视频 + 原生 `32 kHz` 立体声（4 步 Turbo）：冷加载首条 `331.9 秒`（`~50.5s/步`），热机约 `~4 分钟`，单条约 **`0.20 CU`**；
  - `1344×768 · 24fps · 3.04 秒（73 帧）` Blender 3D 图生视频 + 原生立体声（4 步 Turbo）：热机实测 **`141.4 秒`**（`~26.5s/步`），单条仅约 **`0.11 CU`**。

---

## 二、 Google Drive 持久化准备（可选，只需做一次）

> **账号核对提醒**：Google Colab 只能挂载与 `colab whoami` **同一 Google 账号**的 Google Drive。若你的桌面 Drive 客户端登录了其他账号，请先核对后再放文件。

1. 将本仓库的云盘模板文件夹 [gdrive_bundle/MiniMaxH3](../gdrive_bundle/MiniMaxH3) 上传/复制到你的 Colab 同账号 Google Drive 根目录，使其云端路径为：
   `MyDrive/MiniMaxH3/`
   内部结构已预置好：
   - `bootstrap_from_drive.py` — 一键启动引导脚本
   - `workflows/` — 官方 6 套 MiniMax H3 ComfyUI 工作流 JSON（T2V / I2V / 续拍 / R2V / 多帧参考 / Fun ControlNet Union 3D 控制）
   - `inputs/` — 提前放入 **Blender 3D 渲染图、三视图、深度/线稿视频、人物定妆照**
   - `outputs/` — 启动后自动软链到 ComfyUI 输出目录，生成的所有 `.mp4` 永久保存在云盘
   - `models/` — 可选权重缓存目录（若云盘剩余空间 `>= 60 GB` 且启动时加 `--cache-to-drive` 会自动缓存；否则默认走 Colab 本地 `236 GB` 高速 SSD 从 HF 300+ MB/s 秒拉，**不占免费 15GB 云盘额度**）
2. 首次挂载 Google Drive 时，在终端执行一次授权命令并在浏览器用同一 Google 账号点击“允许”：
   ```bash
   python3 h3ctl.py mount-drive
   ```
   *(若不挂载云盘也完全可用：`h3ctl.py` 会自动将本地素材 `colab upload` 到云端，出片后自动 `colab download` 到本地 `outputs/` 目录。)*

---

## 三、 Colab CLI 一键启动与常用命令

### 1. 一键租卡 + 部署 + 启动（含本地映射 Web UI）
```bash
# 最稳最快：直接租 L4（2.73 CU/hr 秒开），部署 FL2VA + 4/8步 Turbo 并映射 Web UI 到本机 http://127.0.0.1:8188
./start_colab_h3.sh --gpu L4 --preset fl2va --tunnel

# 如需顺带交互挂载 Google Drive：
./start_colab_h3.sh --gpu L4 --preset fl2va --drive --tunnel

# 若想连同 Ref2VA（多图参考）+ Fun ControlNet Union 2.0（3D 深度/线稿控视频）一次装齐：
./start_colab_h3.sh --gpu L4 --preset all --tunnel

# 若想优先尝试 A100/H100/G4，失败自动回退 L4：
./start_colab_h3.sh --gpu auto --preset fl2va --tunnel
```

### 2. 打开 ComfyUI 网页界面（原生加密 SSH 隧道，零 429 限流）
```bash
python3 h3ctl.py tunnel --bg
# 浏览器打开 http://127.0.0.1:8188
```

### 3. 用完立刻关机省算力
```bash
python3 h3ctl.py down
```

---

## 四、 在 Agent（如 AGY）中自然语言操控映射

| 自然语言指令示例 | 对应执行命令 |
| :--- | :--- |
| “帮我开一台 Colab L4 显卡把 MiniMax H3 拉起来，顺便把 Web 界面映射到本机 8188” | `python3 h3ctl.py up --gpu L4 --preset fl2va --tunnel` |
| “文生一条 5 秒硬科幻机械视频，带环境和机械音效” | `python3 h3ctl.py gen --mode t2v --prompt "..." --seconds 5 --steps 4` |
| “把我 Blender 渲染的 `inputs/bike_f0.png`（可选加尾帧 `bike_f1.png`）喂给 MiniMax H3，生成 5 秒带音效写实镜头” | `python3 h3ctl.py gen --mode i2v --first-frame inputs/bike_f0.png --prompt "..." --seconds 5 --steps 8` |
| “把 Google Drive `inputs/` 里的三视图和人物定妆照喂给 Ref2VA，按 `<Picture 1>` `<Picture 2>` 生成 5 秒视频” | `python3 h3ctl.py gen --mode r2v --ref-image drive:box_front.png --ref-image drive:hero.png --prompt "Use <Picture 1> and <Picture 2>..." --seconds 5 --steps 4` |
| “用 Blender 导出的 3D 深度/线稿视频 `inputs/bike_depth.mp4` 走 Fun ControlNet Union 2.0 锁死齿轮运动，再结合参考图转写实” | `python3 h3ctl.py gen --mode controlnet --control-video inputs/bike_depth.mp4 --ref-image inputs/bike_hero.png --prompt "..." --strength 1.0 --seconds 5 --steps 4` |
| “查一下现在 Colab 显卡状态和剩余 CU” | `python3 h3ctl.py status` |
| “收工，把 Colab 显卡关掉别烧算力了” | `python3 h3ctl.py down` |
