# 本地 HTTP 服务（本机部署辅助）

这是仓库里新增的本地部署辅助，用官方 Python 推理脚本（`examples/t2i/inference.py`、`examples/editing/inference.py`）在单卡上提供 HTTP 接口，方便调用已经下载到本机的 U1.6 权重。

**它不是官方 LightLLM + LightX2V 服务。** 官方生产部署是独立的 Docker 方案，见 [`docs/deployment_CN.md`](../../docs/deployment_CN.md)。本服务不做张量并行，也不兼容 LightLLM 的全部能力（图文交错流式、VQA 未实现）。

必须在 **Linux + CUDA** 的 GPU 服务器上运行，不能在 macOS 上加载或推理该模型。

默认权重路径面向已下载到服务器的目录，可用参数或环境变量覆盖：

| 用途 | 默认路径 | 环境变量 |
| --- | --- | --- |
| 主模型 | `/data/models/SenseNova-U1.6-8B-MoT` | `SENSENOVA_U1_MODEL_PATH` |
| LoRA 目录 | `/data/models/SenseNova-U1.6-8B-MoT-LoRAs` | `SENSENOVA_U1_LORA_PATH` |

本地目录存在且权重完整时，服务会设置离线标志并拒绝回退到 Hugging Face 网络下载。目录缺失或分片不完整会直接报错退出。

## 安装

在服务器上的仓库根目录：

```bash
uv sync --locked --python 3.11
source .venv/bin/activate
uv pip install -r examples/serving/requirements.txt
```

`fastapi` / `uvicorn` 是本辅助服务的额外依赖，没有写入官方 `pyproject.toml` / `uv.lock`，以免改动参考环境锁文件。

## 启动服务

默认绑定 `0.0.0.0:8000`，与现有 `examples/serving/client.py` 的 `http://0.0.0.0:8000/v1` 一致。不要默认改用 8100，那通常是访问机器的入口端口，可能已被占用。

```bash
# 单进程、单卡。用 CUDA_VISIBLE_DEVICES 选择 GPU。
CUDA_VISIBLE_DEVICES=0 python examples/serving/server.py
```

启动后可检查：

```bash
curl http://127.0.0.1:8000/health
```

常用参数（也可用同名环境变量覆盖部分默认值）：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/serving/server.py \
  --model_path /data/models/SenseNova-U1.6-8B-MoT \
  --lora_path /data/models/SenseNova-U1.6-8B-MoT-LoRAs \
  --host 0.0.0.0 --port 8000 \
  --vram_mode fast \
  --attn_backend auto \
  --device cuda
```

生成结果默认写到仓库里的 `outputs/serving/`（该目录已被 git 忽略），并在 JSON 里返回可直接打开的图片 URL。如果客户端看到的 Host 不是你希望对外公布的地址，可显式指定：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/serving/server.py \
  --port 8003 \
  --public_base_url http://8.152.159.194:8003
```

也可用环境变量 `PUBLIC_BASE_URL` 或 `SENSENOVA_U1_PUBLIC_BASE_URL`。保存目录可用 `--output_dir` 或 `SENSENOVA_U1_OUTPUT_DIR` 覆盖。

- `--vram_mode`：本服务默认 `fast`（可用 `SENSENOVA_U1_VRAM_MODE` 覆盖）。官方库和 CLI 示例在省略该参数时仍是 `full`，在 A100 40GB 上（尤其是修图）容易偏紧。80GB 显卡可以显式加 `--vram_mode full`。
- `--attn_backend`：默认 `auto`（能 import flash-attn 就用，否则回退 SDPA）。也可强制 `--attn_backend sdpa`。
- 服务在进程内持有一份模型，推理请求串行执行。不要用多 worker。

## 如何选择 LoRA

官方 `load_and_merge_lora_weight_from_safetensors` 接收的是**单个 `.safetensors` 文件**。默认 `--lora_path` 是包含 4 步 / 8 步 / ComfyUI 适配器的**目录**，因此启动时**不会自动合并**任何 LoRA，默认跑基座模型、`num_steps=50`。

LoRA 会原地写进权重，不能按请求热切换。需要 Turbo 时在启动时指定，例如 8 步适配器：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/serving/server.py \
  --lora_name 8step
```

等价于把 `--lora_path` 指到具体文件：

```bash
--lora_path /data/models/SenseNova-U1.6-8B-MoT-LoRAs/SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors
```

加载 8-step / 4-step LoRA 后，若请求未指定步数，默认 `num_steps` 会分别改为 8 或 4。查看当前加载情况：

```bash
curl http://127.0.0.1:8000/v1/loras
```

切换 LoRA 需要重启进程。基座和 Turbo 可分别开在不同 GPU / 端口上。

## 调用示例

生成或修图完成后，服务会把图片存到服务器本地，并在 JSON 里返回可直接打开的 HTTP 地址，例如 `http://8.152.159.194:8003/files/<id>.png`。默认不再返回完整的 base64；如需兼容旧调用，可在请求体或查询参数里加 `"return_base64": true`。

把 `HOST` 换成服务器地址（本机调试可用 `127.0.0.1:8000`）。

### 文生图（简化接口）

```bash
HOST=8.152.159.194:8003

curl -s http://$HOST/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "A cinematic mountain lake at sunrise, realistic photography.",
    "aspect_ratio": "1:1",
    "image_size": "2K",
    "num_steps": 50,
    "seed": 42
  }'
```

返回大致是：

```json
{
  "url": "http://8.152.159.194:8003/files/3f2c1a9b8d7e6c5b4a3210fedcba9876.png",
  "urls": ["http://8.152.159.194:8003/files/3f2c1a9b8d7e6c5b4a3210fedcba9876.png"],
  "images": ["http://8.152.159.194:8003/files/3f2c1a9b8d7e6c5b4a3210fedcba9876.png"],
  "width": 2048,
  "height": 2048,
  "seed": 42,
  "think": ""
}
```

把 `url` 粘到浏览器里即可查看图片，也可以再下载到本地：

```bash
curl -O http://8.152.159.194:8003/files/3f2c1a9b8d7e6c5b4a3210fedcba9876.png
```

`image_size` 可用 `1K` / `1.5K` / `2K`，或官方 bucket 写法如 `4m`。也可用 `"width": 1024, "height": 1024` 指定像素（需为 32 的倍数）。`cfg_scale`、`timestep_shift`、`think` 等可选字段也可放在同一 JSON 里。

### 图像编辑（简化接口）

用服务器本地路径：

```bash
curl -s http://$HOST/v1/images/edits \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Change the main title to SenseNova-U1 while preserving layout.",
    "image_path": "/path/to/input.png",
    "num_steps": 50,
    "seed": 42
  }' -o /tmp/edit.json
```

或直接上传文件：

```bash
curl -s http://$HOST/v1/images/edits \
  -F "prompt=Change the main title to SenseNova-U1 while preserving layout." \
  -F "image=@/path/to/input.png" \
  -F "num_steps=50" \
  -o /tmp/edit.json
```

未指定宽高时，默认按官方编辑脚本：保留输入图宽高比，并把像素量归一到约 2048×2048。返回格式与文生图相同：JSON 里的 `url` / `images` 是可直接打开的图片地址，而不是 base64。

### 使用官方 client.py（OpenAI 风格 `/v1/chat/completions`）

本服务的 `/v1/chat/completions` 与 `examples/serving/client.py` 的 **t2i / it2i** 请求格式兼容。client 默认 URL 是 `http://0.0.0.0:8000/v1`，从另一台机器调用时请改成服务器 IP：

```bash
# 文生图
python examples/serving/client.py \
  --mode t2i \
  --url http://127.0.0.1:8000/v1 \
  --prompt "A cinematic mountain lake at sunrise, realistic photography." \
  --aspect-ratio 1:1 --image-size 2K \
  --out-dir ./api_test_outputs

# 图像编辑（需输入图）
python examples/serving/client.py \
  --mode it2i \
  --url http://127.0.0.1:8000/v1 \
  --image_path /path/to/input.png \
  --prompt "Change the main title to SenseNova-U1 while preserving layout." \
  --out-dir ./api_test_outputs
```

client 会读取返回的图片 URL（或旧版 data URL），并下载到 `--out-dir`。从另一台机器调用时，把 `--url` 改成服务器地址，例如 `--url http://8.152.159.194:8003/v1`。`--mode interleave` 与 `--mode vqa` 在本服务上会返回 501，请改用 `examples/interleave/inference.py` / `examples/vqa/inference.py`，或官方 LightLLM 栈。

在 client 的请求体里，可通过 `image_config` 传 `num_steps`、`cfg_scale` 等字段（官方 client 默认不传步数，此时使用服务端默认值）。

## 8 卡 A100、不做张量并行

本服务一个进程占用一张 GPU。8 张卡上请开 8 个副本，用不同的 `CUDA_VISIBLE_DEVICES` 和端口，不要自行实现 TP：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/serving/server.py --port 8000
CUDA_VISIBLE_DEVICES=1 python examples/serving/server.py --port 8001
# ... 直到 GPU 7 / 端口 8007
```

客户端把请求打到对应端口，或在前面自行加负载均衡。

## 命令行脚本的路径默认值

同一套默认路径也写进了官方示例 CLI（`examples/t2i/inference.py`、`examples/editing/inference.py`、`examples/interleave/inference.py`、`examples/vqa/inference.py`）。在该服务器上可以直接：

```bash
python examples/t2i/inference.py \
  --prompt "A cinematic mountain lake at sunrise, realistic photography." \
  --bucket 4m --aspect_ratio 1:1 --num_steps 50 \
  --vram_mode fast --attn_backend sdpa \
  --output output.png
```

不必再手打 `--model_path`。`--lora_path` 的默认值是 LoRA **目录**，CLI **不会自动合并**；要用 Turbo 时请指向具体文件，并配上对应步数：

```bash
python examples/t2i/inference.py \
  --lora_path /data/models/SenseNova-U1.6-8B-MoT-LoRAs/SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors \
  --num_steps 8 \
  --prompt "A two-tone jazz concert poster with the title MIDNIGHT JAZZ." \
  --output output_turbo.png
```

## 说明与限制

- 在服务器上 `git pull` 更新本改动后，需要重启 `examples/serving/server.py`，新的 URL 返回才会生效。
- `sensenova_u1_5` 不在官方 wheel 的打包列表里；编辑脚本会 import 它。本服务启动时会把仓库的 `src/` 加入 `sys.path`，从源码树运行时一般可导入。若仍失败，请在仓库根目录运行，不要只依赖已安装的 wheel。
- 本文件与 `server.py` 只是本地部署辅助，没有改官方推理内核。
