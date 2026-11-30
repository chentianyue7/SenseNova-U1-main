"""Local FastAPI helper that wraps official Python inference for U1.6.

This is not LightLLM + LightX2V (see docs/deployment_CN.md). It loads the
already-downloaded weights with the same engines as examples/t2i/inference.py
and examples/editing/inference.py, and exposes:

* POST /v1/chat/completions  — compatible with examples/serving/client.py for
  t2i and it2i (image editing). interleave streaming and VQA are not implemented.
* POST /v1/images/generations and POST /v1/images/edits — simpler JSON/form APIs.

Run this on a Linux CUDA server, not on macOS. One process uses one GPU; start
additional replicas with CUDA_VISIBLE_DEVICES and different --port values.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import importlib.util
import io
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from local_defaults import (
    DEFAULT_LORA_PATH,
    DEFAULT_MODEL_PATH,
    inferred_turbo_steps,
    list_python_lora_files,
    resolve_lora_weight_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for _path in (SRC_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DEFAULT_HOST = os.environ.get("SENSENOVA_U1_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("SENSENOVA_U1_PORT", "8000"))
DEFAULT_SERVER_VRAM_MODE = os.environ.get("SENSENOVA_U1_VRAM_MODE", "fast")
DEFAULT_ATTN_BACKEND = os.environ.get("SENSENOVA_U1_ATTN_BACKEND", "auto")
DEFAULT_DEVICE = os.environ.get("SENSENOVA_U1_DEVICE", "")
DEFAULT_MODEL_NAME = os.environ.get("SENSENOVA_U1_MODEL_NAME", "sensenova-u1")

SIZE_PRESET_TO_BUCKET = {
    "1k": "1m",
    "1.5k": "2.25m",
    "2k": "4m",
    "4k": "16m",
}


def _load_example_module(module_name: str, relative_path: str):
    path = REPO_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Expected official example script at {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _require_local_model_dir(model_path: str) -> str:
    """Fail clearly if the local checkpoint is missing; never fall back to the Hub."""
    path = Path(model_path).expanduser()
    if not path.is_dir():
        raise SystemExit(
            f"Local model directory not found: {path}\n"
            "This server loads already-downloaded weights only and will not contact Hugging Face.\n"
            "Override with --model_path or SENSENOVA_U1_MODEL_PATH."
        )
    from sensenova_u1.utils.checkpoint_loading import _has_complete_model_weights

    if not _has_complete_model_weights(path):
        raise SystemExit(
            f"Model directory exists but weight shards look incomplete: {path}\n"
            "Check that model.safetensors or the sharded index files are present in this folder, "
            "not a nested snapshot subdirectory."
        )
    return str(path.resolve())


def _parse_args() -> argparse.Namespace:
    import sensenova_u1
    from sensenova_u1.utils import add_offload_args, best_available_device

    parser = argparse.ArgumentParser(
        description=(
            "Local HTTP server wrapping official SenseNova-U1 Python inference. "
            "This is not the official LightLLM + LightX2V Docker stack."
        )
    )
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH, help="Local directory of U1.6 weights.")
    parser.add_argument(
        "--lora_path",
        default=DEFAULT_LORA_PATH,
        help="LoRA .safetensors file, or the official LoRA directory (not auto-merged).",
    )
    parser.add_argument(
        "--lora_name",
        default=os.environ.get("SENSENOVA_U1_LORA_NAME") or None,
        help="Optional adapter in --lora_path when that path is a directory, e.g. 8step or 4step.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind address. Default: 0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port. Default: 8000 (not 8100).")
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE or str(best_available_device()),
        help="Compute device, e.g. cuda or cuda:0. Prefer CUDA_VISIBLE_DEVICES to pick a GPU.",
    )
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument(
        "--attn_backend",
        default=DEFAULT_ATTN_BACKEND,
        choices=["auto", "flash", "sdpa"],
        help="Attention kernel. 'auto' uses flash-attn when importable, otherwise SDPA.",
    )
    parser.add_argument(
        "--model_format",
        default="auto",
        choices=["auto", "bf16", "fp8", "int8-convrot", "gguf"],
    )
    parser.add_argument("--gguf_checkpoint", default=None)
    parser.add_argument(
        "--model-name",
        dest="model_name",
        default=DEFAULT_MODEL_NAME,
        help="Model id returned by the API and accepted by examples/serving/client.py.",
    )
    add_offload_args(parser)

    parser.set_defaults(vram_mode=DEFAULT_SERVER_VRAM_MODE)
    for action in parser._actions:
        if action.dest == "vram_mode":
            action.help = (
                (action.help or "")
                + " This local server defaults to 'fast' (safer on A100-40GB). "
                "Official CLI scripts still default to 'full'."
            )
    return parser.parse_args()


def _image_to_data_url(image, image_type: str = "png") -> str:
    fmt = "JPEG" if image_type.lower() in {"jpg", "jpeg"} else image_type.upper()
    mime = "image/jpeg" if fmt == "JPEG" else f"image/{image_type.lower()}"
    if fmt == "JPEG" and image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if fmt == "JPEG":
        save_kwargs["quality"] = 95
    image.save(buf, format=fmt, **save_kwargs)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _decode_image(value: str):
    from PIL import Image

    if value.startswith("data:"):
        _, _, payload = value.partition(",")
        raw = base64.b64decode(payload)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    path = Path(value)
    if path.is_file():
        img = Image.open(path)
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            return bg
        return img.convert("RGB")
    raise ValueError("Image must be a data URL or an existing file path on this server.")


def _extract_user_turn(messages: list[Any]) -> tuple[str, list[str]]:
    prompt_parts: list[str] = []
    images: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            if content:
                prompt_parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and part.get("text"):
                prompt_parts.append(str(part["text"]))
            elif ptype in {"image_url", "image"}:
                url = part.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                if not url:
                    url = part.get("image") or part.get("url")
                if url:
                    images.append(str(url))
    return "\n".join(prompt_parts).strip(), images


def _bucket_to_pixels(bucket: str) -> int:
    from sensenova_u1.utils.resolutions import _parse_pixel_budget

    return _parse_pixel_budget(bucket.lower())


def _resolve_t2i_size(params: dict[str, Any]) -> tuple[int, int]:
    from sensenova_u1.utils.resolutions import DEFAULT_ASPECT_RATIO, calculate_image_size

    width = params.get("width")
    height = params.get("height")
    if width not in (None, "", -1) and height not in (None, "", -1):
        return int(width), int(height)

    aspect = params.get("aspect_ratio") or params.get("aspect-ratio") or "1:1"
    image_size = params.get("image_size") or params.get("image-size") or params.get("bucket") or "2K"
    token = str(image_size).strip().lower()
    bucket = SIZE_PRESET_TO_BUCKET.get(token, token if token.endswith("m") else None)
    if bucket is None:
        raise ValueError(f"Unsupported image_size {image_size!r}; use 1K/1.5K/2K or a bucket like 4m.")
    # Fall back to official 9:16 only when the caller omitted aspect_ratio entirely
    # and also omitted image_config; the simple API default is 1:1.
    if not params.get("aspect_ratio") and not params.get("aspect-ratio") and params.get("_use_official_aspect"):
        aspect = DEFAULT_ASPECT_RATIO
    return calculate_image_size(_bucket_to_pixels(bucket), aspect)


class SenseNovaServer:
    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        import sensenova_u1
        from sensenova_u1.utils import load_and_merge_lora_weight_from_safetensors

        self.args = args
        self.model_name = args.model_name
        self.model_path = _require_local_model_dir(args.model_path)
        self.lora_file = resolve_lora_weight_path(args.lora_path, args.lora_name, missing_default_ok=not args.lora_name)
        self.default_num_steps = inferred_turbo_steps(self.lora_file) or 50
        self.lock = asyncio.Lock()

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
        sensenova_u1.set_attn_backend(args.attn_backend)
        print(
            f"[serving] local helper (not LightLLM). model={self.model_path} "
            f"vram_mode={args.vram_mode!r} attn={args.attn_backend!r} "
            f"(effective={sensenova_u1.effective_attn_backend()!r}) device={args.device}"
        )

        t2i_mod = _load_example_module("sensenova_u1_examples_t2i", "examples/t2i/inference.py")
        self.t2i = t2i_mod.SenseNovaU1T2I(
            self.model_path,
            device=args.device,
            dtype=dtype,
            model_format=args.model_format,
            gguf_checkpoint=args.gguf_checkpoint,
            device_map=getattr(args, "device_map", None),
            max_memory=getattr(args, "max_memory", None),
            vram_mode=args.vram_mode,
            fast_vram_fraction=args.fast_vram_fraction,
            fast_vram_headroom_gib=args.fast_vram_headroom_gib,
            fast_activation_reserve_gib=args.fast_activation_reserve_gib,
            fast_vram_budget_gib=args.fast_vram_budget_gib,
        )
        if self.lora_file:
            print(f"[serving] merge LoRA {self.lora_file}")
            self.t2i.model = load_and_merge_lora_weight_from_safetensors(self.t2i.model, self.lora_file)

        # Editing reuses the same loaded weights; do not construct a second model.
        editing_mod = _load_example_module("sensenova_u1_examples_editing", "examples/editing/inference.py")
        self._editing_mod = editing_mod
        self.editor = editing_mod.SenseNovaU1Editing.__new__(editing_mod.SenseNovaU1Editing)
        self.editor.device = self.t2i.device
        self.editor.vram_mode = self.t2i.vram_mode
        self.editor.prefetch_count = self.t2i.prefetch_count
        self.editor.fast_vram_fraction = self.t2i.fast_vram_fraction
        self.editor.fast_vram_headroom_gib = self.t2i.fast_vram_headroom_gib
        self.editor.fast_activation_reserve_gib = self.t2i.fast_activation_reserve_gib
        self.editor.fast_vram_budget_gib = self.t2i.fast_vram_budget_gib
        self.editor.model = self.t2i.model
        self.editor.tokenizer = self.t2i.tokenizer

        print(
            f"[serving] ready. default num_steps={self.default_num_steps} "
            f"lora={'on' if self.lora_file else 'base model only'}"
        )

    def _num_steps(self, params: dict[str, Any]) -> int:
        value = params.get("num_steps", params.get("num-steps", params.get("steps")))
        if value is None:
            return self.default_num_steps
        return int(value)

    def generate_t2i(self, prompt: str, params: dict[str, Any]) -> dict[str, Any]:
        from sensenova_u1.utils.resolutions import print_output_size

        if not prompt:
            raise ValueError("prompt is required")
        width, height = _resolve_t2i_size(params)
        print_output_size(width, height)
        seed = int(params.get("seed", 42))
        images = self.t2i.generate(
            prompt,
            image_size=(width, height),
            cfg_scale=float(params.get("cfg_scale", 4.0)),
            cfg_norm=str(params.get("cfg_norm", "none")),
            timestep_shift=float(params.get("timestep_shift", 3.0)),
            cfg_interval=tuple(params.get("cfg_interval", (0.0, 1.0))),
            num_steps=self._num_steps(params),
            batch_size=int(params.get("batch_size", 1)),
            seed=seed,
            think_mode=_as_bool(params.get("think", params.get("enable_thinking")), False),
            cfg_batching=not _as_bool(params.get("no_cfg_batching"), False),
        )
        image_type = str(params.get("image_type", "png"))
        return {
            "images": images,
            "data_urls": [_image_to_data_url(img, image_type) for img in images],
            "width": width,
            "height": height,
            "seed": seed,
            "think": self.t2i.last_think_text,
        }

    def generate_edit(self, prompt: str, image_values: list[str], params: dict[str, Any]) -> dict[str, Any]:
        if not prompt:
            raise ValueError("prompt is required")
        if not image_values:
            raise ValueError("at least one input image is required for editing")

        pil_images = [_decode_image(value) for value in image_values]
        input_max_pixels = self._editing_mod._resolve_input_max_pixels(
            str(params.get("input_max_pixels", "auto")),
            len(pil_images),
        )
        do_resize = _as_bool(params.get("do_resize"), True)
        if do_resize and input_max_pixels is not None:
            pil_images = [self._editing_mod._resize_to_max_budget(img, input_max_pixels) for img in pil_images]

        explicit = None
        width, height = params.get("width"), params.get("height")
        dynamic = _as_bool(params.get("dynamic_resolution"), True)
        if width not in (None, "", -1) and height not in (None, "", -1) and not dynamic:
            explicit = (int(width), int(height))
        elif params.get("aspect_ratio") or params.get("image_size") or params.get("bucket"):
            # Caller asked for an explicit canvas rather than "same as input".
            if not dynamic:
                explicit = _resolve_t2i_size(params)
        target_pixels = int(params.get("target_pixels", self._editing_mod.DEFAULT_TARGET_PIXELS))
        out_w, out_h = self._editing_mod._resolve_output_size(
            pil_images,
            explicit=explicit,
            target_pixels=target_pixels,
        )
        seed = int(params.get("seed", 42))
        think_mode = _as_bool(params.get("think", params.get("enable_thinking")), False)
        images, think_text = self.editor.edit(
            prompt,
            pil_images,
            image_size=(out_w, out_h),
            cfg_scale=float(params.get("cfg_scale", 4.0)),
            img_cfg_scale=float(params.get("img_cfg_scale", 1.0)),
            cfg_norm=str(params.get("cfg_norm", "none")),
            timestep_shift=float(params.get("timestep_shift", 3.0)),
            cfg_interval=tuple(params.get("cfg_interval", (0.0, 1.0))),
            num_steps=self._num_steps(params),
            batch_size=int(params.get("batch_size", 1)),
            think_mode=think_mode,
            seed=seed,
        )
        image_type = str(params.get("image_type", "png"))
        return {
            "images": images,
            "data_urls": [_image_to_data_url(img, image_type) for img in images],
            "width": out_w,
            "height": out_h,
            "seed": seed,
            "think": think_text,
        }



def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _merge_params(*sources: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for source in sources:
        if source:
            merged.update(source)
    return merged


def _chat_response(model_name: str, result: dict[str, Any]) -> dict[str, Any]:
    content = result.get("think") or ""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "images": [{"type": "image_url", "image_url": {"url": url}} for url in result["data_urls"]],
                },
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "width": result["width"],
        "height": result["height"],
        "seed": result["seed"],
    }


def _sse_response(model_name: str, result: dict[str, Any]):
    from fastapi.responses import StreamingResponse

    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "delta": {
                    "role": "assistant",
                    "content": result.get("think") or "",
                    "images": [{"type": "image_url", "image_url": {"url": url}} for url in result["data_urls"]],
                },
            }
        ],
    }

    async def events():
        import json

        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def _simple_response(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "images": result["data_urls"],
        "b64_json": [url.split(",", 1)[1] for url in result["data_urls"]],
        "width": result["width"],
        "height": result["height"],
        "seed": result["seed"],
        "think": result.get("think") or "",
    }


def build_app(engine: SenseNovaServer):
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI(
        title="SenseNova-U1 local Python inference server",
        description=(
            "Local deploy helper wrapping official examples/t2i and examples/editing. "
            "Not the official LightLLM + LightX2V service."
        ),
        version="0.1.0-local",
    )

    def _http_error(exc: Exception, status: int = 400) -> HTTPException:
        return HTTPException(status_code=status, detail=str(exc))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_path": engine.model_path,
            "lora_file": engine.lora_file,
            "vram_mode": engine.args.vram_mode,
            "attn_backend": engine.args.attn_backend,
            "device": engine.args.device,
            "default_num_steps": engine.default_num_steps,
            "backend": "official-python-inference",
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": engine.model_name, "object": "model", "owned_by": "local"}],
        }

    @app.get("/v1/loras")
    async def list_loras() -> dict[str, Any]:
        directory = engine.args.lora_path
        files = []
        try:
            files = [p.name for p in list_python_lora_files(directory)]
        except Exception:
            files = []
        return {"lora_path": directory, "loaded": engine.lora_file, "available": files}

    @app.post("/v1/images/generations")
    async def images_generations(body: dict[str, Any]) -> dict[str, Any]:
        prompt = body.get("prompt") or ""
        async with engine.lock:
            try:
                result = await asyncio.to_thread(engine.generate_t2i, prompt, body)
            except Exception as exc:
                raise _http_error(exc, 400 if isinstance(exc, ValueError) else 500) from exc
        return _simple_response(result)

    @app.post("/v1/images/edits")
    async def images_edits(request: Request):
        content_type = request.headers.get("content-type", "")
        image_values: list[str] = []
        params: dict[str, Any] = {}
        if "multipart/form-data" in content_type:
            form = await request.form()
            params = {key: form[key] for key in form if key not in {"image", "images"}}
            prompt_value = params.pop("prompt", "")
            if params.get("image_path"):
                image_values.append(str(params.pop("image_path")))
            uploads = form.getlist("image") + form.getlist("images")
            for item in uploads:
                if isinstance(item, str):
                    if item:
                        image_values.append(item)
                    continue
                data = await item.read() if hasattr(item, "read") else None
                if not data:
                    continue
                b64 = base64.b64encode(data).decode("ascii")
                filename = getattr(item, "filename", "") or "image.png"
                mime = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"
                image_values.append(f"data:{mime};base64,{b64}")
        else:
            body = await request.json()
            prompt_value = body.get("prompt") or ""
            params = dict(body)
            for key in ("image", "image_path", "images", "image_paths"):
                value = body.get(key)
                if value is None:
                    continue
                if isinstance(value, list):
                    image_values.extend(str(v) for v in value)
                else:
                    image_values.append(str(value))

        if not image_values:
            raise HTTPException(status_code=400, detail="Provide image, images, or image_path.")
        async with engine.lock:
            try:
                result = await asyncio.to_thread(engine.generate_edit, str(prompt_value), image_values, params)
            except Exception as exc:
                raise HTTPException(status_code=400 if isinstance(exc, ValueError) else 500, detail=str(exc)) from exc
        return _simple_response(result)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict[str, Any]):
        messages = body.get("messages") or []
        prompt, image_values = _extract_user_turn(messages)
        params = _merge_params(body.get("image_config"), body)
        thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
        if thinking is not None:
            params["enable_thinking"] = bool(thinking)
        modalities = body.get("modalities") or []
        stream = bool(body.get("stream", False))

        if "text" in modalities and "image" in modalities:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Interleaved generation is not implemented in this local Python server. "
                    "Use examples/interleave/inference.py, or the official LightLLM + LightX2V stack."
                ),
            )
        if "image" not in modalities and image_values and not body.get("image_config"):
            raise HTTPException(
                status_code=501,
                detail="VQA is not implemented in this local Python server. Use examples/vqa/inference.py.",
            )

        async with engine.lock:
            try:
                if image_values:
                    result = await asyncio.to_thread(engine.generate_edit, prompt, image_values, params)
                else:
                    result = await asyncio.to_thread(engine.generate_t2i, prompt, params)
            except Exception as exc:
                raise HTTPException(status_code=400 if isinstance(exc, ValueError) else 500, detail=str(exc)) from exc

        if stream:
            return _sse_response(engine.model_name, result)
        return _chat_response(engine.model_name, result)

    return app


def main() -> None:
    args = _parse_args()
    # Import FastAPI only after CLI parsing so `--help` works without the extra.
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            "Missing HTTP dependencies. On the Linux CUDA server, after "
            "`uv sync --locked --python 3.11` and `source .venv/bin/activate`, run:\n"
            "  uv pip install -r examples/serving/requirements.txt"
        ) from exc

    engine = SenseNovaServer(args)
    app = build_app(engine)
    print(f"[serving] listening on http://{args.host}:{args.port}/v1")
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
