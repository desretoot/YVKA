from __future__ import annotations

import gc
import io
import logging
import os
from pathlib import Path

import torch
from diffusers import (
    DPMSolverMultistepScheduler,
    StableDiffusionXLPipeline,
)
from PIL import Image

from app.config import Settings

logger = logging.getLogger(__name__)


class YukaGenerator:
    """SDXL + fused LoRA generator optimized for 8GB VRAM.

    Key optimizations:
      - fuse_lora() bakes LoRA into UNet weights (no per-image overhead)
      - torch.compile() works without recompiles since LoRA is fused
      - tomesd token merging gives ~30% speedup
      - DPM++ 2M Karras + 22 steps = good quality at lower step count
      - bf16 precision (better numerical stability than fp16 on modern GPUs)
    """

    def __init__(self, settings: Settings):
        self._settings = settings
        self.pipe: StableDiffusionXLPipeline | None = None

    def load(self) -> None:
        s = self._settings
        logger.info("Loading base model: %s", s.base_model)

        if Path(s.base_model).is_file():
            pipe = StableDiffusionXLPipeline.from_single_file(
                s.base_model,
                torch_dtype=torch.bfloat16,
                use_safetensors=True,
            )
        else:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                s.base_model,
                torch_dtype=torch.bfloat16,
                use_safetensors=True,
                variant="fp16",
            )

        # DPM++ 2M Karras — fewer steps for equivalent quality vs Euler A
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
        pipe.set_progress_bar_config(disable=True)

        logger.info("Fusing LoRA: %s (scale=%.2f)", s.lora_path, s.lora_scale)
        pipe.load_lora_weights(s.lora_path)
        pipe.fuse_lora(lora_scale=s.lora_scale)
        pipe.unload_lora_weights()

        pipe = pipe.to("cuda")

        # Free CPU-side buffers after moving to GPU
        gc.collect()
        torch.cuda.empty_cache()

        # Memory savers
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()

        # Blackwell-friendly SDPA
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_flash_sdp(True)

        # tomesd — token merging for ~30% speedup at minimal quality cost
        if s.use_tomesd:
            try:
                import tomesd
                tomesd.apply_patch(pipe, ratio=0.5)
                logger.info("tomesd enabled (ratio=0.5)")
            except ImportError:
                logger.info("tomesd not installed, skipping (pip install tomesd)")
            except Exception as exc:
                logger.warning("tomesd failed to apply: %s", exc)

        # torch.compile — works cleanly because LoRA is fused (no recompiles)
        if s.compile_unet:
            logger.info("Compiling UNet (first generation will be slow, ~2 min)")
            pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead")

        self.pipe = pipe
        logger.info("Generator ready (steps=%d, cfg=%.1f, %dx%d)", s.steps, s.cfg, s.width, s.height)

    def generate(self, positive: str, negative: str, seed: int | None = None) -> bytes:
        if self.pipe is None:
            raise RuntimeError("Generator not loaded — call load() first")

        s = self._settings
        generator = None
        if seed is not None:
            generator = torch.Generator("cuda").manual_seed(seed)

        try:
            with torch.inference_mode():
                result = self.pipe(
                    prompt=positive,
                    negative_prompt=negative,
                    num_inference_steps=s.steps,
                    guidance_scale=s.cfg,
                    width=s.width,
                    height=s.height,
                    generator=generator,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            raise

        image: Image.Image = result.images[0]
        buf = io.BytesIO()
        image.save(buf, format="PNG", optimize=False)
        buf.seek(0)
        return buf.getvalue()

    def cleanup(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        gc.collect()
        torch.cuda.empty_cache()
