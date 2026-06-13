"""
agent/agents/image_generator.py
图像生成智能体：调用 OpenAI Images API，将提示词渲染为 PNG 文件并保存到磁盘。
"""

from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from time import perf_counter

from openai import OpenAI

from ..usage import record_external_usage

logger = logging.getLogger(__name__)


class OpenAIImageAgent:
    """调用 OpenAI 图像生成 API，将结果保存为 PNG 文件，返回文件绝对路径。"""

    def run(
        self,
        prompt: str,
        output_path: str = "generated_pc.png",
        model: str | None = None,
        size: str = "1024x1024",
        quality: str = "medium",
    ) -> str:
        """
        参数：
          prompt      — 英文图像生成提示词
          output_path — 目标文件路径（PNG）
          model       — 模型名称；默认读取 OPENAI_IMAGE_MODEL 环境变量，或 gpt-image-2
          size        — 图像尺寸：1024x1024 / 1024x1536 / 1536x1024
          quality     — 图像质量：low / medium / high

        返回生成图像的绝对路径。
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 未设置，请在 .env 文件中添加。")

        client = OpenAI(api_key=api_key)
        image_model = model or os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")

        logger.info("生成图像：model=%s  size=%s  quality=%s", image_model, size, quality)

        started = perf_counter()
        result = client.images.generate(
            model=image_model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=1,
        )
        record_external_usage(
            "image_generation",
            getattr(result, "usage", None),
            perf_counter() - started,
            image_model,
        )

        # API 返回 base64 编码的 PNG，解码后写入磁盘
        image_bytes = base64.b64decode(result.data[0].b64_json)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(image_bytes)

        logger.info("图像已保存 → %s（%.1f KB）", out, out.stat().st_size / 1024)
        return str(out)
