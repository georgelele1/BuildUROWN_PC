"""
agent/agents/visual.py
视觉智能体：整合提示词生成和图像生成，对外提供统一入口。
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from .image_generator import OpenAIImageAgent
from .image_prompt import ImagePromptAgent
from ..models import BuildResult


class VisualResult(BaseModel):
    """视觉生成结果：提示词文本 + 可选的图像文件路径。"""
    prompt: str
    image_path: str = ""   # 未生成图像时为空字符串


class VisualAgent:
    """先生成英文图像提示词，再可选地调用 AI 图像模型渲染。"""

    def __init__(
        self,
        prompt_agent: ImagePromptAgent | None = None,
        image_agent: OpenAIImageAgent | None = None,
    ) -> None:
        self.prompt_agent = prompt_agent or ImagePromptAgent()
        self.image_agent  = image_agent  or OpenAIImageAgent()

    def run(
        self,
        build: BuildResult,
        style: str,
        color_theme: str,
        extra_features: str,
        generate_image: bool,
        output_path: str,
        model: str = "gpt-image-2",
        size: str = "1024x1024",
        quality: str = "medium",
    ) -> VisualResult:
        # 第一步：生成提示词
        prompt = self.prompt_agent.run(build, style, color_theme, extra_features)

        # 若不需要生成图像，直接返回提示词
        if not generate_image:
            return VisualResult(prompt=prompt)

        # 第二步：调用图像 API 生成并保存 PNG
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        image_path = self.image_agent.run(
            prompt=prompt,
            output_path=output_path,
            model=model,
            size=size,
            quality=quality,
        )
        return VisualResult(prompt=prompt, image_path=image_path)
