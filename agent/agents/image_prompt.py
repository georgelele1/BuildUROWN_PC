"""
agent/agents/image_prompt.py
图像提示词智能体：将配置方案和视觉偏好转换为英文图像生成提示词。

用户界面为中文，但提示词本身必须是英文，因为图像生成模型对英文效果更好。
"""

from __future__ import annotations

from ..chains import ChatPromptTemplate, StrOutputParser, make_llm, run_with_fallback
from ..models import BuildResult
from ..usage import invoke_chain


class ImagePromptAgent:
    """根据配置方案和视觉偏好生成英文图像提示词。"""

    def run(
        self,
        build: BuildResult,
        style: str,
        color_theme: str,
        extra_features: str,
    ) -> str:

        def 调用LLM生成提示词() -> str:
            llm = make_llm(temperature=0.4)
            prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You write high-quality prompts for image generation models. "
                    "The user communicates in Chinese but the image prompt itself "
                    "must be written in English for the image model.",
                ),
                (
                    "human",
                    """
Create an image generation prompt for this PC build.

Build:
{build_json}

Visual style: {style}
Color theme:  {color_theme}
Extra:        {extra_features}

Return a single polished English prompt (no JSON, no markdown) covering:
PC case style and layout, visible GPU / cooler / RGB / airflow details,
camera angle, lighting, background, and quality terms.
Do NOT include brand logos or model text unless essential.
""",
                ),
            ])
            chain = prompt | llm | StrOutputParser()
            return invoke_chain(chain, {
                "build_json":     build.model_dump_json(indent=2),
                "style":          style,
                "color_theme":    color_theme,
                "extra_features": extra_features,
            }, "image_prompt").strip()

        def 使用备用提示词(_: Exception) -> str:
            关键配件 = ", ".join(f"{c.brand} {c.name}" for c in build.components[:4])
            return (
                f"A high-quality {style} PC build render with a {color_theme} color theme, "
                f"featuring {关键配件}. Modern airflow case, visible GPU, clean cable management, "
                f"premium lighting, three-quarter front angle, cinematic studio lighting, "
                f"ultra-detailed, realistic product visualization. {extra_features}"
            )

        return run_with_fallback(调用LLM生成提示词, 使用备用提示词, "ImagePromptAgent")
