"""
agent/workflow.py
基于 LangGraph 的完整 PC 配置流水线。

执行顺序：
记忆检索 → 需求规划 → 产品查询 → 配置生成 → 评估审核
→ 验证校验 → 视觉生成 → 图像检查 → Token统计 → 结果持久化
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from typing_extensions import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import EvaluatorAgent, PCBuildAgent, PlannerAgent
from .agents.visual import VisualAgent
from .budget_policy import BuildPolicy, apply_budget_policy, format_policy_context
from .harness import ImageChecker, run_harness
from .memory import (
    export_record_json,
    make_record,
    save_record,
)
from .models import (
    BuildRecord,
    BuildResult,
    EvalResult,
    HarnessResult,
    ImageCheckResult,
    PlanResult,
)
from .product_catalog import ProductCandidate
from .tools import search_build_history, search_products, validate_build_candidate
from .usage import current_usage_summary, usage_session


class WorkflowState(TypedDict):
    """流水线全局状态，每个节点读取所需字段并写入输出字段。"""
    # ── 输入参数 ──
    user_input: str
    currency_code: str
    currency_symbol: str
    exchange_rate: float
    image_style: str
    image_color_theme: str
    image_extra_features: str
    generate_image: bool
    image_model: str
    image_size: str
    image_quality: str
    output_dir: str
    db_path: str
    persist_results: bool
    product_db_path: NotRequired[str]
    product_csv_dir: NotRequired[str]

    # ── 各节点输出 ──
    memory_context: NotRequired[str]
    similar_builds: NotRequired[list[BuildRecord]]
    plan: NotRequired[PlanResult]
    build: NotRequired[BuildResult]
    evaluation: NotRequired[EvalResult]
    harness: NotRequired[HarnessResult]
    image_prompt: NotRequired[str]
    image_path: NotRequired[str]
    record: NotRequired[BuildRecord]
    json_path: NotRequired[str]
    product_candidates: NotRequired[dict[str, list[ProductCandidate]]]
    product_context: NotRequired[str]
    catalog_stats: NotRequired[dict[str, Any]]
    usage_metrics: NotRequired[dict[str, Any]]
    build_policy: NotRequired[BuildPolicy]
    pre_validation: NotRequired[dict[str, Any]]
    repair_attempts: NotRequired[int]
    degraded_result: NotRequired[bool]


# 节点名称到中文步骤标签的映射，用于 UI 进度显示
STEP_LABELS = {
    "memory":      "🧠 检索历史配置",
    "planner":     "🧭 分析需求",
    "products":    "🗄️ 检索本地产品数据库",
    "builder":     "🧩 生成硬件配置",
    "repair":      "🛠️ 验证并修复配置",
    "evaluator":   "✅ 评估配置",
    "harness":     "🔍 校验价格与兼容性",
    "visual":      "🎨 生成视觉提示与图像",
    "image_check": "🖼️ 校验生成图像",
    "usage":       "📊 汇总 Token 消耗",
    "persist":     "💾 保存完整结果",
}


class PCBuilderWorkflow:
    """完整 PC 配置流水线，使用 LangGraph 管理节点执行顺序和状态传递。"""

    def __init__(
        self,
        planner: PlannerAgent | None = None,
        builder: PCBuildAgent | None = None,
        evaluator: EvaluatorAgent | None = None,
        visual: VisualAgent | None = None,
        external_product_verifier: Callable[[Any], dict[str, Any] | None] | None = None,
    ) -> None:
        self.planner   = planner   or PlannerAgent()
        self.builder   = builder   or PCBuildAgent()
        self.evaluator = evaluator or EvaluatorAgent()
        self.visual    = visual    or VisualAgent()
        self.external_product_verifier = external_product_verifier
        self.graph     = self._构建图()

    def _构建图(self):
        """定义节点和有向边，编译成可执行的 LangGraph。"""
        graph = StateGraph(WorkflowState)

        # 注册节点
        for name, fn in [
            ("memory",      self._记忆检索),
            ("planner",     self._需求规划),
            ("products",    self._产品查询),
            ("builder",     self._配置生成),
            ("repair",      self._验证与修复),
            ("evaluator",   self._评估审核),
            ("harness",     self._验证校验),
            ("visual",      self._视觉生成),
            ("image_check", self._图像检查),
            ("usage",       self._Token统计),
            ("persist",     self._结果持久化),
        ]:
            graph.add_node(name, fn)

        # 定义线性执行顺序
        顺序 = ["planner", "memory", "products", "builder", "repair", "evaluator",
               "harness", "visual", "image_check", "usage", "persist"]
        graph.add_edge(START, 顺序[0])
        for i in range(len(顺序) - 1):
            graph.add_edge(顺序[i], 顺序[i + 1])
        graph.add_edge(顺序[-1], END)

        return graph.compile()

    # ──────────────────────────────────────────────
    # 各节点实现
    # ──────────────────────────────────────────────

    @staticmethod
    def _记忆检索(state: WorkflowState) -> dict[str, Any]:
        """查询少量高相关历史配置，并生成紧凑上下文。"""
        result = search_build_history(
            state["user_input"],
            state["plan"],
            state["currency_code"],
            Path(state["db_path"]),
            top_n=2,
        )
        return {
            "similar_builds": result.records,
            "memory_context": result.context,
        }

    def _需求规划(self, state: WorkflowState) -> dict[str, Any]:
        """调用 PlannerAgent 解析需求，并应用预算策略。"""
        plan = self.planner.run(
            state["user_input"],
            state["currency_code"],
            state["currency_symbol"],
        )
        plan, policy = apply_budget_policy(plan, state["user_input"], state["exchange_rate"])
        return {"plan": plan, "build_policy": policy}

    @staticmethod
    def _产品查询(state: WorkflowState) -> dict[str, Any]:
        """从本地产品数据库中查询各类别的候选产品。"""
        project_root = Path(__file__).resolve().parent.parent
        csv_dir  = Path(state.get("product_csv_dir", project_root / "data"))
        db_path  = Path(state.get("product_db_path", project_root / "data" / "products.db"))

        result = search_products(
            state["plan"],
            state["currency_code"],
            state["exchange_rate"],
            db_path,
            csv_dir,
            state.get("build_policy"),
            per_category=4,
        )
        return {
            "product_candidates": result.candidates,
            "product_context": result.context,
            "catalog_stats": result.stats,
        }

    def _配置生成(self, state: WorkflowState) -> dict[str, Any]:
        """调用 PCBuildAgent 生成完整配置方案。"""
        return {
            "build": self.builder.run(
                state["user_input"],
                state["plan"],
                state["currency_code"],
                state["currency_symbol"],
                state.get("memory_context", ""),
                state.get("product_context", ""),
                format_policy_context(state["build_policy"]),
            )
        }

    def _验证与修复(self, state: WorkflowState) -> dict[str, Any]:
        """执行确定性验证，并最多进行两次受约束修复。"""
        current = state["build"]
        candidates = state.get("product_candidates", {})
        validation = validate_build_candidate(
            state["plan"],
            current,
            candidates,
            state["user_input"],
            self.external_product_verifier,
        )
        best_build = current
        best_validation = validation
        attempts = 0

        repair = getattr(self.builder, "repair", None)
        while not best_validation["passed"] and attempts < 2 and callable(repair):
            attempts += 1
            repaired = repair(
                state["user_input"],
                state["plan"],
                best_build,
                best_validation,
                state["currency_code"],
                state["currency_symbol"],
                state.get("product_context", ""),
                format_policy_context(state["build_policy"]),
            )
            repaired_validation = validate_build_candidate(
                state["plan"],
                repaired,
                candidates,
                state["user_input"],
                self.external_product_verifier,
            )
            if _validation_score(repaired_validation) >= _validation_score(best_validation):
                break
            best_build = repaired
            best_validation = repaired_validation

        return {
            "build": best_build,
            "pre_validation": best_validation,
            "repair_attempts": attempts,
            "degraded_result": (
                not best_validation["passed"]
                or not best_validation.get("complete", False)
            ),
        }

    def _评估审核(self, state: WorkflowState) -> dict[str, Any]:
        """调用 EvaluatorAgent 对配置方案进行评分和审核。"""
        return {
            "evaluation": self.evaluator.run(
                state["plan"],
                state["build"],
                state["currency_code"],
                state["currency_symbol"],
                state.get("memory_context", ""),
                state.get("product_candidates", {}),
                state.get("build_policy"),
                state["exchange_rate"],
            )
        }

    @staticmethod
    def _验证校验(state: WorkflowState) -> dict[str, Any]:
        """运行价格验证和零件完整性检查。"""
        return {
            "harness": run_harness(
                plan=state["plan"],
                build=state["build"],
                user_input=state["user_input"],
                currency_code=state["currency_code"],
                currency_symbol=state["currency_symbol"],
                exchange_rate=state["exchange_rate"],
                reference_candidates=state.get("product_candidates", {}),
                evaluation=state["evaluation"],
            )
        }

    def _视觉生成(self, state: WorkflowState) -> dict[str, Any]:
        """生成图像提示词，并可选地调用 AI 生图。"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result = self.visual.run(
            build=state["build"],
            style=state["image_style"],
            color_theme=state["image_color_theme"],
            extra_features=state["image_extra_features"],
            generate_image=state["generate_image"],
            output_path=str(Path(state["output_dir"]) / f"generated_pc_{timestamp}.png"),
            model=state["image_model"],
            size=state["image_size"],
            quality=state["image_quality"],
        )
        return {"image_prompt": result.prompt, "image_path": result.image_path}

    @staticmethod
    def _图像检查(state: WorkflowState) -> dict[str, Any]:
        """若生成了图像，对其进行质量和内容匹配检查，并更新 harness 结果。"""
        image_path = state.get("image_path", "")
        if not image_path:
            return {}

        image_result = ImageChecker().run(
            image_path,
            state["build"],
            state["image_style"],
            state["image_color_theme"],
        )
        return {"harness": _合并图像结果到Harness(state["harness"], image_result)}

    @staticmethod
    def _Token统计(state: WorkflowState) -> dict[str, Any]:
        """汇总当前会话的 Token 消耗统计。"""
        return {"usage_metrics": current_usage_summary()}

    @staticmethod
    def _结果持久化(state: WorkflowState) -> dict[str, Any]:
        """将完整结果保存到 SQLite，并导出 JSON 文件。"""
        if not state["persist_results"]:
            return {}

        record = make_record(
            user_input=state["user_input"],
            plan=state["plan"],
            build=state["build"],
            evaluation=state["evaluation"],
            harness=state["harness"],
            currency_code=state["currency_code"],
            currency_symbol=state["currency_symbol"],
            exchange_rate=state["exchange_rate"],
            image_path=state.get("image_path") or None,
            image_prompt=state.get("image_prompt", ""),
            image_style=state["image_style"],
            image_color_theme=state["image_color_theme"],
            usage_metrics=state.get("usage_metrics", {}),
        )
        save_record(record, Path(state["db_path"]))

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = export_record_json(
            record,
            str(Path(state["output_dir"]) / f"build_{timestamp}.json"),
        )
        return {"record": record, "json_path": json_path}

    def run(
        self,
        inputs: WorkflowState,
        on_step: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """
        执行完整流水线。
        on_step 回调会在每个节点完成时被调用，参数为该步骤的中文标签，用于 UI 进度展示。
        """
        state: dict[str, Any] = dict(inputs)
        with usage_session() as tracker:
            for update in self.graph.stream(inputs, stream_mode="updates"):
                for node_name, values in update.items():
                    if values:
                        state.update(values)
                    if on_step:
                        on_step(STEP_LABELS[node_name])
            state["usage_metrics"] = tracker.summary()
        return state  # type: ignore[return-value]


def _合并图像结果到Harness(
    harness: HarnessResult,
    image: ImageCheckResult,
) -> HarnessResult:
    """将图像检查结果合并进 HarnessResult，重新计算总体通过状态和摘要。"""
    currency_passed = bool(harness.currency and harness.currency.passed)
    parts_passed    = bool(harness.parts    and harness.parts.passed)
    overall_passed  = currency_passed and parts_passed and image.passed
    passed_count    = sum((currency_passed, parts_passed, image.passed))

    summary = (
        f"验证完成：{passed_count}/3 项通过。"
        f" | 💰 货币：{'✅' if currency_passed else '⚠️'}"
        f" | 🔧 零件：{'✅' if parts_passed else '⚠️'}"
        f" | 🖼️ 图片：{'✅' if image.passed else '⚠️'}"
    )

    return harness.model_copy(update={
        "image":          image,
        "overall_passed": overall_passed,
        "summary":        summary,
    })


def _validation_score(validation: dict[str, Any]) -> tuple[int, int]:
    """Lower is better; incomplete evidence breaks ties after hard failures."""
    return (
        len(validation.get("issues", [])),
        0 if validation.get("complete", False) else 1,
    )
