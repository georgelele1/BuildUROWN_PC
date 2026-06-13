"""
PC Builder Agent — Streamlit UI (中文界面)
流水线：规划 → 配置 → 评估 → 图像提示 → AI 生图
验证：货币检查 · 零件检查 · 图像检查
记忆：SQLite 持久化 · 相似配置检索 · JSON/CSV 导出
"""

from __future__ import annotations

import sys
import time
import sqlite3
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import (
    _LANGCHAIN_AVAILABLE,
    RefineAgent,
    PCBuilderWorkflow,
    load_all_records,
    export_record_json,
    export_all_csv,
    get_stats,
)
from agent.harness import SUPPORTED_CURRENCIES
from agent.chains import RECOVERABLE_AGENT_ERRORS

UI_OPERATION_ERRORS = RECOVERABLE_AGENT_ERRORS + (sqlite3.Error,)

DB_PATH  = PROJECT_ROOT / "data" / "builds.db"
PRODUCT_DB_PATH = PROJECT_ROOT / "data" / "products.db"
OUT_DIR  = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Page config & CSS
# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="电脑配置助手", page_icon="🖥️", layout="wide")
st.markdown("""
<style>
.stApp{background:#09090f;color:#e8e6f5}
.block-container{max-width:1280px;padding-top:2rem;padding-bottom:4rem}
.card{background:#111120;border:1px solid #252543;border-radius:14px;padding:18px;margin-bottom:12px}
.small-muted{color:#8d89aa;font-size:.9rem}
.title-gradient{font-size:2.4rem;font-weight:800;background:linear-gradient(135deg,#8b5cf6,#60a5fa);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.eval-pass{background:#102417;border:1px solid #1f7a38;border-radius:12px;padding:12px 16px}
.eval-warn{background:#2a1d0b;border:1px solid #b7791f;border-radius:12px;padding:12px 16px}
.warn-banner{background:#2a1d0b;border:1px solid #b7791f;border-radius:10px;padding:10px 14px;margin-bottom:12px;font-size:.9rem}
.harness-pass{background:#0d1f17;border:1px solid #22c55e;border-radius:12px;padding:14px 18px;margin-bottom:10px}
.harness-fail{background:#1f0d0d;border:1px solid #ef4444;border-radius:12px;padding:14px 18px;margin-bottom:10px}
.harness-header{font-size:1.05rem;font-weight:700;margin-bottom:6px}
.mem-card{background:#0e0e1f;border:1px solid #312f5a;border-radius:10px;padding:10px 14px;margin-bottom:8px;font-size:.85rem}
.refine-box{background:#0f101e;border:1px solid #3730a3;border-radius:14px;padding:18px;margin:16px 0}
.refine-header{font-size:1.1rem;font-weight:700;color:#a78bfa;margin-bottom:12px}
.change-item{background:#111120;border-left:3px solid #8b5cf6;padding:8px 12px;margin-bottom:6px;border-radius:0 8px 8px 0;font-size:.88rem}
</style>
""", unsafe_allow_html=True)

if not _LANGCHAIN_AVAILABLE:
    st.markdown("<div class='warn-banner'>⚠️ <b>LangChain 不可用。</b>请运行 <code>pip install -r requirements.txt</code></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────
defaults = {
    "plan": None, "build": None, "evaluation": None, "harness": None,
    "current_record": None, "current_record_json_path": None,
    "image_prompt": "", "generated_image_path": "",
    "image_style": "", "image_color_theme": "",
    "image_extra_features": "",
    "generate_image": True,
    "image_model": "gpt-image-2",
    "image_size": "1024x1024",
    "image_quality": "medium",
    "last_user_input": "", "pipeline_timings": {},
    "usage_metrics": {},
    "product_candidates": {},
    "catalog_stats": {},
    "pre_validation": {},
    "repair_attempts": 0,
    "degraded_result": False,
    "currency_code": "CNY",
    "similar_builds": [],
    "memory_context": "",
    "refine_history": [],        # list of RefineResult dicts (for undo)
    "refine_input": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown('<div class="title-gradient">🖥️ 电脑配置助手</div>', unsafe_allow_html=True)
st.markdown("<div class='small-muted'>流水线：规划 → 配置 → 评估 → 图像 ｜ 验证：货币 · 零件 · 图像 ｜ 记忆：SQLite 持久化</div>", unsafe_allow_html=True)
st.divider()

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("流水线步骤")
    for step in ["1. 🧭 规划智能体","2. 🧩 配置智能体","3. ✅ 评估智能体","4. 🎨 图像提示智能体","5. 🖼️ AI 生图智能体"]:
        st.write(step)
    st.divider()
    st.subheader("验证检查")
    for check in ["💰 货币检查","🔧 零件检查","🖼️ 图像检查"]:
        st.write(check)
    st.divider()

    # Memory stats
    stats = get_stats(DB_PATH)
    st.subheader("🧠 记忆库")
    st.metric("已保存配置", stats["total_builds"])
    st.metric("平均评分", f"{stats['avg_score']}/10")
    if stats["by_use_case"]:
        st.caption("用途分布：")
        for uc, n in stats["by_use_case"].items():
            st.write(f"  {uc}: {n} 条")
    st.divider()

    # Export all CSV
    if stats["total_builds"] > 0:
        if st.button("📥 导出全部配置 CSV", use_container_width=True):
            csv_path = export_all_csv(str(OUT_DIR / "all_builds.csv"), DB_PATH)
            with open(csv_path, "rb") as f:
                st.download_button("⬇️ 下载 CSV", data=f.read(),
                                   file_name="all_builds.csv", mime="text/csv",
                                   use_container_width=True)
        st.divider()

    st.caption("所需环境变量：")
    st.code("OPENAI_API_KEY=sk-…\nPC_BUILDER_MODEL=gpt-4o-mini\nOPENAI_IMAGE_MODEL=gpt-image-2", language="env")
    st.divider()
    if st.session_state.pipeline_timings:
        st.caption("上次耗时：")
        for step, secs in st.session_state.pipeline_timings.items():
            st.write(f"- {step}：`{secs:.1f}s`")
        st.divider()
    if st.session_state.usage_metrics:
        usage = st.session_state.usage_metrics
        st.caption("上次 Token 消耗：")
        st.metric("总 Token", f"{usage.get('total_tokens', 0):,}")
        token_col_1, token_col_2 = st.columns(2)
        token_col_1.metric("输入", f"{usage.get('input_tokens', 0):,}")
        token_col_2.metric("输出", f"{usage.get('output_tokens', 0):,}")
        st.caption(f"LLM 调用：{usage.get('llm_calls', 0)} 次")
        with st.expander("各 Agent Token"):
            for agent_name, agent_usage in usage.get("by_agent", {}).items():
                st.write(
                    f"{agent_name}: {agent_usage.get('total_tokens', 0):,} tokens "
                    f"({agent_usage.get('calls', 0)} calls)"
                )
        st.divider()
    if st.button("🔄 重置配置", use_container_width=True):
        for k, v in defaults.items():
            st.session_state[k] = v
        st.rerun()

# ─────────────────────────────────────────────────────────────
# Input row: text area + currency selector
# ─────────────────────────────────────────────────────────────
input_col, currency_col = st.columns([4, 1])

with input_col:
    user_input = st.text_area(
        "📝 请描述您的电脑需求",
        value=st.session_state.last_user_input,
        placeholder="示例：游戏电脑预算 20000 元，主要用于 1440p 高帧率，黑色机箱，RGB 灯效，静音散热",
        height=110, max_chars=2000,
    )

with currency_col:
    currency_options = list(SUPPORTED_CURRENCIES.keys())
    currency_labels  = {
        "CNY":"🇨🇳 CNY (¥) 人民币","USD":"🇺🇸 USD ($) 美元",
        "EUR":"🇪🇺 EUR (€) 欧元","GBP":"🇬🇧 GBP (£) 英镑",
        "JPY":"🇯🇵 JPY (¥) 日元","KRW":"🇰🇷 KRW (₩) 韩元",
        "TWD":"🇹🇼 TWD (NT$) 新台币","AUD":"🇦🇺 AUD (A$) 澳元",
    }
    selected_label = st.selectbox(
        "💱 报价货币",
        options=currency_options,
        format_func=lambda c: currency_labels.get(c, c),
        index=currency_options.index(st.session_state.currency_code),
        help="选择零件价格的显示货币",
    )
    st.session_state.currency_code = selected_label
    cur_symbol, cur_rate, _ = SUPPORTED_CURRENCIES[selected_label]

st.markdown("#### 🎨 一次性视觉设置")
visual_1, visual_2, visual_3 = st.columns(3)
with visual_1:
    image_style = st.selectbox(
        "视觉风格",
        [
            "realistic product render",
            "cinematic gaming setup",
            "futuristic concept art",
            "minimal studio render",
            "RGB showcase",
            "premium workstation render",
            "cyberpunk gaming PC",
        ],
        format_func=lambda x: {
            "realistic product render": "真实产品渲染",
            "cinematic gaming setup": "电影感游戏桌面",
            "futuristic concept art": "未来主义概念艺术",
            "minimal studio render": "极简工作室渲染",
            "RGB showcase": "RGB 灯效展示",
            "premium workstation render": "高端工作站渲染",
            "cyberpunk gaming PC": "赛博朋克游戏主机",
        }.get(x, x),
    )
with visual_2:
    image_color_theme = st.selectbox(
        "配色方案",
        [
            "black and purple",
            "white and blue",
            "black stealth",
            "white RGB",
            "red and black",
            "silver minimal",
            "all black with subtle RGB",
        ],
        format_func=lambda x: {
            "black and purple": "黑紫配色",
            "white and blue": "白蓝配色",
            "black stealth": "全黑低调",
            "white RGB": "白色 RGB",
            "red and black": "红黑配色",
            "silver minimal": "银色极简",
            "all black with subtle RGB": "全黑+柔和 RGB",
        }.get(x, x),
    )
with visual_3:
    image_extra_features = st.text_input(
        "额外视觉特征",
        value=st.session_state.image_extra_features,
        placeholder="玻璃侧透、水冷、桌面全景…",
    )

image_1, image_2, image_3, image_4 = st.columns(4)
with image_1:
    generate_image = st.checkbox(
        "本次生成 AI 图像",
        value=st.session_state.generate_image,
        help="关闭时仍会生成图像提示词，但不会调用付费生图 API。",
    )
with image_2:
    image_model = st.selectbox("图像模型", ["gpt-image-2"])
with image_3:
    image_size = st.selectbox("图像尺寸", ["1024x1024", "1024x1536", "1536x1024"])
with image_4:
    image_quality = st.selectbox(
        "图像质量",
        ["medium", "high", "low"],
        format_func=lambda x: {"medium": "中等", "high": "高", "low": "低"}.get(x, x),
    )

col_run, col_hint = st.columns([1, 3])
with col_run:
    run = st.button("🚀 运行完整工作流", type="primary", use_container_width=True)
with col_hint:
    st.caption("一次执行：记忆检索 → 规划 → 配置 → 评估 → Harness → 图像 → 保存。")

# ─────────────────────────────────────────────────────────────
# Run pipeline + harness
# ─────────────────────────────────────────────────────────────
if run:
    if not user_input.strip():
        st.warning("请先输入您的需求。")
    else:
        for k in ("image_prompt","generated_image_path","harness","pipeline_timings",
                  "image_style","image_color_theme","current_record","current_record_json_path",
                  "similar_builds","memory_context","usage_metrics",
                  "product_candidates","catalog_stats"):
            st.session_state[k] = defaults[k]
        st.session_state.last_user_input = user_input.strip()
        st.session_state.image_style = image_style
        st.session_state.image_color_theme = image_color_theme
        st.session_state.image_extra_features = image_extra_features
        st.session_state.generate_image = generate_image
        st.session_state.image_model = image_model
        st.session_state.image_size = image_size
        st.session_state.image_quality = image_quality

        with st.status("正在运行 Agent Workflow…", expanded=True) as status:
            try:
                t0 = time.perf_counter()
                step_times = {}
                last_step_time = [t0]

                def show_step(label: str) -> None:
                    now = time.perf_counter()
                    step_times[label] = round(now - last_step_time[0], 1)
                    last_step_time[0] = now
                    st.write(label)

                result = PCBuilderWorkflow().run(
                    {
                        "user_input": user_input.strip(),
                        "currency_code": selected_label,
                        "currency_symbol": cur_symbol,
                        "exchange_rate": cur_rate,
                        "image_style": image_style,
                        "image_color_theme": image_color_theme,
                        "image_extra_features": image_extra_features,
                        "generate_image": generate_image,
                        "image_model": image_model,
                        "image_size": image_size,
                        "image_quality": image_quality,
                        "output_dir": str(OUT_DIR),
                        "db_path": str(DB_PATH),
                        "product_db_path": str(PRODUCT_DB_PATH),
                        "product_csv_dir": str(PROJECT_ROOT / "data"),
                        "persist_results": True,
                    },
                    on_step=show_step,
                )
                elapsed = time.perf_counter() - t0

                st.session_state.plan = result["plan"]
                st.session_state.build = result["build"]
                st.session_state.evaluation = result["evaluation"]
                st.session_state.harness = result["harness"]
                st.session_state.similar_builds = result.get("similar_builds", [])
                st.session_state.memory_context = result.get("memory_context", "")
                st.session_state.image_prompt = result.get("image_prompt", "")
                st.session_state.generated_image_path = result.get("image_path", "")
                st.session_state.current_record = result.get("record")
                st.session_state.current_record_json_path = result.get("json_path")
                st.session_state.usage_metrics = result.get("usage_metrics", {})
                st.session_state.product_candidates = result.get("product_candidates", {})
                st.session_state.catalog_stats = result.get("catalog_stats", {})
                st.session_state.pre_validation = result.get("pre_validation", {})
                st.session_state.repair_attempts = result.get("repair_attempts", 0)
                st.session_state.degraded_result = result.get("degraded_result", False)
                st.session_state.pipeline_timings = {
                    **step_times,
                    "总计": round(elapsed, 1),
                }
                status.update(label=f"完整工作流完成，耗时 {elapsed:.1f}s", state="complete")

            except UI_OPERATION_ERRORS as e:
                status.update(label="Agent Workflow 失败", state="error")
                st.error(f"工作流出错：{e}")

plan       = st.session_state.plan
build      = st.session_state.build
evaluation = st.session_state.evaluation
harness    = st.session_state.harness

if st.session_state.catalog_stats:
    catalog = st.session_state.catalog_stats
    missing = catalog.get("missing_categories", [])
    st.info(
        f"本地产品库：{catalog.get('total_products', 0)} 条产品，"
        f"本次筛选 {catalog.get('candidate_count', 0)} 个候选，"
        f"覆盖 {catalog.get('covered_categories', 0)}/9 个类别。"
        + (f" 缺少：{', '.join(missing)}。" if missing else "")
    )

# ─────────────────────────────────────────────────────────────
# Memory context panel (shown when similar builds found)
# ─────────────────────────────────────────────────────────────
if st.session_state.similar_builds:
    with st.expander(f"🧠 已注入 {len(st.session_state.similar_builds)} 条历史配置作为智能体参考", expanded=False):
        for rec in st.session_state.similar_builds:
            st.markdown(
                f"<div class='mem-card'>"
                f"<b>{rec.build.build_name}</b> ｜ 评分 {rec.eval_score}/10 ｜ "
                f"{rec.use_case_key} ｜ {rec.resolution_key} ｜ "
                f"预算 ${rec.budget_usd:,.0f} ｜ {rec.created_at[:10]}<br>"
                + " &nbsp;·&nbsp; ".join(f"{c.brand} {c.name}" for c in rec.build.components)
                + "</div>",
                unsafe_allow_html=True,
            )

# ─────────────────────────────────────────────────────────────
# Build result display
# ─────────────────────────────────────────────────────────────
if build:
    st.divider()
    if st.session_state.degraded_result:
        validation = st.session_state.pre_validation
        issues = validation.get("issues", [])
        warnings = validation.get("warnings", [])
        st.warning(
            "当前返回的是最佳可用方案，但尚未完全验证。"
            f" 修复尝试：{st.session_state.repair_attempts} 次。"
            + (f" 阻塞问题：{'；'.join(issues)}" if issues else "")
            + (f" 待核验：{'；'.join(warnings)}" if warnings else "")
        )
    left, right = st.columns([2, 1])
    with left:
        st.markdown(f"### 🖥️ {build.build_name}")
        st.markdown(
            f"<div class='card'>"
            f"<b>用途：</b>{build.target_use_case}<br>"
            f"<b>预算：</b>{cur_symbol}{build.budget:,.0f}<br>"
            f"<b>总价：</b>{cur_symbol}{build.total_price:,.0f}<br>"
            f"<b>简介：</b>{build.performance_summary}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with right:
        if evaluation:
            verdict = "✅ 通过" if evaluation.passed else "⚠️ 需要检查"
            css = "eval-pass" if evaluation.passed else "eval-warn"
            st.markdown(f"### {verdict}")
            st.markdown(
                f"<div class='{css}'><b>评分：</b>{evaluation.score}/10<br>"
                f"<span class='small-muted'>{evaluation.final_notes}</span></div>",
                unsafe_allow_html=True,
            )

    st.markdown("### 🔧 零件清单")
    st.dataframe(
        [{"类别": c.category, "零件": f"{c.brand} {c.name}",
          "数量": c.quantity,
          f"单价（{cur_symbol}）": f"{cur_symbol}{c.price:,.0f}",
          f"小计（{cur_symbol}）": f"{cur_symbol}{c.line_total:,.0f}",
          "规格": c.specs,
          "来源状态": c.source_status,
          "选择原因": c.reason}
         for c in build.components],
        use_container_width=True, hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### ✅ 兼容性说明"); st.info(build.compatibility_summary)
    with c2:
        st.markdown("### ⬆️ 升级建议")
        for item in (build.upgrade_path or ["暂无升级建议。"]): st.write(f"- {item}")

    if evaluation and evaluation.issues:
        st.markdown("### ⚠️ 评估问题")
        for issue in evaluation.issues: st.warning(issue)
    if evaluation and evaluation.fixes:
        st.markdown("### 🛠️ 建议修复")
        for fix in evaluation.fixes: st.write(f"- {fix}")

    # ── Evaluator checklist ──────────────────────────────────
    if evaluation and evaluation.checklist:
        CHECKLIST_LABELS = {
            "cpu_socket":    "CPU 插槽兼容性",
            "ram_ddr":       "内存 DDR 兼容性",
            "psu_headroom":  "电源余量",
            "case_fit":      "机箱容纳性",
            "use_case_fit":  "用途匹配度",
            "price_realism": "价格合理性",
            "budget_fit":    "预算符合度",
        }
        with st.expander("📋 详细审核清单", expanded=False):
            for key, item in evaluation.checklist.items():
                passed = item.get("pass", True)
                icon   = "✅" if passed else "❌"
                label  = CHECKLIST_LABELS.get(key, key)
                note   = item.get("note", "")
                st.markdown(
                    f"<div style='display:flex;gap:10px;padding:6px 0;"
                    f"border-bottom:1px solid #252543'>"
                    f"<span style='min-width:18px'>{icon}</span>"
                    f"<span style='min-width:130px;color:#8d89aa;font-size:.88rem'>{label}</span>"
                    f"<span style='font-size:.88rem'>{note}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ─────────────────────────────────────────────────────────
    # ✏️ Refinement panel
    # ─────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### ✏️ 修改配置")

    with st.container():
        st.markdown("<div class='refine-box'><div class='refine-header'>告诉我您想修改什么</div></div>",
                    unsafe_allow_html=True)

        # Quick-action chips
        st.caption("常用快捷操作：")
        chip_cols = st.columns(5)
        quick_actions = [
            ("💰 增加预算 +20%", f"预算增加20%，升级最值得升级的配件"),
            ("📉 降低预算 -20%", f"预算降低20%，用性价比更高的配件替换最贵的非关键配件"),
            ("🎮 升级显卡",      "帮我换一块更好的显卡，其他配件不变"),
            ("🧠 升级处理器",    "帮我换一块更好的CPU，注意主板兼容性"),
            ("🤫 更静音方案",    "将所有散热和风扇换成更静音的型号"),
        ]
        for col, (label, action) in zip(chip_cols, quick_actions):
            with col:
                if st.button(label, use_container_width=True, key=f"chip_{label}"):
                    st.session_state.refine_input = action

        refine_col, btn_col = st.columns([4, 1])
        with refine_col:
            refine_text = st.text_area(
                "具体修改要求",
                value=st.session_state.refine_input,
                placeholder=(
                    "例如：预算改成10000元 / 把显卡换成RTX 4070 / "
                    "不要Intel处理器 / 加上视频剪辑需求 / 机箱换成白色 ITX"
                ),
                height=80,
                max_chars=500,
                label_visibility="collapsed",
            )
        with btn_col:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            do_refine = st.button("🔄 应用修改", type="primary", use_container_width=True)
            if st.session_state.refine_history:
                if st.button("↩️ 撤销上次", use_container_width=True):
                    prev = st.session_state.refine_history.pop()
                    st.session_state.plan       = prev["plan"]
                    st.session_state.build      = prev["build"]
                    st.session_state.evaluation = prev["evaluation"]
                    st.session_state.harness    = None
                    st.session_state.image_prompt = ""
                    st.session_state.generated_image_path = ""
                    st.session_state.refine_input = ""
                    st.rerun()

        if do_refine:
            if not refine_text.strip():
                st.warning("请输入修改要求。")
            else:
                st.session_state.refine_input = ""
                with st.spinner("正在应用修改…"):
                    try:
                        # Save current state for undo
                        st.session_state.refine_history.append({
                            "plan":       plan,
                            "build":      build,
                            "evaluation": evaluation,
                        })

                        refine_result = RefineAgent().run(
                            original_plan=plan,
                            original_build=build,
                            modification=refine_text.strip(),
                            currency_code=selected_label,
                            currency_symbol=cur_symbol,
                        )
                        st.session_state.plan       = refine_result.plan
                        st.session_state.build      = refine_result.build
                        st.session_state.evaluation = refine_result.evaluation
                        st.session_state.harness    = None
                        st.session_state.image_prompt = ""
                        st.session_state.generated_image_path = ""
                        st.session_state.image_style = ""
                        st.session_state.image_color_theme = ""
                        st.session_state.current_record = None
                        st.session_state.current_record_json_path = None

                        # Store change log for display
                        st.session_state.last_change_log     = refine_result.change_log
                        st.session_state.last_mod_summary    = refine_result.modification_summary
                        st.rerun()
                    except UI_OPERATION_ERRORS as e:
                        st.error(f"修改失败：{e}")

    # Show change log from last refinement
    if getattr(st.session_state, "last_change_log", None):
        with st.expander(f"📋 上次修改记录：{getattr(st.session_state,'last_mod_summary','')}",
                         expanded=True):
            for change in st.session_state.last_change_log:
                st.markdown(f"<div class='change-item'>• {change}</div>",
                            unsafe_allow_html=True)

    # ── Harness ─────────────────────────────────────────────
    if harness:
        st.divider()
        st.markdown("### 🔍 验证结果")
        badge = "✅ 所有检查通过" if harness.overall_passed else "⚠️ 发现问题"
        st.markdown(f"**{badge}** — {harness.summary}")

        h1, h2, h3 = st.columns(3)

        with h1:
            cur_r = harness.currency
            css = "harness-pass" if cur_r.passed else "harness-fail"
            icon = "✅" if cur_r.passed else "⚠️"
            st.markdown(
                f"<div class='{css}'><div class='harness-header'>{icon} 货币检查（{selected_label}）</div>"
                f"报价：<b>{cur_symbol}{cur_r.original_total:,.0f}</b><br>"
                f"估价：<b>{cur_symbol}{cur_r.verified_total:,.0f}</b><br>"
                f"偏差：<b>{cur_r.drift_pct:.1f}%</b><br>"
                f"<span class='small-muted'>{cur_r.notes}</span></div>",
                unsafe_allow_html=True,
            )
            if cur_r.warnings:
                with st.expander(f"💰 {len(cur_r.warnings)} 个价格警告"):
                    for w in cur_r.warnings: st.warning(w)
            with st.expander("零件价格明细"):
                st.dataframe(
                    [{"类别": chk.get("category",""), "零件": chk.get("name",""),
                      "数量": chk.get("quantity", 1),
                      f"报价（{cur_symbol}）": f"{cur_symbol}{chk.get('stated_price',0):,.0f}",
                      f"估价（{cur_symbol}）": f"{cur_symbol}{chk.get('estimated_price',0):,.0f}",
                      "偏差": f"{chk.get('drift_pct',0):+.1f}%",
                      "状态": "✅" if chk.get("plausible",True) else "⚠️"}
                     for chk in cur_r.component_checks],
                    use_container_width=True, hide_index=True,
                )

        with h2:
            prt  = harness.parts
            css  = "harness-pass" if prt.passed else "harness-fail"
            icon = "✅" if prt.passed else "⚠️"
            total_issues = len(prt.missing_categories)+len(prt.compatibility_issues)+len(prt.budget_issues)+len(prt.requirement_gaps)
            st.markdown(
                f"<div class='{css}'><div class='harness-header'>{icon} 零件检查</div>"
                f"评分：<b>{prt.score}/10</b><br>问题数：<b>{total_issues}</b><br>"
                f"<span class='small-muted'>{prt.notes}</span></div>",
                unsafe_allow_html=True,
            )
            if prt.missing_categories: st.error(f"缺少类别：{', '.join(prt.missing_categories)}")
            if prt.compatibility_issues:
                with st.expander(f"🔧 {len(prt.compatibility_issues)} 个兼容性问题"):
                    for i in prt.compatibility_issues: st.warning(i)
            if prt.budget_issues:
                with st.expander(f"💸 {len(prt.budget_issues)} 个预算问题"):
                    for i in prt.budget_issues: st.warning(i)
            if prt.requirement_gaps:
                with st.expander(f"📋 {len(prt.requirement_gaps)} 个需求缺口"):
                    for g in prt.requirement_gaps: st.info(g)

        with h3:
            img_result = harness.image
            if img_result:
                css = "harness-pass" if img_result.passed else "harness-fail"
                icon = "✅" if img_result.passed else "⚠️"
                st.markdown(
                    f"<div class='{css}'><div class='harness-header'>{icon} 图像检查</div>"
                    f"尺寸：<b>{img_result.width}×{img_result.height}</b><br>"
                    f"大小：<b>{img_result.file_size_kb:.0f} KB</b><br>"
                    f"匹配：<b>{img_result.content_match_score}/10</b><br>"
                    f"<span class='small-muted'>{img_result.notes}</span></div>",
                    unsafe_allow_html=True,
                )
                if img_result.issues:
                    with st.expander(f"🖼️ {len(img_result.issues)} 个图像问题"):
                        for i in img_result.issues: st.warning(i)
            else:
                st.markdown(
                    "<div class='card'><div class='harness-header'>🖼️ 图像检查</div>"
                    "<span class='small-muted'>本次未启用图像生成，因此跳过图像检查。</span></div>",
                    unsafe_allow_html=True,
                )

    # ─────────────────────────────────────────────────────────
    # Integrated visual workflow result
    # ─────────────────────────────────────────────────────────
    if st.session_state.image_prompt:
        st.divider()
        st.markdown("### 🎨 视觉智能体结果")
        with st.expander("查看生成图像提示词", expanded=False):
            st.text_area(
                "图像提示词",
                st.session_state.image_prompt,
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )
            st.download_button(
                "⬇️ 下载提示词",
                data=st.session_state.image_prompt,
                file_name="pc_image_prompt.txt",
                mime="text/plain",
            )

    if st.session_state.generated_image_path:
        img_path = Path(st.session_state.generated_image_path)
        if img_path.exists():
            st.markdown("### 🖼️ 生成的电脑图像")
            st.image(str(img_path), use_container_width=True)
            with open(img_path, "rb") as f:
                st.download_button(
                    "⬇️ 下载图像",
                    data=f.read(),
                    file_name=img_path.name,
                    mime="image/png",
                    use_container_width=True,
                )

    json_path = st.session_state.current_record_json_path
    if json_path and Path(json_path).exists():
        with open(json_path, "rb") as f:
            st.download_button(
                "⬇️ 下载完整配置 JSON",
                data=f.read(),
                file_name=Path(json_path).name,
                mime="application/json",
                use_container_width=True,
            )

    # ─────────────────────────────────────────────────────────
    # Past builds history panel
    # ─────────────────────────────────────────────────────────
    all_records = load_all_records(DB_PATH)
    if all_records:
        st.divider()
        st.markdown("### 📚 历史配置记录")
        st.caption(f"共 {len(all_records)} 条记录，按时间倒序显示")

        for rec in all_records[:10]:   # show latest 10
            with st.expander(
                f"🗓️ {rec.created_at[:16]}  ｜  {rec.build.build_name}  ｜  "
                f"评分 {rec.eval_score}/10  ｜  {rec.use_case_key}  ｜  "
                f"${rec.budget_usd:,.0f}  ｜  {rec.resolution_key}",
                expanded=False,
            ):
                col_a, col_b = st.columns([2, 1])
                with col_a:
                    st.write(f"**需求：** {rec.user_input}")
                    st.write(f"**简介：** {rec.build.performance_summary}")
                    st.dataframe(
                        [{"类别": c.category, "零件": f"{c.brand} {c.name}",
                          "数量": c.quantity,
                          f"单价 {rec.currency_code}": f"{rec.currency_symbol}{c.price:,.0f}",
                          f"小计 {rec.currency_code}": f"{rec.currency_symbol}{c.line_total:,.0f}",
                          "规格": c.specs}
                         for c in rec.build.components],
                        use_container_width=True, hide_index=True,
                    )
                with col_b:
                    if rec.image_filename:
                        saved_img = OUT_DIR / rec.image_filename
                        if saved_img.exists():
                            st.image(str(saved_img), use_container_width=True)
                        else:
                            st.caption("（图像文件已移动或删除）")
                    # Re-export this record as JSON on demand
                    if st.button(f"⬇️ 导出此配置 JSON", key=f"export_{rec.record_id}"):
                        j_path = export_record_json(rec, str(OUT_DIR / f"build_{rec.record_id[:8]}.json"))
                        with open(j_path, "rb") as f:
                            st.download_button("下载 JSON", data=f.read(),
                                               file_name=Path(j_path).name,
                                               mime="application/json",
                                               key=f"dl_{rec.record_id}")

    with st.expander("原始 JSON 数据", expanded=False):
        st.json({
            "plan":       plan.model_dump()       if plan       else None,
            "build":      build.model_dump()      if build      else None,
            "evaluation": evaluation.model_dump() if evaluation else None,
            "harness":    harness.model_dump()    if harness    else None,
            "image_prompt":         st.session_state.image_prompt,
            "generated_image_path": st.session_state.generated_image_path,
        })

else:
    st.info("请输入您的电脑需求，然后点击「🚀 生成配置方案」。")

    # Show history even before a build is run
    all_records = load_all_records(DB_PATH)
    if all_records:
        st.divider()
        st.markdown("### 📚 历史配置记录")
        for rec in all_records[:5]:
            st.markdown(
                f"<div class='mem-card'>"
                f"<b>{rec.build.build_name}</b> ｜ 评分 {rec.eval_score}/10 ｜ "
                f"{rec.use_case_key} ｜ ${rec.budget_usd:,.0f} ｜ {rec.created_at[:10]}"
                f"</div>",
                unsafe_allow_html=True,
            )
