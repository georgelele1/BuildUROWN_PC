"""
PC Builder Agent — Streamlit UI
3-agent pipeline: Budget & Products → Image Collector → Build Visualizer

Run with: streamlit run main.py
"""

import sys
import os

# Ensure the project root is always on sys.path regardless of where
# Streamlit is launched from. Fixes ModuleNotFoundError on Windows for
# database, agent, agents, tools, rag.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st
import queue
import json
import threading
from datetime import datetime

from tools.writer import list_reports, load_report
from agent.memory import clear_session
from agent.harness import get_stats, reset_stats
import database.products as product_db
import database.benchmarks as benchmark_db
from pathlib import Path
import shutil

st.set_page_config(
    page_title="PC Builder Agent",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styles ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp { background-color: #09090f !important; color: #e2e0f0 !important; font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem !important; max-width: 1400px !important; }

[data-testid="stSidebar"] { background: #0d0d1a !important; border-right: 1px solid #1a1a2e !important; }
[data-testid="stSidebar"] * { color: #b8b4d4 !important; }
[data-testid="stSidebar"] .stButton button {
    background: #141428 !important; border: 1px solid #242440 !important;
    color: #b8b4d4 !important; border-radius: 8px !important; font-size: 0.82rem !important; transition: all 0.2s !important;
}
[data-testid="stSidebar"] .stButton button:hover { background: #1c1c38 !important; border-color: #5b4fcf !important; color: #fff !important; }

.stTextInput input {
    background: #10101e !important; border: 1.5px solid #242440 !important;
    border-radius: 12px !important; color: #fff !important;
    font-size: 1rem !important; padding: 16px 20px !important; transition: border-color 0.2s !important;
}
.stTextInput input:focus { border-color: #5b4fcf !important; box-shadow: 0 0 0 3px rgba(91,79,207,0.12) !important; }
.stTextInput input::placeholder { color: #3a3a58 !important; }
.stTextInput label { color: #6a6888 !important; font-size: 0.83rem !important; }

.stButton [kind="primary"] {
    background: linear-gradient(135deg, #5b4fcf, #8b5cf6) !important;
    border: none !important; border-radius: 10px !important; color: #fff !important;
    font-family: 'Syne', sans-serif !important; font-weight: 600 !important; letter-spacing: 0.02em !important;
}
hr { border-color: #1a1a2e !important; margin: 1.5rem 0 !important; }
[data-testid="stMetric"] { background: #10101e !important; border: 1px solid #1a1a2e !important; border-radius: 10px !important; padding: 14px !important; }
[data-testid="stMetricLabel"] { color: #6a6888 !important; font-size: 0.78rem !important; }
[data-testid="stMetricValue"] { color: #e2e0f0 !important; }
[data-testid="stExpander"] { background: #10101e !important; border: 1px solid #1a1a2e !important; border-radius: 10px !important; }

.hero-title {
    font-family: 'Syne', sans-serif; font-size: 2.6rem; font-weight: 800;
    background: linear-gradient(135deg, #5b4fcf 0%, #8b5cf6 45%, #c084fc 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.hero-sub { color: #4a4868; font-size: 0.92rem; margin-bottom: 2rem; }

.pipeline-wrap {
    display: flex; align-items: center; gap: 0;
    background: #10101e; border: 1px solid #1a1a2e; border-radius: 12px;
    padding: 12px 16px; margin-bottom: 1.5rem;
}
.pipe-agent { display: flex; align-items: center; gap: 8px; flex: 1; }
.pipe-num {
    width: 28px; height: 28px; border-radius: 50%;
    border: 1.5px solid #2a2a44; display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 700; color: #4a4868; font-family: 'IBM Plex Mono', monospace;
    transition: all 0.3s; flex-shrink: 0;
}
.pipe-num.active { background: #5b4fcf; border-color: #5b4fcf; color: #fff; }
.pipe-num.done { background: #2d6a2d; border-color: #2d6a2d; color: #fff; }
.pipe-num.running { background: #7a5400; border-color: #a07000; color: #fff; animation: pulse 1s ease-in-out infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
.pipe-info { line-height: 1.25; }
.pipe-label { font-size: 12px; font-weight: 600; color: #c8c4e0; font-family: 'Syne', sans-serif; }
.pipe-sublabel { font-size: 10px; color: #4a4868; margin-top: 1px; }
.pipe-arrow { font-size: 12px; color: #2a2a44; padding: 0 6px; flex-shrink: 0; }

.section-label {
    font-family: 'Syne', sans-serif; font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase; color: #3a3a58; margin-bottom: 8px;
}
.step-item {
    display: flex; align-items: flex-start; gap: 10px;
    padding: 9px 13px; border-radius: 8px;
    background: #10101e; border: 1px solid #1a1a2e; margin-bottom: 5px; font-size: 0.84rem;
}
.step-name { color: #b8b4d4; font-weight: 500; }
.step-detail { color: #4a4868; font-size: 0.78rem; margin-top: 2px; }

.pcard {
    background: #10101e; border: 1px solid #1e1e34; border-radius: 12px;
    overflow: hidden; cursor: pointer; transition: border-color 0.2s, transform 0.15s; margin-bottom: 8px;
}
.pcard:hover { border-color: #5b4fcf; transform: translateY(-2px); }
.pcard.sel { border: 1.5px solid #5b4fcf; background: #13132a; }
.pcard-img { width: 100%; height: 110px; object-fit: contain; background: #141428; display: block; }
.pcard-img-ph { width: 100%; height: 110px; background: #141428; display: flex; align-items: center; justify-content: center; font-size: 2rem; color: #2a2a44; }
.pcard-body { padding: 10px 12px 12px; }
.pcard-brand { font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #4a4868; }
.pcard-name { font-size: 12px; font-weight: 600; color: #e2e0f0; margin: 3px 0; line-height: 1.3; font-family: 'Syne', sans-serif; }
.pcard-price { font-family: 'IBM Plex Mono', monospace; font-size: 13px; font-weight: 500; color: #8b5cf6; }
.pcard-specs { font-size: 10px; color: #4a4868; margin-top: 4px; line-height: 1.4; }
.pcard-rec { font-size: 9px; font-weight: 700; background: #1a3a1a; color: #6ab06a; border-radius: 10px; padding: 2px 8px; display: inline-block; margin-top: 5px; }

.report-wrap {
    background: #0d0d1a; border: 1px solid #1a1a2e; border-radius: 14px;
    padding: 24px 28px; color: #d0cee8; line-height: 1.8; overflow-x: auto;
}
.report-wrap h1, .report-wrap h2, .report-wrap h3 { font-family: 'Syne', sans-serif; color: #fff; }
.report-wrap table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
.report-wrap th { background: #141428; color: #8884a8; padding: 9px 12px; font-size: 0.8rem; text-transform: uppercase; }
.report-wrap td { padding: 9px 12px; border-bottom: 1px solid #141428; color: #b8b4d4; font-size: 0.88rem; }
.report-wrap tr:hover td { background: #10101e; }

.build-card {
    background: #10101e; border: 1px solid #1e1e34; border-radius: 14px;
    padding: 18px; margin-bottom: 10px;
}
.build-card-cat { font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #4a4868; }
.build-card-name { font-family: 'Syne', sans-serif; font-size: 13px; font-weight: 600; color: #e2e0f0; margin: 3px 0; }
.build-card-price { font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: #8b5cf6; }
.build-card-img { width: 100%; height: 90px; object-fit: contain; background: #141428; border-radius: 8px; margin-bottom: 10px; }
.build-card-img-ph { width: 100%; height: 90px; background: #141428; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 2rem; margin-bottom: 10px; }

.meta-wrap {
    background: #0d0d1a; border: 1px solid #1a1a2e; border-radius: 14px; padding: 20px 24px; margin-bottom: 1.5rem;
}
.meta-name { font-family: 'Syne', sans-serif; font-size: 1.6rem; font-weight: 800; color: #fff; }
.meta-sub { font-size: 0.85rem; color: #4a4868; margin-top: 4px; }
.badge {
    display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 10px; font-weight: 500;
    padding: 3px 10px; border-radius: 12px; margin: 2px;
}
.badge-b { background: #0f1e38; color: #6aabef; }
.badge-g { background: #0f280f; color: #6ab06a; }
.badge-a { background: #2a1a00; color: #c8960a; }

.perf-bar-bg { height: 5px; background: #1a1a2e; border-radius: 3px; overflow: hidden; margin-top: 6px; }
.perf-bar-fill { height: 100%; border-radius: 3px; background: #5b4fcf; }

.json-box {
    background: #08080f; border: 1px solid #1e1e34; border-radius: 10px;
    padding: 14px 18px; font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem;
    color: #8884a8; white-space: pre-wrap; overflow-x: auto;
}
.sidebar-brand { font-family: 'Syne', sans-serif; font-size: 1.1rem; font-weight: 800; color: #fff !important; }
.empty-state { text-align: center; padding: 60px 20px; color: #1e1e34; }
.empty-icon { font-size: 4rem; margin-bottom: 1rem; }
.empty-title { font-family: 'Syne', sans-serif; font-size: 1.2rem; color: #2a2a44; }
.stats-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 6px; }
.stat-pill { background: #10101e; border: 1px solid #1a1a2e; border-radius: 20px; padding: 4px 12px; font-size: 11px; font-family: 'IBM Plex Mono', monospace; color: #4a4868; }
</style>
""", unsafe_allow_html=True)

# ── Session state init ─────────────────────────────────────────────────
defaults = {
    "phase": "configure",
    "intent": None,
    "components": None,
    "image_map": None,
    "selections": {},
    "report_text": "",
    "build_meta": None,
    "pipeline_states": {"1": "active", "2": "", "3": ""},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

CATEGORIES = ["CPU", "GPU", "Motherboard", "RAM", "Storage", "PSU", "Case"]
CAT_ICONS = {"CPU": "🔲", "GPU": "🎮", "Motherboard": "🔌", "RAM": "⚡", "Storage": "💾", "PSU": "⚡", "Case": "📦"}

# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🖥️ PC Builder</div>', unsafe_allow_html=True)
    st.caption("3-agent AI pipeline")
    st.divider()

    st.markdown('<div class="section-label">Quick starts</div>', unsafe_allow_html=True)
    examples = [
        "Gaming PC $1500 budget, 1440p 144Hz",
        "Video editing workstation $3000",
        "Silent office PC under $800",
        "Budget gaming PC $600",
        "Machine learning rig $5000",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["prefill"] = ex

    st.divider()
    st.markdown('<div class="section-label">Saved builds</div>', unsafe_allow_html=True)
    reports = list_reports()
    if reports:
        for r in reports[:5]:
            with st.expander(f"📄 {r['created']}", expanded=False):
                st.caption(r["filename"])
                if st.button("View", key=f"view_{r['path']}"):
                    st.session_state["view_report"] = r["path"]
    else:
        st.caption("No saved builds yet")

    st.divider()
    stats = get_stats()
    st.markdown('<div class="section-label">Session stats</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="stats-row">
      <span class="stat-pill">Calls: {stats.total_calls}</span>
      <span class="stat-pill">Tokens: ~{stats.total_tokens}</span>
      <span class="stat-pill">Retries: {stats.retries}</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-label">Database</div>', unsafe_allow_html=True)
    _ps = product_db.get_db_stats()
    _bs = benchmark_db.get_db_stats()
    if _ps["total_products"] > 0:
        st.caption(f"Products: {_ps['total_products']} | CPU bench: {_bs['cpu_count']} | GPU bench: {_bs['gpu_count']}")
    else:
        st.caption("No database loaded")
    if st.button("Manage Database", use_container_width=True):
        st.session_state["page"] = "database_manager"
        st.rerun()
    st.divider()
    if st.button("New build", use_container_width=True):
        for k, v in defaults.items():
            st.session_state[k] = v if not isinstance(v, dict) else dict(v)
        clear_session()
        reset_stats()
        st.rerun()

# ── View saved report ──────────────────────────────────────────────────
if "view_report" in st.session_state and st.session_state["view_report"]:
    path = st.session_state.pop("view_report")
    try:
        content = load_report(path)
        if st.button("← Back"):
            st.rerun()
        st.markdown('<div class="report-wrap">', unsafe_allow_html=True)
        st.markdown(content)
        st.markdown('</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Could not load report: {e}")
    st.stop()

# ── Page routing ──────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state["page"] = "builder"


# ════════════════════════════════════════════════════════════════════
# DATABASE MANAGER PAGE
# ════════════════════════════════════════════════════════════════════
if st.session_state.get("page") == "database_manager":

    st.markdown('<div class="hero-title">Database Manager</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Upload your own CSV files to power product and benchmark databases</div>', unsafe_allow_html=True)

    _DATA_DIR = Path("database/data")
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    _TPL_DIR = Path("database/csv_templates")

    # ── Download templates ──────────────────────────────────────────
    st.markdown('<div class="section-label">Step 1 — Download CSV templates</div>', unsafe_allow_html=True)
    st.caption("Fill in with your own products/benchmarks, then upload below.")

    _tc1, _tc2, _tc3 = st.columns(3)
    for _fname, _label, _col in [
        ("products_template.csv", "Products", _tc1),
        ("benchmarks_cpu_template.csv", "CPU Benchmarks", _tc2),
        ("benchmarks_gpu_template.csv", "GPU Benchmarks", _tc3),
    ]:
        _tp = _TPL_DIR / _fname
        if _tp.exists():
            _col.download_button(
                f"Download {_label}",
                data=_tp.read_bytes(),
                file_name=_fname,
                mime="text/csv",
                use_container_width=True,
            )
        else:
            _col.warning(f"{_fname} missing")

    st.divider()

    # ── Upload products ─────────────────────────────────────────────
    st.markdown('<div class="section-label">Step 2 — Upload products.csv</div>', unsafe_allow_html=True)

    with st.expander("Products column reference", expanded=False):
        st.markdown("""
| Column | Required | Description |
|---|---|---|
| `id` | Yes | Unique ID, e.g. `cpu-r5-7600x` |
| `brand` | Yes | Brand name |
| `name` | Yes | Full product name |
| `price` | Yes | USD price (integer) |
| `category` | Yes | CPU / GPU / Motherboard / RAM / Storage / PSU / Case / Cooling / Fans |
| `specs` | Yes | Short spec string shown on cards |
| `socket` | No | e.g. `AM5`, `LGA1700` (CPU and Motherboard) |
| `ram_type` | No | `DDR4` or `DDR5` (Motherboard and RAM) |
| `wattage` | No | PSU rated watts |
| `tdp` | No | TDP in watts (CPU, GPU, Cooling) |
| `length_mm` | No | GPU physical length |
| `height_mm` | No | Cooler height |
| `max_gpu_length_mm` | No | Case GPU clearance |
| `max_cooler_height_mm` | No | Case cooler clearance |
| `form_factor` | No | Motherboard form factor |
| `form_factors_supported` | No | Pipe-separated: `ATX\|mATX\|ITX` |
| `use_cases` | No | Pipe-separated: `Gaming\|Streaming\|AI/ML` |
| `tier` | No | Entry / Mid-range / High-end / Enthusiast |
| `benchmark_id` | No | Must match `id` in benchmark CSV |
| `available` | No | `true` or `false` |
        """)

    _prod_upload = st.file_uploader("Upload products.csv", type=["csv"], key="up_products")
    if _prod_upload:
        _save = _DATA_DIR / "products.csv"
        _save.write_bytes(_prod_upload.getvalue())
        _cnt, _errs = product_db.load_from_file(_save)
        if _cnt > 0:
            st.success(f"Loaded {_cnt} products.")
            _pst = product_db.get_db_stats()
            _cc = st.columns(min(len(_pst["categories"]), 5))
            for _i, (_cat, _n) in enumerate(_pst["categories"].items()):
                _cc[_i % len(_cc)].metric(_cat, _n)
        if _errs:
            st.warning(f"{len(_errs)} row(s) had issues:")
            for _e in _errs[:8]:
                st.caption(f"- {_e}")

    _pst2 = product_db.get_db_stats()
    if _pst2["total_products"] > 0:
        st.info(f"Currently loaded: **{_pst2['total_products']} products** from `{_pst2['loaded_from']}`")

    st.divider()

    # ── Upload benchmarks ───────────────────────────────────────────
    st.markdown('<div class="section-label">Step 3 — Upload benchmark CSVs (optional)</div>', unsafe_allow_html=True)
    st.caption("Without benchmarks, performance scores use LLM estimates.")

    with st.expander("Benchmark column reference", expanded=False):
        _ba, _bb = st.columns(2)
        _ba.markdown("**benchmarks_cpu.csv**")
        _ba.markdown("""
| Column | Description |
|---|---|
| `id` | Matches `benchmark_id` in products.csv |
| `name` | Display name |
| `gaming_score` | 0-100 |
| `productivity_score` | 0-100 |
| `multithread_score` | Cinebench R23 nT |
| `singlethread_score` | Cinebench R23 1T |
        """)
        _bb.markdown("**benchmarks_gpu.csv**")
        _bb.markdown("""
| Column | Description |
|---|---|
| `id` | Matches `benchmark_id` in products.csv |
| `name` | Display name |
| `fps_1080p_high` | Avg FPS at 1080p high |
| `fps_1440p_high` | Avg FPS at 1440p high |
| `fps_4k_high` | Avg FPS at 4K high |
| `vram_gb` | VRAM in GB |
| `rasterization_score` | 0-100 |
| `ray_tracing_score` | 0-100 |
| `ai_ml_score` | 0-100 |
        """)

    _bc1, _bc2 = st.columns(2)
    with _bc1:
        _cpu_up = st.file_uploader("Upload benchmarks_cpu.csv", type=["csv"], key="up_cpu")
        if _cpu_up:
            _sp = _DATA_DIR / "benchmarks_cpu.csv"
            _sp.write_bytes(_cpu_up.getvalue())
            _cc, _, _be = benchmark_db.load_from_files(cpu_path=_sp, gpu_path=_DATA_DIR / "benchmarks_gpu.csv")
            if _cc > 0:
                st.success(f"Loaded {_cc} CPU benchmarks.")
            for _e in _be[:4]:
                st.caption(f"- {_e}")

    with _bc2:
        _gpu_up = st.file_uploader("Upload benchmarks_gpu.csv", type=["csv"], key="up_gpu")
        if _gpu_up:
            _sp = _DATA_DIR / "benchmarks_gpu.csv"
            _sp.write_bytes(_gpu_up.getvalue())
            _, _gc, _be = benchmark_db.load_from_files(cpu_path=_DATA_DIR / "benchmarks_cpu.csv", gpu_path=_sp)
            if _gc > 0:
                st.success(f"Loaded {_gc} GPU benchmarks.")
            for _e in _be[:4]:
                st.caption(f"- {_e}")

    _bst = benchmark_db.get_db_stats()
    if _bst["cpu_count"] or _bst["gpu_count"]:
        st.info(f"Benchmarks loaded: **{_bst['cpu_count']} CPU**, **{_bst['gpu_count']} GPU**")

    st.divider()

    # ── Live database table ─────────────────────────────────────────
    st.markdown('<div class="section-label">Current product database</div>', unsafe_allow_html=True)
    _pst3 = product_db.get_db_stats()

    if _pst3["total_products"] > 0:
        import pandas as _pd
        _rows = []
        for _cat, _prods in product_db.PRODUCT_DB.items():
            for _p in _prods:
                _rows.append({
                    "Category": _p.category, "Brand": _p.brand,
                    "Name": _p.name, "Price ($)": _p.price,
                    "Tier": _p.tier, "Benchmark ID": _p.benchmark_id or "-",
                })
        _df = _pd.DataFrame(_rows)
        _cf = st.selectbox("Filter by category", ["All"] + sorted(_pst3["categories"].keys()), key="db_cat_filter")
        if _cf != "All":
            _df = _df[_df["Category"] == _cf]
        st.dataframe(_df, use_container_width=True, hide_index=True)

        st.divider()
        if st.button("Clear all database files", type="secondary"):
            for _f in [_DATA_DIR/"products.csv", _DATA_DIR/"benchmarks_cpu.csv", _DATA_DIR/"benchmarks_gpu.csv"]:
                if _f.exists():
                    _f.unlink()
            product_db.PRODUCT_DB.clear()
            benchmark_db.CPU_BENCHMARKS.clear()
            benchmark_db.GPU_BENCHMARKS.clear()
            st.success("Database cleared.")
            st.rerun()
    else:
        st.info("No products loaded yet. Upload a products.csv above.")

    st.stop()


# ── Hero ───────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">PC Builder Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Three AI agents — products · images · build visualization</div>', unsafe_allow_html=True)

# ── Pipeline status bar ────────────────────────────────────────────────
ps = st.session_state.pipeline_states

def render_pipeline():
    agents = [
        ("1", "Agent 1", "Budget & products"),
        ("2", "Agent 2", "Product images"),
        ("3", "Agent 3", "Build visualizer"),
    ]
    html = '<div class="pipeline-wrap">'
    for i, (n, label, sub) in enumerate(agents):
        state = ps.get(n, "")
        cls = f"pipe-num {state}".strip()
        html += f'<div class="pipe-agent"><div class="{cls}">{n}</div><div class="pipe-info"><div class="pipe-label">{label}</div><div class="pipe-sublabel">{sub}</div></div></div>'
        if i < len(agents) - 1:
            html += '<div class="pipe-arrow">→</div>'
    html += '</div>'
    return html

pipeline_placeholder = st.empty()
pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# PHASE: CONFIGURE
# ════════════════════════════════════════════════════════════════════
if st.session_state.phase == "configure":
    col_input, col_info = st.columns([3, 1])

    with col_input:
        prefill = st.session_state.pop("prefill", "") if "prefill" in st.session_state else ""
        user_input = st.text_input(
            "Describe your build",
            value=prefill,
            placeholder="e.g. Gaming PC $1500 budget, need 1440p 144Hz gaming",
            key="user_input_field",
        )

        col_go, col_tips = st.columns([1, 3])
        with col_go:
            go = st.button("🚀 Start building", type="primary", use_container_width=True)

    with col_info:
        st.markdown("""
        <div style="background:#10101e;border:1px solid #1a1a2e;border-radius:10px;padding:14px 16px;font-size:0.82rem;color:#4a4868;margin-top:26px">
        <b style="color:#6a6888">What to include:</b><br><br>
        • Budget (e.g. $1500)<br>
        • Use case (gaming, editing…)<br>
        • Resolution / FPS goals<br>
        • Any brand preferences<br>
        • Form factor (ATX, ITX…)
        </div>
        """, unsafe_allow_html=True)

    if go and user_input.strip():
        st.session_state.phase = "running"
        st.session_state["_user_input"] = user_input.strip()
        st.rerun()

    elif go:
        st.warning("Please describe what you want to build.")


# ════════════════════════════════════════════════════════════════════
# PHASE: RUNNING — Agent 1 only (components, no images yet)
# ════════════════════════════════════════════════════════════════════
elif st.session_state.phase == "running":
    from agent.loop import run_agent1

    user_input = st.session_state.get("_user_input", "")
    step_container = st.container()
    steps = []

    def on_step(name, detail):
        steps.append((name, detail))
        html = ""
        for s_name, s_detail in steps[-8:]:
            html += f'<div class="step-item"><div><div class="step-name">{s_name}</div><div class="step-detail">{s_detail}</div></div></div>'
        step_container.markdown(html, unsafe_allow_html=True)

    ps["1"] = "running"
    pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)

    with st.spinner("Agent 1: analyzing your requirements and finding components..."):
        try:
            result1 = run_agent1(user_input, on_step=on_step)
            st.session_state.intent = result1["intent"]
            st.session_state.components = result1["components"]
            if result1.get("budget_warning"):
                st.session_state["budget_warning"] = result1["budget_warning"]
        except Exception as e:
            st.error(f"Agent 1 failed: {e}")
            if st.button("← Try again"):
                st.session_state.phase = "configure"
                st.rerun()
            st.stop()

    ps["1"] = "done"
    st.session_state.image_map = {}   # empty until user confirms selections

    # Pre-select recommended items as defaults
    for cat, prods in st.session_state.components.items():
        for p in prods:
            if p.get("recommended") and cat not in st.session_state.selections:
                st.session_state.selections[cat] = p

    pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)
    st.session_state.phase = "select"
    st.rerun()


# ════════════════════════════════════════════════════════════════════
# PHASE: SELECT
# ════════════════════════════════════════════════════════════════════
elif st.session_state.phase == "select":
    intent = st.session_state.intent or {}
    components = st.session_state.components or {}
    image_map = st.session_state.image_map or {}
    selections = st.session_state.selections

    budget = intent.get("budget", 0)
    use_cases = intent.get("use_cases", [])

    # Summary row
    total = sum(p.get("price", 0) for p in selections.values())
    count = len(selections)
    diff = budget - total

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Budget", f"${budget:,}")
    col_m2.metric("Selected total", f"${total:,}", delta=f"-${diff:,}" if diff >= 0 else f"+${abs(diff):,} over")
    col_m3.metric("Parts selected", f"{count} / {len(CATEGORIES)}")
    col_m4.metric("Use case", ", ".join(use_cases[:2]) if use_cases else "General")

    st.divider()

    for cat in CATEGORIES:
        options = components.get(cat, [])
        if not options:
            continue

        icon = CAT_ICONS.get(cat, "🔧")
        st.markdown(f'<div class="section-label">{icon} {cat}</div>', unsafe_allow_html=True)
        cols = st.columns(len(options))

        for i, prod in enumerate(options):
            with cols[i]:
                pid = prod["id"]
                img_url = image_map.get(pid)
                is_sel = selections.get(cat, {}).get("id") == pid

                img_html = (
                    f'<img class="pcard-img" src="{img_url}" alt="{prod["name"]}">'
                    if img_url else
                    f'<div class="pcard-img-ph">{icon}</div>'
                )
                rec_html = '<div class="pcard-rec">★ Best value</div>' if prod.get("recommended") else ""

                card_class = "pcard sel" if is_sel else "pcard"
                st.markdown(f"""
                <div class="{card_class}">
                  {img_html}
                  <div class="pcard-body">
                    <div class="pcard-brand">{prod.get("brand","")}</div>
                    <div class="pcard-name">{prod.get("name","")}</div>
                    <div class="pcard-price">${prod.get("price", 0):,}</div>
                    <div class="pcard-specs">{prod.get("specs","")}</div>
                    {rec_html}
                  </div>
                </div>
                """, unsafe_allow_html=True)

                btn_label = "✓ Selected" if is_sel else f"Select"
                if st.button(btn_label, key=f"sel_{cat}_{pid}", use_container_width=True):
                    st.session_state.selections[cat] = prod
                    st.rerun()

    st.divider()
    col_back, col_fwd = st.columns([1, 3])
    with col_back:
        if st.button("← New search"):
            st.session_state.phase = "configure"
            st.rerun()
    with col_fwd:
        all_selected = all(cat in selections for cat in CATEGORIES)
        btn_label = (
            f"Confirm selection ({count}/{len(CATEGORIES)} parts)" if not all_selected
            else "✅ Confirm build — fetch images →"
        )
        if st.button(btn_label, type="primary", use_container_width=True, disabled=not all_selected):
            ps["2"] = "active"
            st.session_state.phase = "fetch_images"
            st.rerun()

    if not all_selected:
        missing = [c for c in CATEGORIES if c not in selections]
        st.caption(f"Still need to select: {', '.join(missing)}")


# ════════════════════════════════════════════════════════════════════
# PHASE: FETCH_IMAGES — Agent 2 runs on confirmed selections only
# ════════════════════════════════════════════════════════════════════
elif st.session_state.phase == "fetch_images":
    from agent.loop import run_agent2

    selections = st.session_state.selections
    step_container2 = st.container()
    img_steps = []

    def on_img_step(name, detail):
        if name.startswith("__"):
            return
        img_steps.append((name, detail))
        html = "".join(
            f'<div class="step-item"><div class="step-name">{n}</div><div class="step-detail">{d}</div></div>'
            for n, d in img_steps[-4:]
        )
        step_container2.markdown(html, unsafe_allow_html=True)

    ps["2"] = "running"
    pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)

    with st.spinner(f"Agent 2: fetching images for your {len(selections)} selected components..."):
        try:
            image_map = run_agent2(selections, on_step=on_img_step)
            st.session_state.image_map = image_map
            loaded = sum(1 for v in image_map.values() if v)
            on_img_step("🖼️ Images ready", f"{loaded}/{len(selections)} loaded")
        except Exception as e:
            on_img_step("⚠️ Image fetch", f"Failed, using icons as fallback: {e}")
            st.session_state.image_map = {}

    ps["2"] = "done"
    pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)
    st.session_state.phase = "visualize"
    st.rerun()


# ════════════════════════════════════════════════════════════════════
# PHASE: VISUALIZE (Agent 3, streaming)
# ════════════════════════════════════════════════════════════════════
elif st.session_state.phase == "visualize":
    from agent.loop import run_agent3

    intent = st.session_state.intent or {}
    selections = st.session_state.selections
    user_input = st.session_state.get("_user_input", "")

    ps["3"] = "running"
    pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)

    steps_placeholder = st.empty()
    steps = []

    def on_step_viz(name, detail):
        steps.append((name, detail))
        html = "".join(
            f'<div class="step-item"><div class="step-name">{n}</div><div class="step-detail">{d}</div></div>'
            for n, d in steps[-6:]
        )
        steps_placeholder.markdown(html, unsafe_allow_html=True)

    report_placeholder = st.empty()
    report_text = ""
    build_meta = None

    _eval_box = {"scores": None}

    def on_step_viz_extended(name, detail):
        if name == "__EVAL__":
            try:
                _eval_box["scores"] = json.loads(detail)
            except Exception:
                pass
            return
        on_step_viz(name, detail)

    for chunk in run_agent3(user_input, intent, selections, on_step=on_step_viz_extended):
        if "__BUILD_META_JSON__" in chunk:
            parts = (report_text + chunk).split("__BUILD_META_JSON__")
            report_text = parts[0]
            try:
                meta_raw = parts[1].split("__END__")[0].strip().strip("```json").strip("```").strip()
                build_meta = json.loads(meta_raw)
            except Exception:
                build_meta = None
        else:
            report_text += chunk

        report_placeholder.markdown(
            f'<div class="report-wrap">{report_text}</div>',
            unsafe_allow_html=True,
        )

    if _eval_box["scores"]:
        st.session_state["eval_scores"] = _eval_box["scores"]

    ps["3"] = "done"
    pipeline_placeholder.markdown(render_pipeline(), unsafe_allow_html=True)

    st.session_state.report_text = report_text
    st.session_state.build_meta = build_meta
    st.session_state.phase = "result"
    st.rerun()


# ════════════════════════════════════════════════════════════════════
# PHASE: RESULT
# ════════════════════════════════════════════════════════════════════
elif st.session_state.phase == "result":
    intent = st.session_state.intent or {}
    selections = st.session_state.selections
    image_map = st.session_state.image_map or {}
    meta = st.session_state.build_meta or {}
    report_text = st.session_state.report_text or ""

    budget = intent.get("budget", 0)
    total = sum(p.get("price", 0) for p in selections.values())
    use_cases = intent.get("use_cases", [])

    # ── Build meta card ──
    build_name = meta.get("build_name", "Your Build")
    perf = meta.get("performance_score", 75)
    tier = meta.get("tier", "Mid-range")
    badges = meta.get("badges", [])
    badges_html = "".join(f'<span class="badge badge-{b.get("type","b")}">{b.get("label","")}</span>' for b in badges)
    tier_colors = {"Entry": "badge-a", "Mid-range": "badge-b", "High-end": "badge-g", "Enthusiast": "badge-g"}
    tier_cls = tier_colors.get(tier, "badge-b")

    st.markdown(f"""
    <div class="meta-wrap">
      <div style="display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:8px">
        <div>
          <div class="meta-name">{build_name}</div>
          <div class="meta-sub">${total:,} total · {', '.join(use_cases)} · Budget: ${budget:,}</div>
        </div>
        <span class="badge {tier_cls}" style="font-size:11px;padding:4px 12px">{tier}</span>
      </div>
      <div style="margin:12px 0 4px;display:flex;align-items:center;justify-content:space-between">
        <span style="font-size:11px;color:#4a4868">Performance score</span>
        <span style="font-family:'IBM Plex Mono',monospace;font-size:12px;font-weight:500;color:#8b5cf6">{perf}/100</span>
      </div>
      <div class="perf-bar-bg"><div class="perf-bar-fill" style="width:{perf}%"></div></div>
      <div style="margin-top:10px">{badges_html}</div>
      <div style="display:flex;gap:16px;margin-top:10px;flex-wrap:wrap">
        <span style="font-size:11px;color:#4a4868">CPU TDP: {meta.get('cpu_tdp','-')}W</span>
        <span style="font-size:11px;color:#4a4868">GPU TDP: {meta.get('gpu_tdp','-')}W</span>
        <span style="font-size:11px;color:#4a4868">Est. draw: {meta.get('estimated_watts','-')}W</span>
        <span style="font-size:11px;color:#{'2d6a2d' if meta.get('compatibility_ok') else '8b2020'}">
          {'✅' if meta.get('compatibility_ok') else '⚠️'} {meta.get('compatibility_notes','Compatibility not checked')}
        </span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Selected components grid ──
    st.markdown('<div class="section-label">Selected components</div>', unsafe_allow_html=True)
    cols = st.columns(min(7, len(CATEGORIES)))
    for i, cat in enumerate(CATEGORIES):
        p = selections.get(cat)
        if not p:
            continue
        with cols[i % 7]:
            pid = p["id"]
            img_url = image_map.get(pid)
            icon = CAT_ICONS.get(cat, "🔧")
            img_html = (
                f'<img class="build-card-img" src="{img_url}" alt="{p["name"]}">'
                if img_url else
                f'<div class="build-card-img-ph">{icon}</div>'
            )
            st.markdown(f"""
            <div class="build-card">
              {img_html}
              <div class="build-card-cat">{cat}</div>
              <div class="build-card-name">{p.get("brand","")} {p.get("name","")[:22]}{'…' if len(p.get("name",""))>22 else ''}</div>
              <div class="build-card-price">${p.get("price",0):,}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Full report ──
    st.divider()
    with st.expander("📋 Full build report", expanded=True):
        st.markdown(f'<div class="report-wrap">{report_text}</div>', unsafe_allow_html=True)

    # ── Report quality (scores from Agent 4, no extra LLM call) ──
    st.divider()
    st.markdown('<div class="section-label">Report quality</div>', unsafe_allow_html=True)
    scores = st.session_state.get("eval_scores")
    if scores:
        ec1, ec2, ec3, ec4, ec5, ec6 = st.columns(6)
        ec1.metric("Overall",        f"{scores.get('overall',7)}/10")
        ec2.metric("Relevance",      f"{scores.get('relevance',7)}/10")
        ec3.metric("Completeness",   f"{scores.get('completeness',7)}/10")
        ec4.metric("Accuracy",       f"{scores.get('accuracy',7)}/10")
        ec5.metric("Compatibility",  f"{scores.get('compatibility',7)}/10")
        ec6.metric("Actionability",  f"{scores.get('actionability',7)}/10")
        st.caption(f"🤖 {scores.get('comment','')}")
    else:
        st.caption("Evaluation scores not available")

    # ── Actions ──
    st.divider()
    col_dl, col_acc, col_new, col_edit = st.columns(4)
    with col_dl:
        st.download_button(
            "⬇️ Download report (.md)",
            data=report_text,
            file_name=f"pc_build_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col_acc:
        if st.button("🎮 Peripheral recommendations", use_container_width=True):
            st.session_state.phase = "accessories"
            st.rerun()
    with col_new:
        if st.button("🔄 New build", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v if not isinstance(v, dict) else dict(v)
            clear_session()
            reset_stats()
            st.rerun()
    with col_edit:
        if st.button("← Edit parts", use_container_width=True):
            st.session_state.phase = "select"
            st.rerun()

    # ── Build JSON ──
    st.divider()
    with st.expander("🔧 Build JSON", expanded=False):
        build_json = {
            "build_id": f"BUILD-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "created_at": datetime.now().isoformat(),
            "name": build_name,
            "tier": tier,
            "performance_score": perf,
            "budget": budget,
            "total_cost": total,
            "use_cases": use_cases,
            "components": {
                cat: {
                    "brand": p.get("brand"), "name": p.get("name"),
                    "price": p.get("price"), "specs": p.get("specs"),
                }
                for cat, p in selections.items()
            },
            "meta": meta,
        }
        st.markdown(f'<div class="json-box">{json.dumps(build_json, indent=2)}</div>', unsafe_allow_html=True)
        st.download_button(
            "⬇️ Download build JSON",
            data=json.dumps(build_json, indent=2),
            file_name=f"build_{datetime.now().strftime('%Y%m%d%H%M%S')}.json",
            mime="application/json",
        )


# ════════════════════════════════════════════════════════════════════
# PHASE: ACCESSORIES
# ════════════════════════════════════════════════════════════════════
elif st.session_state.phase == "accessories":
    from agent.loop import run_accessory_agent

    selections = st.session_state.selections
    intent = st.session_state.intent or {}

    st.markdown("### 🎮 Peripheral & Accessory Recommendations")
    st.caption("Based on your build, AI will suggest monitors, peripherals, and accessories")

    acc_budget = st.number_input("Accessory budget ($)", min_value=0, max_value=5000, value=500, step=50)

    common_needs = ["Monitor", "Keyboard", "Mouse", "Headset", "Desk mat", "Cable management", "RGB lighting"]
    st.markdown("**Common additions (select any):**")
    selected_needs = []
    cols = st.columns(4)
    for i, need in enumerate(common_needs):
        with cols[i % 4]:
            if st.checkbox(need, key=f"acc_{need}"):
                selected_needs.append(need)

    custom = st.text_input("Other accessories you need", placeholder="e.g. UPS, capture card, streaming gear...")
    if custom.strip():
        selected_needs.append(custom.strip())

    col_go, col_back = st.columns([2, 1])
    with col_back:
        if st.button("← Back to build"):
            st.session_state.phase = "result"
            st.rerun()

    with col_go:
        if st.button("🎮 Get recommendations", type="primary", use_container_width=True):
            acc_placeholder = st.empty()
            acc_text = ""

            for chunk in run_accessory_agent(
                selected_build=selections,
                acc_budget=acc_budget,
                extra_needs=selected_needs,
                on_step=lambda n, d: None,
            ):
                acc_text += chunk
                acc_placeholder.markdown(
                    f'<div class="report-wrap">{acc_text}</div>',
                    unsafe_allow_html=True,
                )

            st.download_button(
                "⬇️ Download recommendations",
                data=acc_text,
                file_name=f"peripherals_{datetime.now().strftime('%Y%m%d%H%M%S')}.md",
                mime="text/markdown",
            )