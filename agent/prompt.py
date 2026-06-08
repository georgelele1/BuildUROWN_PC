"""
Prompt templates for the PC Builder Agent.
Covers all output fields from spec:
  CPU, GPU, Motherboard, RAM, Storage, PSU, Case, Cooling, Fans
  + compatibility report, performance summary, upgrade path, budget breakdown
"""

SYSTEM_PROMPT = """You are an expert PC building consultant with deep knowledge of computer hardware.
Your role is to help users build the perfect PC within their budget and use case.
You provide accurate, up-to-date component recommendations with realistic pricing.
Always enforce compatibility: CPU socket ↔ motherboard chipset, RAM type (DDR4/DDR5),
PSU wattage (GPU TDP + CPU TDP + 20% headroom), GPU length ↔ case clearance,
cooler height ↔ case clearance, and ATX/mATX/ITX form factor consistency.
Never recommend discontinued, unavailable, or overclocked configurations.
Output format is standard Markdown with aligned tables and data-backed recommendations."""

# Minimum viable build cost — anything below this is unachievable
MIN_VIABLE_BUDGET = 350


def build_intent_prompt(user_input: str) -> str:
    return f"""The user wants to build a PC: {user_input}

Analyze their requirements and output ONLY this JSON (no other text):
{{
  "use_cases": ["Gaming", "Video Editing", "AI/ML", "Office", "Streaming"],
  "budget": 1500,
  "budget_currency": "USD",
  "priorities": ["high FPS", "ray tracing", "silent operation"],
  "form_factor": "ATX" or "mATX" or "ITX" or "any",
  "existing_parts": [],
  "tier": "Entry" or "Mid-range" or "High-end" or "Enthusiast",
  "resolution_target": "1080p" or "1440p" or "4K" or "none",
  "is_ai_ml": true or false
}}

If budget is below ${MIN_VIABLE_BUDGET}, still parse it accurately — the system will handle the warning."""


def build_candidates_prompt(user_input: str, intent: dict, n: int) -> str:
    budget = intent.get("budget", 1500)
    use_cases = ", ".join(intent.get("use_cases", ["General use"]))
    tier = intent.get("tier", "Mid-range")
    is_ai_ml = intent.get("is_ai_ml", False)
    form_factor = intent.get("form_factor", "ATX")

    ai_ml_note = """
IMPORTANT — AI/ML workload detected:
- GPU: prioritize VRAM capacity (24GB+ preferred, 16GB minimum)
- RAM: recommend 64GB minimum capacity
- PSU: size for sustained GPU compute load (not just gaming TDP)
- Storage: NVMe with high sequential read for dataset loading
""" if is_ai_ml else ""

    gaming_note = """
IMPORTANT — Gaming workload detected:
- Allocate ~50-60% of budget to CPU+GPU combined
- Balance CPU and GPU — avoid severe bottlenecking
- Prioritize GPU tier for target resolution/FPS
""" if "Gaming" in use_cases else ""

    return f"""Generate {n} realistic PC component options per category for this build.

User request: {user_input}
Budget: ${budget}
Use cases: {use_cases}
Tier: {tier}
Form factor: {form_factor}
{ai_ml_note}{gaming_note}

Categories required (ALL nine must be present):
CPU, GPU, Motherboard, RAM, Storage, PSU, Case, Cooling, Fans

Return ONLY this JSON (no other text):
{{
  "components": {{
    "CPU":         [ {n} product objects ],
    "GPU":         [ {n} product objects ],
    "Motherboard": [ {n} product objects ],
    "RAM":         [ {n} product objects ],
    "Storage":     [ {n} product objects ],
    "PSU":         [ {n} product objects ],
    "Case":        [ {n} product objects ],
    "Cooling":     [ {n} product objects ],
    "Fans":        [ {n} product objects ]
  }}
}}

Each product object:
{{
  "id": "unique_short_id",
  "brand": "string",
  "name": "string",
  "price": number,
  "specs": "1-2 key specs (max 60 chars)",
  "score": 0.0-10.0,
  "recommended": true or false,
  "socket": "AM5/LGA1700/etc (CPU and Motherboard only)",
  "ram_type": "DDR4 or DDR5 (Motherboard and RAM only)",
  "wattage": number (PSU only),
  "tdp": number (CPU, GPU, Cooling only),
  "max_gpu_length_mm": number (Case only),
  "max_cooler_height_mm": number (Case only),
  "form_factors_supported": ["ATX","mATX","ITX"] (Case and Motherboard only)
}}

Compatibility rules to enforce in your selections:
- CPU socket must match Motherboard socket
- RAM ram_type must match Motherboard ram_type
- PSU wattage >= (CPU tdp + GPU tdp) * 1.25
- GPU length <= Case max_gpu_length_mm
- Cooler height <= Case max_cooler_height_mm
- Motherboard form factor must be in Case form_factors_supported
- Recommended picks across all categories must total approximately ${budget}
- Use real products available in 2024-2025, no discontinued parts"""


def build_compatibility_prompt(selections: dict) -> str:
    parts = {cat: f"{p['brand']} {p['name']} | specs: {p.get('specs','-')} | socket: {p.get('socket','-')} | ram_type: {p.get('ram_type','-')} | tdp: {p.get('tdp','-')}W | wattage: {p.get('wattage','-')}W | max_gpu_length: {p.get('max_gpu_length_mm','-')}mm | max_cooler_height: {p.get('max_cooler_height_mm','-')}mm | form_factors: {p.get('form_factors_supported','-')}"
             for cat, p in selections.items()}
    return f"""Check ALL compatibility rules for this PC build and return ONLY this JSON:

Components:
{chr(10).join(f'  {cat}: {desc}' for cat, desc in parts.items())}

Check each rule:
1. CPU socket == Motherboard socket
2. RAM ram_type == Motherboard ram_type
3. PSU wattage >= (CPU tdp + GPU tdp) * 1.25
4. GPU physical length <= Case max_gpu_length_mm (assume GPU length ~310mm if unknown)
5. Cooler height <= Case max_cooler_height_mm (assume cooler height ~165mm if unknown)
6. Motherboard form factor in Case form_factors_supported

Return ONLY this JSON:
{{
  "compatible": true or false,
  "checks": [
    {{"rule": "CPU↔Motherboard socket", "pass": true, "detail": "Both AM5"}},
    {{"rule": "RAM type", "pass": true, "detail": "Both DDR5"}},
    {{"rule": "PSU wattage", "pass": true, "detail": "650W >= 375W required (300W GPU + 65W CPU) * 1.25"}},
    {{"rule": "GPU clearance", "pass": true, "detail": "310mm <= 380mm case limit"}},
    {{"rule": "Cooler clearance", "pass": true, "detail": "165mm <= 170mm case limit"}},
    {{"rule": "Motherboard form factor", "pass": true, "detail": "ATX supported by case"}}
  ],
  "conflicts": [
    {{"category": "RAM", "issue": "DDR4 RAM incompatible with DDR5 motherboard", "fix_category": "RAM", "fix_suggestion": "Replace with DDR5-6000 kit"}}
  ]
}}

conflicts array must be empty [] if fully compatible."""


def build_alternatives_prompt(over_by: int, selections: dict, intent: dict) -> str:
    use_cases = ", ".join(intent.get("use_cases", ["General"]))
    parts_text = "\n".join(
        f"- {cat}: {p['brand']} {p['name']} ${p['price']}"
        for cat, p in selections.items()
    )
    return f"""The user's PC build is over budget by ${over_by}.

Current build (total ${sum(p['price'] for p in selections.values())}):
{parts_text}

Use case: {use_cases}

Suggest 3 specific component swaps to bring the build within budget.
Prioritize swaps that have lowest performance impact.
Return ONLY this JSON:
{{
  "swaps": [
    {{
      "category": "GPU",
      "current": "RTX 4070 Ti $799",
      "alternative": "RTX 4070 $599",
      "savings": 200,
      "performance_impact": "~10% lower at 4K, negligible at 1440p",
      "recommended": true
    }}
  ],
  "total_possible_savings": 350
}}"""


def build_report_prompt(user_input: str, intent: dict, selections: dict,
                        compatibility: dict = None, alternatives: dict = None) -> str:
    budget = intent.get("budget", 1500)
    use_cases = ", ".join(intent.get("use_cases", ["General use"]))
    total = sum(p.get("price", 0) for p in selections.values())
    over_budget = total > budget
    budget_diff = total - budget

    parts_text = "\n".join(
        f"- {cat}: {p['brand']} {p['name']} (${p['price']}) — {p['specs']}"
        for cat, p in selections.items()
    )

    # Compatibility section
    compat_lines = ""
    if compatibility:
        for c in compatibility.get("checks", []):
            icon = "✅" if c.get("pass") else "⚠️"
            compat_lines += f"- {icon} {c['rule']}: {c['detail']}\n"
        for conflict in compatibility.get("conflicts", []):
            compat_lines += f"- ❌ **{conflict['category']}**: {conflict['issue']} → {conflict.get('fix_suggestion','')}\n"
    else:
        compat_lines = "- ✅ Compatibility pre-validated during component selection\n"

    # Budget warning section
    budget_section = ""
    if over_budget:
        budget_section = f"""
## ⚠️ Budget Warning

This build costs **${total:,}** — **${budget_diff:,} over** your ${budget:,} budget.

"""
        if alternatives and alternatives.get("swaps"):
            budget_section += "**Suggested swaps to reduce cost:**\n\n"
            budget_section += "| Swap | Current | Alternative | Savings | Impact |\n"
            budget_section += "|------|---------|-------------|---------|--------|\n"
            for s in alternatives["swaps"]:
                rec = " ★" if s.get("recommended") else ""
                budget_section += f"| {s['category']}{rec} | {s['current']} | {s['alternative']} | ${s['savings']} | {s['performance_impact']} |\n"

    # Budget breakdown
    breakdown_rows = "\n".join(
        f"| {cat} | {p['brand']} {p['name']} | ${p['price']:,} | {round(p['price']/total*100) if total else 0}% |"
        for cat, p in selections.items()
    )

    return f"""Generate a complete PC build analysis report.

User request: {user_input}
Use cases: {use_cases}
Budget: ${budget:,}
Total: ${total:,}
{"⚠️ OVER BUDGET BY $" + str(budget_diff) if over_budget else "✅ Within budget"}

Selected components:
{parts_text}

Write this exact Markdown report:

# 🖥️ PC Build Report

> Built for: {use_cases} | Budget: ${budget:,} | Total: ${total:,}{"  ⚠️ Over by $" + str(budget_diff) if over_budget else ""}
{budget_section}
## ⚡ Performance Summary

| Workload | Rating | Notes |
|----------|--------|-------|
| Gaming 1080p | X/10 | fps estimate |
| Gaming 1440p | X/10 | fps estimate |
| Gaming 4K    | X/10 | fps estimate |
| Content Creation | X/10 | render/export notes |
| AI / ML | X/10 | VRAM and throughput notes |
| Productivity | X/10 | day-to-day feel |
| Value for Money | X/10 | performance per dollar |

## 🔧 Component Analysis

(For each of the 9 components: role in this build, key strength, any caveat)

## ✅ Compatibility Report

{compat_lines}

## 💰 Budget Breakdown

| Category | Component | Price | % of Budget |
|----------|-----------|-------|-------------|
{breakdown_rows}
| **Total** | | **${total:,}** | **100%** |

## 🏆 What This Build Excels At

(2-3 sentences on the build's clear strengths and ideal workloads)

## ⬆️ Upgrade Path

| Priority | Upgrade | Est. Cost | Performance Impact |
|----------|---------|-----------|-------------------|
| 1 | ... | $... | ... |
| 2 | ... | $... | ... |
| 3 | ... | $... | ... |

## 🛠️ Build Notes

- [CPU cooler mounting notes for this socket]
- [RAM XMP/EXPO profile activation]
- [Case fan layout recommendation]
- [BIOS update before installing CPU]
- [Where to buy each component for best price]

---
*PC Builder Agent · {use_cases} · ${total:,} total*"""


def build_accessory_prompt(build: dict, budget: float, extra_needs: list) -> str:
    gpu = build.get("GPU", {})
    product_name = f"{gpu.get('brand','')} {gpu.get('name','')}"
    needs_str = ", ".join(extra_needs) if extra_needs else "common peripherals"
    return f"""The user completed a PC build centered on: {product_name} (${gpu.get('price','')})
Peripheral budget: ${budget}
Interested in: {needs_str}

Recommend 5 peripherals/accessories that complement this build.

# 🎮 Recommended Peripherals & Accessories

> Paired with your {product_name} build

## Recommended Items

(For each: name, why it pairs well, price, where to buy, priority: Must-have / Nice-to-have)

## 💰 Budget Breakdown

| Item | Price | Priority |
|------|-------|----------|
(list each)
| **Total** | **$X** | |

## 💡 Priority Guide

(What to buy first, what can wait, what to skip if tight on budget)"""