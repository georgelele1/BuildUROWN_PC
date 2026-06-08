"""
Compatibility Rule Engine — Phase 1 improvement.

Replaces LLM-based compatibility checking with deterministic rules.
Zero LLM calls. Zero hallucination risk. Runs in <1ms.

Rules enforced:
  SocketRule      — CPU socket must match Motherboard socket
  RAMRule         — RAM DDR type must match Motherboard DDR type
  PowerRule       — PSU wattage >= (CPU TDP + GPU TDP) * 1.25
  GPUClearanceRule — GPU length <= Case max GPU length
  CoolerClearanceRule — Cooler height <= Case max cooler height
  FormFactorRule  — Motherboard form factor must fit in Case
"""

from dataclasses import dataclass, field
from typing import Optional


# ── Result types ────────────────────────────────────────────────────────

@dataclass
class RuleResult:
    rule: str
    passed: bool
    detail: str
    fix_category: Optional[str] = None
    fix_hint: Optional[str] = None


@dataclass
class CompatibilityReport:
    compatible: bool
    checks: list[RuleResult] = field(default_factory=list)

    @property
    def conflicts(self) -> list[RuleResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "compatible": self.compatible,
            "checks": [
                {
                    "rule": c.rule,
                    "pass": c.passed,
                    "detail": c.detail,
                    **({"fix_category": c.fix_category, "fix_suggestion": c.fix_hint}
                       if not c.passed else {}),
                }
                for c in self.checks
            ],
            "conflicts": [
                {
                    "category": c.fix_category,
                    "issue": c.detail,
                    "fix_suggestion": c.fix_hint,
                }
                for c in self.conflicts
                if c.fix_category
            ],
        }


# ── Socket compatibility tables ─────────────────────────────────────────

# Maps CPU brand/socket keywords → compatible motherboard socket keywords
SOCKET_COMPAT: dict[str, set[str]] = {
    "am5":    {"am5"},
    "am4":    {"am4"},
    "lga1851":{"lga1851"},
    "lga1700":{"lga1700"},
    "lga1200":{"lga1200"},
    "lga1151":{"lga1151"},
    "tr5":    {"tr5"},          # AMD Threadripper 5
    "swrx8":  {"swrx8"},        # AMD Threadripper Pro
}

# ATX / mATX / ITX form factors that fit in each case type
CASE_FORM_FACTOR_SUPPORT: dict[str, set[str]] = {
    "full tower":  {"e-atx", "atx", "matx", "micro-atx", "itx", "mini-itx"},
    "mid tower":   {"atx", "matx", "micro-atx", "itx", "mini-itx"},
    "mini tower":  {"matx", "micro-atx", "itx", "mini-itx"},
    "mini-itx":    {"itx", "mini-itx"},
    "itx":         {"itx", "mini-itx"},
}

# GPU TDP assumptions by VRAM tier when explicit TDP missing (watts)
GPU_TDP_DEFAULTS: dict[str, int] = {
    "4060": 115, "4060 ti": 160, "4070": 200, "4070 ti": 285,
    "4080": 320, "4090": 450, "5070": 250, "5080": 360, "5090": 575,
    "7600": 165, "7700": 180, "7700 xt": 245, "7800 xt": 263,
    "7900 xt": 315, "7900 xtx": 355, "9070": 220, "9070 xt": 260,
}

CPU_TDP_DEFAULTS: dict[str, int] = {
    "i3": 65, "i5": 65, "i7": 125, "i9": 253,
    "ryzen 3": 65, "ryzen 5": 65, "ryzen 7": 105, "ryzen 9": 120,
    "threadripper": 280,
}


# ── Individual rules ────────────────────────────────────────────────────

class SocketRule:
    name = "CPU <-> Motherboard socket"

    def check(self, selections: dict) -> RuleResult:
        cpu = selections.get("CPU", {})
        mb  = selections.get("Motherboard", {})

        cpu_socket = str(cpu.get("socket", "")).lower().replace(" ", "").replace("-", "")
        mb_socket  = str(mb.get("socket",  "")).lower().replace(" ", "").replace("-", "")

        if not cpu_socket or not mb_socket:
            return RuleResult(
                rule=self.name, passed=True,
                detail="Socket data unavailable — skipped (verify manually)",
            )

        if cpu_socket == mb_socket:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"Both {cpu_socket.upper()}",
            )

        # Check compat table
        for key, compatible_set in SOCKET_COMPAT.items():
            if key in cpu_socket and mb_socket in compatible_set:
                return RuleResult(
                    rule=self.name, passed=True,
                    detail=f"CPU {cpu_socket.upper()} compatible with MB {mb_socket.upper()}",
                )

        return RuleResult(
            rule=self.name, passed=False,
            detail=f"CPU socket {cpu_socket.upper()} is incompatible with Motherboard socket {mb_socket.upper()}",
            fix_category="Motherboard",
            fix_hint=f"Replace motherboard with one that supports {cpu_socket.upper()} socket",
        )


class RAMRule:
    name = "RAM type <-> Motherboard"

    def check(self, selections: dict) -> RuleResult:
        ram = selections.get("RAM", {})
        mb  = selections.get("Motherboard", {})

        ram_type = str(ram.get("ram_type", "")).upper().strip()
        mb_type  = str(mb.get("ram_type",  "")).upper().strip()

        if not ram_type or not mb_type:
            return RuleResult(
                rule=self.name, passed=True,
                detail="RAM type data unavailable — skipped (verify manually)",
            )

        if ram_type == mb_type:
            return RuleResult(rule=self.name, passed=True, detail=f"Both {ram_type}")

        return RuleResult(
            rule=self.name, passed=False,
            detail=f"{ram_type} RAM is incompatible with {mb_type} motherboard",
            fix_category="RAM",
            fix_hint=f"Replace RAM with a {mb_type} kit",
        )


class PowerRule:
    name = "PSU wattage"
    HEADROOM = 1.25   # 25% overhead per spec

    def check(self, selections: dict) -> RuleResult:
        cpu = selections.get("CPU", {})
        gpu = selections.get("GPU", {})
        psu = selections.get("PSU", {})

        psu_watts = int(psu.get("wattage", 0) or 0)

        cpu_tdp = int(cpu.get("tdp", 0) or 0)
        if not cpu_tdp:
            # Estimate from name
            name = (cpu.get("name", "") + " " + cpu.get("brand", "")).lower()
            for key, val in CPU_TDP_DEFAULTS.items():
                if key in name:
                    cpu_tdp = val
                    break
            cpu_tdp = cpu_tdp or 65   # safe default

        gpu_tdp = int(gpu.get("tdp", 0) or 0)
        if not gpu_tdp:
            name = (gpu.get("name", "") + " " + gpu.get("brand", "")).lower()
            for key, val in GPU_TDP_DEFAULTS.items():
                if key in name:
                    gpu_tdp = val
                    break
            gpu_tdp = gpu_tdp or 150  # safe default

        required = int((cpu_tdp + gpu_tdp) * self.HEADROOM)

        if not psu_watts:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"PSU wattage data unavailable — estimated requirement: {required}W",
            )

        if psu_watts >= required:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"{psu_watts}W PSU >= {required}W required ({cpu_tdp}W CPU + {gpu_tdp}W GPU × {self.HEADROOM})",
            )

        return RuleResult(
            rule=self.name, passed=False,
            detail=f"{psu_watts}W PSU is insufficient — {required}W required ({cpu_tdp}W CPU + {gpu_tdp}W GPU × {self.HEADROOM})",
            fix_category="PSU",
            fix_hint=f"Replace with a {required + 50}W+ PSU",
        )


class GPUClearanceRule:
    name = "GPU clearance"
    DEFAULT_GPU_LENGTH_MM = 310   # conservative assumption

    def check(self, selections: dict) -> RuleResult:
        gpu  = selections.get("GPU",  {})
        case = selections.get("Case", {})

        gpu_len  = int(gpu.get("length_mm",  0) or 0) or self.DEFAULT_GPU_LENGTH_MM
        case_max = int(case.get("max_gpu_length_mm", 0) or 0)

        if not case_max:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"Case GPU clearance data unavailable — assumed GPU length {gpu_len}mm (verify manually)",
            )

        if gpu_len <= case_max:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"GPU {gpu_len}mm <= Case limit {case_max}mm",
            )

        return RuleResult(
            rule=self.name, passed=False,
            detail=f"GPU length {gpu_len}mm exceeds case limit {case_max}mm",
            fix_category="Case",
            fix_hint=f"Replace case with one supporting GPU length >= {gpu_len}mm",
        )


class CoolerClearanceRule:
    name = "Cooler height clearance"
    DEFAULT_COOLER_HEIGHT_MM = 165

    def check(self, selections: dict) -> RuleResult:
        cooler = selections.get("Cooling", {})
        case   = selections.get("Case",    {})

        cooler_h = int(cooler.get("height_mm", 0) or 0) or self.DEFAULT_COOLER_HEIGHT_MM
        case_max = int(case.get("max_cooler_height_mm", 0) or 0)

        if not case_max:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"Case cooler clearance data unavailable — assumed {cooler_h}mm (verify manually)",
            )

        if cooler_h <= case_max:
            return RuleResult(
                rule=self.name, passed=True,
                detail=f"Cooler {cooler_h}mm <= Case limit {case_max}mm",
            )

        return RuleResult(
            rule=self.name, passed=False,
            detail=f"Cooler height {cooler_h}mm exceeds case limit {case_max}mm",
            fix_category="Cooling",
            fix_hint=f"Replace cooler with one under {case_max}mm height, or use AIO liquid cooler",
        )


class FormFactorRule:
    name = "Motherboard form factor <-> Case"

    def check(self, selections: dict) -> RuleResult:
        mb   = selections.get("Motherboard", {})
        case = selections.get("Case",        {})

        mb_ff = str(mb.get("form_factor", mb.get("form_factors_supported", [""])[0]
                            if isinstance(mb.get("form_factors_supported"), list) else "")).lower().strip()
        case_name = (case.get("name", "") + " " + case.get("specs", "")).lower()

        if not mb_ff:
            return RuleResult(
                rule=self.name, passed=True,
                detail="Motherboard form factor data unavailable — skipped",
            )

        # Check explicit list from case
        case_supported = case.get("form_factors_supported", [])
        if case_supported:
            supported_lower = [f.lower() for f in case_supported]
            if mb_ff in supported_lower or mb_ff.replace("-", "") in [f.replace("-", "") for f in supported_lower]:
                return RuleResult(
                    rule=self.name, passed=True,
                    detail=f"{mb_ff.upper()} supported by case",
                )
            return RuleResult(
                rule=self.name, passed=False,
                detail=f"{mb_ff.upper()} motherboard not supported by case (supports: {', '.join(case_supported)})",
                fix_category="Case",
                fix_hint=f"Replace case with one that supports {mb_ff.upper()} motherboards",
            )

        # Fallback: infer from case name keywords
        for case_type, supported in CASE_FORM_FACTOR_SUPPORT.items():
            if case_type in case_name:
                norm = mb_ff.replace("-", "").replace(" ", "")
                if any(norm == s.replace("-", "").replace(" ", "") for s in supported):
                    return RuleResult(
                        rule=self.name, passed=True,
                        detail=f"{mb_ff.upper()} fits in {case_type} case",
                    )
                return RuleResult(
                    rule=self.name, passed=False,
                    detail=f"{mb_ff.upper()} does not fit in {case_type} case",
                    fix_category="Motherboard",
                    fix_hint=f"Use a smaller form factor motherboard that fits in a {case_type} case",
                )

        return RuleResult(
            rule=self.name, passed=True,
            detail="Case type unrecognized — form factor check skipped (verify manually)",
        )


# ── Main engine ─────────────────────────────────────────────────────────

ALL_RULES = [
    SocketRule(),
    RAMRule(),
    PowerRule(),
    GPUClearanceRule(),
    CoolerClearanceRule(),
    FormFactorRule(),
]


def check_compatibility(selections: dict) -> CompatibilityReport:
    """
    Run all deterministic compatibility rules against a selections dict.

    Args:
        selections: { "CPU": {...}, "GPU": {...}, "Motherboard": {...}, ... }

    Returns:
        CompatibilityReport with .compatible, .checks, .conflicts, .to_dict()
    """
    results = [rule.check(selections) for rule in ALL_RULES]
    compatible = all(r.passed for r in results)
    return CompatibilityReport(compatible=compatible, checks=results)