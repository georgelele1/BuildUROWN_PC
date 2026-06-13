from __future__ import annotations

import tempfile
import unittest
import json
import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agent.agents.evaluator import EvaluatorAgent
from agent.agents.visual import VisualAgent, VisualResult
from agent.budget_policy import apply_budget_policy
from agent.chains import extract_budget, fallback_build, fallback_plan, run_with_fallback
from agent.harness import CurrencyChecker, PartsChecker
from agent.memory import find_similar_builds, make_record, save_record
from agent.models import (
    BuildResult,
    Component,
    EvalResult,
    HarnessResult,
    PartsCheckResult,
)
from agent.refine import _refined_budget
from agent.product_catalog import ProductCandidate, ProductCatalog
from agent.ingestion.adapters import (
    lianli_body_script_url,
    parse_lianli_body,
    parse_product_page,
)
from agent.ingestion.crawler import CatalogCrawler
from agent.ingestion.models import FetchResult, SourceConfig
from agent.ingestion.models import MarketplaceCandidate, ProductObservation
from agent.ingestion.matcher import OfficialProduct, match_candidate
from agent.ingestion.repository import IngestionRepository
from agent.usage import UsageTracker, _UsageCallback
from agent.workflow import PCBuilderWorkflow
from agent.tools import (
    PC_BUILDER_TOOLS,
    check_compatibility,
    search_build_history,
    search_products,
    validate_build_candidate,
)


def component(category: str, price: float = 100, quantity: int = 1) -> Component:
    return Component(
        category=category,
        brand="Test",
        name=category,
        quantity=quantity,
        price=price,
        specs="",
        reason="",
    )


class CoreRegressionTests(unittest.TestCase):
    def test_structured_tools_are_registered(self) -> None:
        self.assertEqual(
            {tool.name for tool in PC_BUILDER_TOOLS},
            {
                "search_products",
                "check_compatibility",
                "verify_prices",
                "search_build_history",
            },
        )

    def test_compatibility_tool_detects_socket_ddr_and_psu_failures(self) -> None:
        plan = fallback_plan("$1500 gaming")
        build = BuildResult(
            build_name="incompatible",
            budget=1500,
            total_price=0,
            target_use_case="gaming",
            performance_summary="",
            components=[
                Component(
                    category="CPU", brand="AMD", name="Ryzen Test",
                    price=200, specs="AM5, 105W TDP", reason="",
                ),
                Component(
                    category="GPU", brand="Test", name="GPU",
                    price=500, specs="300W TBP", reason="",
                ),
                Component(
                    category="Motherboard", brand="Test", name="Board",
                    price=150, specs="AM4, DDR4, ATX", reason="",
                ),
                Component(
                    category="RAM", brand="Test", name="Memory",
                    price=100, specs="2x16GB DDR5", reason="", quantity=2,
                ),
                Component(
                    category="PSU", brand="Test", name="PSU",
                    price=80, specs="450W", reason="",
                ),
                Component(
                    category="Case", brand="Test", name="Case",
                    price=80, specs="mATX", reason="",
                ),
            ],
            compatibility_summary="",
        )

        result = check_compatibility(plan, build)

        self.assertFalse(result["passed"])
        self.assertTrue(any("AM5" in issue and "AM4" in issue for issue in result["issues"]))
        self.assertTrue(any("DDR5" in issue and "DDR4" in issue for issue in result["issues"]))
        self.assertTrue(any("电源余量不足" in issue for issue in result["issues"]))
        self.assertTrue(any("无法容纳" in issue for issue in result["issues"]))

    def test_product_search_tool_limits_prompt_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "products.csv"
            fields = [
                "part_id", "category", "brand", "model", "key_specs",
                "socket", "chipset", "ram_type", "form_factor",
                "estimated_price_min_cny", "estimated_price_max_cny",
                "typical_power_w", "compatibility_tags", "data_quality",
                "jd_search_url", "last_checked_date",
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index in range(3):
                    writer.writerow({
                        "part_id": f"CPU-{index}",
                        "category": "CPU",
                        "brand": "Test",
                        "model": f"CPU Model {index}",
                        "key_specs": "AM5 DDR5",
                        "socket": "AM5",
                        "ram_type": "DDR5",
                        "estimated_price_min_cny": str(800 + index * 50),
                        "estimated_price_max_cny": str(900 + index * 50),
                        "typical_power_w": "65",
                        "data_quality": "test",
                    })

            result = search_products(
                fallback_plan("预算10000元 游戏", currency_code="CNY"),
                "CNY",
                7.25,
                Path(tmp) / "products.db",
                Path(tmp),
                per_category=2,
            )

        self.assertLessEqual(len(result.candidates["CPU"]), 2)
        self.assertNotIn('"checked"', result.context)
        self.assertNotIn('"tags"', result.context)

    def test_budget_policy_adds_confidence_and_category_price_ranges(self) -> None:
        plan, _ = apply_budget_policy(
            fallback_plan("budget gaming PC", currency_code="USD"),
            "budget gaming PC",
            1.0,
        )

        self.assertTrue(plan.requires_clarification)
        self.assertIn("budget", plan.missing_requirements)
        self.assertIn("target_resolution", plan.missing_requirements)
        self.assertGreater(plan.category_price_ranges["GPU"]["target"], 0)
        self.assertGreater(
            plan.category_price_ranges["GPU"]["stretch"],
            plan.category_price_ranges["GPU"]["max"],
        )

    def test_unmatched_builder_product_is_quarantined_when_local_choices_exist(self) -> None:
        plan, _ = apply_budget_policy(
            fallback_plan("$1500 gaming 1440p"),
            "$1500 gaming 1440p",
            1.0,
        )
        build = BuildResult(
            build_name="external suggestion",
            budget=plan.budget,
            total_price=0,
            target_use_case=plan.use_case,
            performance_summary="",
            components=[component("CPU", 190)],
            compatibility_summary="",
        )
        candidate = ProductCandidate(
            product_id="cpu-local",
            category="CPU",
            brand="AMD",
            model="Ryzen 5 7600",
            price=190,
            price_min=180,
            price_max=210,
            currency_code="USD",
            specs="AM5 65W",
            socket="AM5",
            chipset="",
            ram_type="DDR5",
            form_factor="",
            power_w=65,
            compatibility_tags="",
            source="test",
            source_url="https://example.test/cpu",
            last_checked_date="2026-06-12",
        )

        result = validate_build_candidate(plan, build, {"CPU": [candidate]})

        self.assertFalse(result["passed"])
        self.assertEqual(build.components[0].source_status, "external_unverified")
        self.assertTrue(any("没有可核验" in issue for issue in result["issues"]))

    def test_external_verifier_can_promote_an_exact_product(self) -> None:
        plan, _ = apply_budget_policy(
            fallback_plan("$1500 gaming 1440p"),
            "$1500 gaming 1440p",
            1.0,
        )
        build = BuildResult(
            build_name="verified external",
            budget=plan.budget,
            total_price=0,
            target_use_case=plan.use_case,
            performance_summary="",
            components=[component("CPU", 190)],
            compatibility_summary="",
        )

        result = validate_build_candidate(
            plan,
            build,
            {},
            external_verifier=lambda _: {
                "verified": True,
                "product_id": "external-cpu",
                "price_min": 180,
                "price_max": 210,
                "source_url": "https://example.test/external-cpu",
                "verified_at": "2026-06-12",
            },
        )

        self.assertTrue(result["passed"])
        self.assertEqual(build.components[0].source_status, "external_verified")
        self.assertEqual(build.components[0].product_id, "external-cpu")

    def test_repair_gate_replaces_invalid_product_and_revalidates(self) -> None:
        plan, policy = apply_budget_policy(
            fallback_plan("$1500 gaming 1440p"),
            "$1500 gaming 1440p",
            1.0,
        )
        original = BuildResult(
            build_name="invalid",
            budget=plan.budget,
            total_price=0,
            target_use_case=plan.use_case,
            performance_summary="",
            components=[component("CPU", 190)],
            compatibility_summary="",
        )
        repaired = original.model_copy(deep=True)
        repaired.components[0].brand = "AMD"
        repaired.components[0].name = "Ryzen 5 7600"
        candidate = ProductCandidate(
            product_id="cpu-local",
            category="CPU",
            brand="AMD",
            model="Ryzen 5 7600",
            price=190,
            price_min=180,
            price_max=210,
            currency_code="USD",
            specs="AM5 65W",
            socket="AM5",
            chipset="",
            ram_type="DDR5",
            form_factor="",
            power_w=65,
            compatibility_tags="",
            source="test",
            source_url="https://example.test/cpu",
            last_checked_date="2026-06-12",
        )

        class RepairingBuilder:
            def repair(self, *args):
                return repaired

        workflow = PCBuilderWorkflow(builder=RepairingBuilder())
        result = workflow._验证与修复({
            "user_input": "$1500 gaming 1440p",
            "plan": plan,
            "build": original,
            "product_candidates": {"CPU": [candidate]},
            "currency_code": "USD",
            "currency_symbol": "$",
            "product_context": "",
            "build_policy": policy,
        })

        self.assertEqual(result["repair_attempts"], 1)
        self.assertTrue(result["pre_validation"]["passed"])
        self.assertEqual(result["build"].components[0].product_id, "cpu-local")

    def test_history_tool_returns_compact_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "builds.db"
            plan = fallback_plan("$1500 gaming 1440p")
            build = fallback_build(plan, currency_code="USD")
            save_record(
                make_record(
                    user_input="gaming 1440p",
                    plan=plan,
                    build=build,
                    evaluation=EvalResult(passed=True, score=9),
                    harness=HarnessResult(
                        overall_passed=True,
                        parts=PartsCheckResult(passed=True, score=9),
                    ),
                    currency_code="USD",
                    currency_symbol="$",
                    exchange_rate=1.0,
                ),
                db_path,
            )

            result = search_build_history(
                "gaming 1440p",
                plan,
                "USD",
                db_path,
                top_n=2,
            )

        self.assertEqual(len(result.records), 1)
        self.assertIn('"components"', result.context)
        self.assertNotIn("compatibility_notes", result.context)
        self.assertNotIn("performance_summary", result.context)

    def test_lianli_adapter_follows_body_script_and_stores_official_product(self) -> None:
        shell = """
        <html><body>
        <script src="https://cdn.example/product.Body.js?v=1"></script>
        </body></html>
        """
        body = (
            "document.write('"
            "\\u003ch1 class=\\\"w-title\\\"\\u003e"
            "UNI FAN SL120 V2"
            "\\u003c/h1\\u003e"
            "\\u003cdiv\\u003e120mm 三联包 黑色\\u003c/div\\u003e"
            "');"
        )
        source = SourceConfig(
            source_id="lianli-test",
            url="https://lianli-cn.com/productinfo/123.html",
            category="Fans",
            brand="LIAN LI",
            adapter="lianli",
            source_role="official",
        )
        self.assertEqual(
            lianli_body_script_url(source.url, shell),
            "https://cdn.example/product.Body.js?v=1",
        )
        parsed = parse_lianli_body(source, body)
        self.assertEqual(parsed.model, "UNI FAN SL120 V2")
        self.assertIn("120mm 三联包 黑色", parsed.specs)
        self.assertEqual(parsed.price, None)

        class FakeFetcher:
            def fetch(self, requested, etag="", last_modified=""):
                if requested.url == source.url:
                    return FetchResult(
                        url=requested.url,
                        status_code=200,
                        body=shell,
                        content_type="text/html",
                    )
                return FetchResult(
                    url=requested.url,
                    status_code=200,
                    body=body,
                    content_type="application/javascript",
                )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "products.db"
            ProductCatalog(db_path)
            repository = IngestionRepository(db_path)
            summary = CatalogCrawler(repository, FakeFetcher()).run([source])
            conn = sqlite3.connect(db_path)
            try:
                official = conn.execute(
                    """
                    SELECT official_product_id, model, specs
                    FROM official_products
                    """
                ).fetchone()
                catalog_count = conn.execute(
                    "SELECT COUNT(*) FROM products"
                ).fetchone()[0]
            finally:
                conn.close()

        self.assertEqual(summary.fetched, 2)
        self.assertEqual(summary.updated, 1)
        self.assertEqual(official[0], "lianli-123")
        self.assertEqual(official[1], "UNI FAN SL120 V2")
        self.assertIn("120mm 三联包 黑色", official[2])
        self.assertEqual(catalog_count, 0)

    def test_marketplace_matcher_confirms_exact_model_and_rejects_conflicts(self) -> None:
        official = OfficialProduct(
            product_id="lianli-sl120-v2-3-black",
            brand="LIAN LI",
            model="UNI FAN SL120 V2",
            category="Fans",
            specs="120mm 三联包 黑色",
        )
        exact = MarketplaceCandidate(
            platform="jd",
            sku="JD-EXACT",
            title="联力 UNI FAN SL120 V2 120mm 三联包 黑色 含控制器",
            product_url="https://item.jd.com/exact.html",
            category="Fans",
            brand="联力",
        )
        wrong_size = MarketplaceCandidate(
            platform="jd",
            sku="JD-WRONG-SIZE",
            title="联力 UNI FAN SL140 V2 140mm 三联包 黑色",
            product_url="https://item.jd.com/wrong.html",
            category="Fans",
            brand="联力",
        )
        accessory = MarketplaceCandidate(
            platform="jd",
            sku="JD-ACCESSORY",
            title="联力风扇控制器替换线材",
            product_url="https://item.jd.com/accessory.html",
            category="Fans",
            brand="联力",
        )

        exact_result = match_candidate(official, exact)
        wrong_size_result = match_candidate(official, wrong_size)
        accessory_result = match_candidate(official, accessory)

        self.assertEqual(exact_result.status, "confirmed")
        self.assertGreaterEqual(exact_result.score, 90)
        self.assertEqual(wrong_size_result.status, "rejected")
        self.assertIn("尺寸冲突", wrong_size_result.reasons[0])
        self.assertEqual(accessory_result.status, "rejected")
        self.assertIn("配件", accessory_result.reasons[0])

    def test_confirmed_marketplace_price_promotes_official_product(self) -> None:
        official = ProductObservation(
            source_id="lianli-official",
            source_url="https://lianli-cn.com/productinfo/test.html",
            category="Fans",
            brand="LIAN LI",
            model="UNI FAN SL120 V2",
            product_id="lianli-sl120-v2",
            specs="120mm 三联包 黑色",
        )
        candidate = MarketplaceCandidate(
            platform="jd",
            sku="100000000001",
            title="联力 LIAN LI UNI FAN SL120 V2 120mm 三联包 黑色",
            product_url="https://item.jd.com/100000000001.html",
            category="Fans",
            brand="联力",
            seller="京东自营",
            price=599,
            currency="CNY",
            availability="in_stock",
        )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "products.db"
            ProductCatalog(db_path)
            repository = IngestionRepository(db_path)
            repository.upsert_official_product(official)
            repository.ingest_marketplace_candidates([candidate])
            counts = repository.match_marketplace_candidates("jd")
            updated = repository.apply_confirmed_prices()
            conn = sqlite3.connect(db_path)
            try:
                product = conn.execute(
                    """
                    SELECT brand, model, price_min_cny, price_max_cny, source
                    FROM products WHERE product_id = ?
                    """,
                    ("lianli-sl120-v2",),
                ).fetchone()
                mapping = conn.execute(
                    """
                    SELECT score, status FROM product_mappings
                    WHERE official_product_id = ? AND platform = ? AND sku = ?
                    """,
                    ("lianli-sl120-v2", "jd", "100000000001"),
                ).fetchone()
            finally:
                conn.close()

        self.assertEqual(counts["confirmed"], 1)
        self.assertEqual(updated, 1)
        self.assertEqual(mapping[1], "confirmed")
        self.assertGreaterEqual(mapping[0], 90)
        self.assertEqual(product[0], "LIAN LI")
        self.assertEqual(product[1], "UNI FAN SL120 V2")
        self.assertEqual(product[2], 599)
        self.assertEqual(product[3], 599)
        self.assertEqual(product[4], "crawler:jd:100000000001")

    def test_jsonld_product_page_updates_catalog_and_price_history(self) -> None:
        html = """
        <html><head>
        <script type="application/ld+json">
        {
          "@context": "https://schema.org",
          "@type": "Product",
          "sku": "GPU-TEST-1",
          "name": "RTX Test OC",
          "brand": {"@type": "Brand", "name": "TestVendor"},
          "description": "320 mm graphics card",
          "additionalProperty": [
            {"@type": "PropertyValue", "name": "Power", "value": "360 W"},
            {"@type": "PropertyValue", "name": "Form Factor", "value": "3-slot"}
          ],
          "offers": {
            "@type": "Offer",
            "price": "999.00",
            "priceCurrency": "USD",
            "availability": "https://schema.org/InStock"
          }
        }
        </script>
        </head></html>
        """
        source = SourceConfig(
            source_id="vendor-gpu-test",
            url="https://example.test/gpu",
            category="GPU",
        )
        observation = parse_product_page(source, html)
        self.assertEqual(observation.brand, "TestVendor")
        self.assertEqual(observation.model, "RTX Test OC")
        self.assertEqual(observation.price, 999)
        self.assertEqual(observation.power_w, 360)

        class FakeFetcher:
            def fetch(self, source, etag="", last_modified=""):
                return FetchResult(
                    url=source.url,
                    status_code=200,
                    body=html,
                    content_type="text/html",
                    etag='"v1"',
                )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "products.db"
            ProductCatalog(db_path)
            repository = IngestionRepository(db_path)
            summary = CatalogCrawler(repository, FakeFetcher()).run(
                [source],
                {"USD": 7.0},
            )
            conn = sqlite3.connect(db_path)
            try:
                product = conn.execute(
                    """
                    SELECT price_min_cny, price_max_cny, power_w, source
                    FROM products WHERE product_id = 'GPU-TEST-1'
                    """
                ).fetchone()
                price_count = conn.execute(
                    "SELECT COUNT(*) FROM product_prices"
                ).fetchone()[0]
            finally:
                conn.close()

        self.assertEqual(summary.updated, 1)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(product[0], 6993)
        self.assertEqual(product[1], 6993)
        self.assertEqual(product[2], 360)
        self.assertEqual(product[3], "crawler:vendor-gpu-test")
        self.assertEqual(price_count, 1)

    def test_visual_agent_integrates_prompt_and_image_generation(self) -> None:
        build = fallback_build(fallback_plan("$1500 gaming"), currency_code="USD")

        class FakePromptAgent:
            def run(self, build, style, color_theme, extra_features):
                self.args = (build, style, color_theme, extra_features)
                return "integrated image prompt"

        class FakeImageAgent:
            def run(self, **kwargs):
                self.kwargs = kwargs
                return kwargs["output_path"]

        prompt_agent = FakePromptAgent()
        image_agent = FakeImageAgent()
        result = VisualAgent(prompt_agent, image_agent).run(
            build=build,
            style="minimal",
            color_theme="black",
            extra_features="glass side panel",
            generate_image=True,
            output_path="output.png",
            model="gpt-image-2",
            size="1536x1024",
            quality="high",
        )

        self.assertEqual(result.prompt, "integrated image prompt")
        self.assertEqual(result.image_path, "output.png")
        self.assertEqual(image_agent.kwargs["prompt"], result.prompt)
        self.assertEqual(image_agent.kwargs["model"], "gpt-image-2")
        self.assertEqual(image_agent.kwargs["size"], "1536x1024")
        self.assertEqual(image_agent.kwargs["quality"], "high")

    def test_agent_workflow_processes_complete_result_in_one_run(self) -> None:
        plan = fallback_plan("$1500 gaming")
        build = fallback_build(plan, currency_code="USD")
        evaluation = EvalResult(passed=True, score=9)
        harness = HarnessResult(
            overall_passed=True,
            parts=PartsCheckResult(passed=True, score=9),
        )

        class FakePlanner:
            def run(self, *args):
                return plan

        class FakeBuilder:
            def run(self, *args):
                return build

        class FakeEvaluator:
            def run(self, *args):
                return evaluation

        class FakeVisual:
            def run(self, **kwargs):
                self.kwargs = kwargs
                return VisualResult(prompt="complete visual prompt")

        visual = FakeVisual()
        workflow = PCBuilderWorkflow(
            planner=FakePlanner(),
            builder=FakeBuilder(),
            evaluator=FakeEvaluator(),
            visual=visual,
        )

        with tempfile.TemporaryDirectory() as tmp, patch(
            "agent.workflow.run_harness",
            return_value=harness,
        ):
            steps = []
            result = workflow.run(
                {
                    "user_input": "$1500 gaming",
                    "currency_code": "USD",
                    "currency_symbol": "$",
                    "exchange_rate": 1.0,
                    "image_style": "minimal",
                    "image_color_theme": "black",
                    "image_extra_features": "glass",
                    "generate_image": False,
                    "image_model": "gpt-image-2",
                    "image_size": "1024x1024",
                    "image_quality": "medium",
                    "output_dir": tmp,
                    "db_path": str(Path(tmp) / "builds.db"),
                    "product_db_path": str(Path(tmp) / "products.db"),
                    "product_csv_dir": tmp,
                    "persist_results": False,
                },
                on_step=steps.append,
            )

        self.assertEqual(result["plan"].budget, plan.budget)
        self.assertEqual(result["plan"].use_case, plan.use_case)
        self.assertTrue(result["plan"].procurement_strategy)
        self.assertEqual(result["build"], build)
        self.assertEqual(result["evaluation"], evaluation)
        self.assertEqual(result["harness"], harness)
        self.assertEqual(result["image_prompt"], "complete visual prompt")
        self.assertEqual(result["image_path"], "")
        self.assertFalse(visual.kwargs["generate_image"])
        self.assertEqual(len(steps), 11)
        self.assertEqual(result["catalog_stats"]["total_products"], 0)
        self.assertEqual(result["usage_metrics"]["total_tokens"], 0)

    def test_product_catalog_imports_and_filters_by_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "products.csv"
            fields = [
                "part_id", "category", "brand", "model", "key_specs",
                "socket", "chipset", "ram_type", "form_factor",
                "estimated_price_min_cny", "estimated_price_max_cny",
                "typical_power_w", "compatibility_tags", "data_quality",
                "jd_search_url", "last_checked_date",
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "part_id": "CPU-1",
                    "category": "CPU",
                    "brand": "AMD",
                    "model": "Ryzen Test",
                    "key_specs": "AM5 DDR5",
                    "socket": "AM5",
                    "ram_type": "DDR5",
                    "estimated_price_min_cny": "1000",
                    "estimated_price_max_cny": "1200",
                    "typical_power_w": "65",
                    "data_quality": "test",
                    "last_checked_date": "2026-06-10",
                })
                writer.writerow({
                    "part_id": "MB-1",
                    "category": "Motherboard",
                    "brand": "Test",
                    "model": "AM5 Board",
                    "key_specs": "AM5 DDR5",
                    "socket": "AM5",
                    "ram_type": "DDR5",
                    "estimated_price_min_cny": "800",
                    "estimated_price_max_cny": "1000",
                    "data_quality": "test",
                    "last_checked_date": "2026-06-10",
                })
                writer.writerow({
                    "part_id": "MB-2",
                    "category": "Motherboard",
                    "brand": "Test",
                    "model": "AM4 Board",
                    "key_specs": "AM4 DDR4",
                    "socket": "AM4",
                    "ram_type": "DDR4",
                    "estimated_price_min_cny": "800",
                    "estimated_price_max_cny": "1000",
                    "data_quality": "test",
                    "last_checked_date": "2026-06-10",
                })
                writer.writerow({
                    "part_id": "CASE-1",
                    "category": "Case",
                    "brand": "Test",
                    "model": "Panoramic Mid Tower",
                    "key_specs": "ATX panoramic mid tower",
                    "form_factor": "ATX",
                    "estimated_price_min_cny": "900",
                    "estimated_price_max_cny": "1200",
                    "compatibility_tags": "ATX|panoramic",
                    "data_quality": "test",
                    "last_checked_date": "2026-06-10",
                })

            catalog = ProductCatalog(Path(tmp) / "products.db", [csv_path])
            plan = fallback_plan("$1500 gaming")
            candidates = catalog.search_for_plan(
                plan,
                currency_code="USD",
                exchange_rate=1.0,
            )
            full_tower_candidates = catalog.search_for_plan(
                plan.model_copy(update={"constraints": ["海景房全塔机箱"]}),
                currency_code="USD",
                exchange_rate=1.0,
            )
            product_count = catalog.count()

        self.assertEqual(product_count, 4)
        self.assertEqual(candidates["CPU"][0].model, "Ryzen Test")
        self.assertEqual(candidates["CPU"][0].currency_code, "USD")
        self.assertEqual(
            [item.model for item in candidates["Motherboard"]],
            ["AM5 Board"],
        )
        self.assertEqual(full_tower_candidates["Case"], [])

    def test_office_igpu_policy_compresses_low_priority_categories(self) -> None:
        plan = fallback_plan("预算5000元 办公 核显 不要独立显卡", currency_code="CNY")
        plan = plan.model_copy(
            update={
                "use_case": "办公",
                "constraints": ["使用核显，不配置独立显卡", "封闭式侧板，不要玻璃"],
            }
        )
        plan, policy = apply_budget_policy(
            plan,
            "预算5000元办公电脑，核显，封闭式侧板不要玻璃",
            7.25,
        )
        with tempfile.TemporaryDirectory() as tmp:
            catalog = ProductCatalog(
                Path(tmp) / "products.db",
                Path("data").glob("*.csv"),
            )
            candidates = catalog.search_for_plan(
                plan,
                "CNY",
                7.25,
                policy=policy,
            )

        self.assertFalse(policy.allow_discrete_gpu)
        self.assertEqual(policy.budget_tier, "entry")
        self.assertEqual(candidates["GPU"], [])
        self.assertEqual(candidates["Case"], [])
        for category in ("Cooling", "Fans", "PSU"):
            ceiling = plan.budget * policy.maximum_shares[category]
            self.assertTrue(
                all(item.price <= ceiling for item in candidates[category])
            )
        self.assertTrue(
            all(
                "g" in item.model.lower()
                or "核显" in item.specs
                or "igpu" in item.specs.lower()
                for item in candidates["CPU"]
            )
        )

    def test_budget_policy_is_currency_independent_and_tier_sensitive(self) -> None:
        cny_plan = fallback_plan("游戏", currency_code="CNY").model_copy(
            update={"budget": 15000, "use_case": "游戏"}
        )
        usd_plan = fallback_plan("gaming", currency_code="USD").model_copy(
            update={"budget": round(15000 / 7.25, 2), "use_case": "gaming"}
        )
        _, cny_policy = apply_budget_policy(cny_plan, "游戏", 7.25)
        _, usd_policy = apply_budget_policy(usd_plan, "gaming", 1.0)

        self.assertEqual(cny_policy.budget_tier, usd_policy.budget_tier)
        self.assertEqual(cny_policy.target_shares, usd_policy.target_shares)

        entry_plan = usd_plan.model_copy(update={"budget": 650})
        high_plan = usd_plan.model_copy(update={"budget": 3000})
        _, entry_policy = apply_budget_policy(entry_plan, "gaming", 1.0)
        _, high_policy = apply_budget_policy(high_plan, "gaming", 1.0)
        self.assertLess(
            entry_policy.target_shares["GPU"],
            high_policy.target_shares["GPU"],
        )

    def test_usage_callback_aggregates_provider_metadata(self) -> None:
        tracker = UsageTracker()
        callback = _UsageCallback(tracker, "planner")
        run_id = uuid4()
        callback.on_llm_start({}, ["prompt"], run_id=run_id)
        response = SimpleNamespace(
            llm_output={"model_name": "test-model"},
            generations=[[
                SimpleNamespace(
                    message=SimpleNamespace(
                        usage_metadata={
                            "input_tokens": 100,
                            "output_tokens": 25,
                            "total_tokens": 125,
                        },
                        response_metadata={},
                    )
                )
            ]],
        )
        callback.on_llm_end(response, run_id=run_id)
        summary = tracker.summary()
        self.assertEqual(summary["total_tokens"], 125)
        self.assertEqual(summary["by_agent"]["planner"]["calls"], 1)

    def test_database_prices_skip_currency_llm_when_all_parts_match(self) -> None:
        build = fallback_build(fallback_plan("$1500 gaming"), currency_code="USD")
        candidates = {
            component.category: [{
                "brand": component.brand,
                "model": component.name,
                "price": component.price,
                "price_min": component.price * 0.9,
                "price_max": component.price * 1.1,
            }]
            for component in build.components
        }
        with patch("agent.harness.make_llm", side_effect=AssertionError("LLM called")):
            result = CurrencyChecker().run(
                build,
                "USD",
                "$",
                1.0,
                reference_candidates=candidates,
            )
        self.assertTrue(result.passed)
        self.assertEqual(len(result.component_checks), len(build.components))

    def test_ram_kit_price_is_normalized_to_physical_module_quantity(self) -> None:
        ram = Component(
            category="RAM",
            brand="KingBank",
            name="DDR5 32GB 6000 RGB",
            quantity=2,
            price=372.5,
            specs="2x16GB, DDR5-6000, RGB",
            reason="",
        )
        build = BuildResult(
            build_name="ram kit",
            budget=5000,
            total_price=0,
            target_use_case="办公",
            performance_summary="",
            components=[ram],
            compatibility_summary="",
        )
        candidates = {
            "RAM": [{
                "brand": "KingBank",
                "model": "DDR5 32GB 6000 RGB",
                "specs": "2x16GB, DDR5-6000, RGB",
                "price": 745,
                "price_min": 650,
                "price_max": 850,
            }]
        }

        result = CurrencyChecker().run(
            build,
            "CNY",
            "¥",
            7.25,
            reference_candidates=candidates,
        )

        self.assertTrue(result.passed)
        self.assertEqual(result.verified_total, 745)
        self.assertEqual(result.component_checks[0]["reference_package_count"], 2)

    def test_ram_kit_quantity_one_is_rejected_by_price_and_parts_checks(self) -> None:
        plan = fallback_plan("预算5000元 办公电脑", currency_code="CNY").model_copy(
            update={"budget_tier": "entry", "use_case": "办公"}
        )
        build = BuildResult(
            build_name="bad ram quantity",
            budget=5000,
            total_price=0,
            target_use_case="办公",
            performance_summary="",
            components=[
                Component(
                    category="Motherboard",
                    brand="ASUS",
                    name="PRIME A620M-K",
                    price=760,
                    specs="AM5, DDR5",
                    reason="",
                ),
                Component(
                    category="RAM",
                    brand="KingBank",
                    name="DDR5 32GB 6000 RGB",
                    quantity=1,
                    price=745,
                    specs="2x16GB, DDR5-6000, RGB",
                    reason="",
                ),
            ],
            compatibility_summary="",
        )
        candidates = {
            "Motherboard": [{
                "brand": "ASUS",
                "model": "PRIME A620M-K",
                "price": 760,
                "price_min": 700,
                "price_max": 800,
            }],
            "RAM": [{
                "brand": "KingBank",
                "model": "DDR5 32GB 6000 RGB",
                "specs": "2x16GB, DDR5-6000, RGB",
                "price": 745,
                "price_min": 650,
                "price_max": 850,
            }],
        }

        currency = CurrencyChecker().run(
            build,
            "CNY",
            "¥",
            7.25,
            reference_candidates=candidates,
        )
        parts = PartsChecker().run(plan, build, "预算5000元办公电脑")

        self.assertFalse(currency.passed)
        self.assertTrue(any("数量与包装规格不一致" in w for w in currency.warnings))
        self.assertFalse(parts.passed)
        self.assertTrue(any("quantity=1" in issue for issue in parts.compatibility_issues))
        self.assertTrue(any("办公配置" in gap for gap in parts.requirement_gaps))

    def test_evaluator_json_example_does_not_create_prompt_variables(self) -> None:
        plan = fallback_plan("$1500 gaming")
        build = fallback_build(plan, currency_code="USD")
        captured = {}
        response = json.dumps({
            "passed": True,
            "score": 8,
            "checklist": {
                "cpu_socket": {"pass": True, "note": "ok"},
            },
            "issues": [],
            "fixes": [],
            "final_notes": "ok",
        })

        def respond(prompt):
            captured["text"] = prompt.to_string()
            return response

        fake_llm = RunnableLambda(respond)
        with patch("agent.agents.evaluator.make_llm", return_value=fake_llm):
            result = EvaluatorAgent().run(plan, build, "USD", "$")
        self.assertEqual(result.checklist["cpu_socket"]["note"], "ok")
        self.assertIn('"components"', captured["text"])
        self.assertNotIn("{plan_json}", captured["text"])
        self.assertNotIn("{build_json}", captured["text"])
        self.assertNotIn("{issues}", captured["text"])

    def test_evaluator_trusts_database_price_range_over_round_number_rule(self) -> None:
        plan = fallback_plan("预算30000元 游戏", currency_code="CNY")
        build = BuildResult(
            build_name="database price",
            budget=30000,
            total_price=0,
            target_use_case="游戏",
            performance_summary="",
            components=[component("RAM", price=1000)],
            compatibility_summary="",
        )
        response = json.dumps({
            "passed": True,
            "score": 8,
            "checklist": {
                "price_realism": {"pass": True, "note": "数据库区间已验证"},
            },
            "issues": [],
            "fixes": [],
            "final_notes": "ok",
        })
        fake_llm = RunnableLambda(lambda _: response)
        candidates = {
            "RAM": [{
                "brand": "Test",
                "model": "RAM",
                "price_min": 800,
                "price_max": 1200,
            }]
        }
        with patch("agent.agents.evaluator.make_llm", return_value=fake_llm):
            result = EvaluatorAgent().run(
                plan,
                build,
                "CNY",
                "¥",
                reference_candidates=candidates,
            )
        self.assertFalse(any("疑似估算值" in issue for issue in result.issues))

    def test_currency_checker_json_example_does_not_create_prompt_variables(self) -> None:
        plan = fallback_plan("$1500 gaming")
        build = fallback_build(plan, currency_code="USD")
        captured = {}
        response = json.dumps([
            {
                "category": part.category,
                "name": f"{part.brand} {part.name}",
                "quantity": part.quantity,
                "unit_price": part.price,
                "stated_price": part.line_total,
                "estimated_price": part.line_total,
                "drift_pct": 0,
                "plausible": True,
                "note": "ok",
            }
            for part in build.components
        ])

        def respond(prompt):
            captured["text"] = prompt.to_string()
            return response

        fake_llm = RunnableLambda(respond)
        with patch("agent.harness.make_llm", return_value=fake_llm):
            result = CurrencyChecker().run(build, "USD", "$", 1.0)
        self.assertTrue(result.passed)
        self.assertIn("Ryzen 5 7600", captured["text"])
        self.assertNotIn("{components_json}", captured["text"])

    def test_fallback_boundary_does_not_hide_programming_errors(self) -> None:
        with self.assertRaises(AttributeError):
            run_with_fallback(
                lambda: (_ for _ in ()).throw(AttributeError("bug")),
                lambda _: "fallback",
                "test",
            )

    def test_build_total_is_recomputed_from_components(self) -> None:
        build = BuildResult(
            build_name="test",
            budget=1000,
            total_price=999,
            target_use_case="test",
            performance_summary="",
            components=[component("CPU", 100), component("GPU", 250)],
            compatibility_summary="",
        )
        self.assertEqual(build.total_price, 350)

    def test_component_quantity_multiplies_line_and_build_totals(self) -> None:
        fans = component("Fans", price=12, quantity=6)
        build = BuildResult(
            build_name="fan test",
            budget=1000,
            total_price=0,
            target_use_case="test",
            performance_summary="",
            components=[component("CPU", 100), fans],
            compatibility_summary="",
        )
        self.assertEqual(fans.line_total, 72)
        self.assertEqual(build.total_price, 172)

    def test_old_component_data_defaults_quantity_to_one(self) -> None:
        old_data = {
            "category": "Fans",
            "brand": "Test",
            "name": "Legacy fan",
            "price": 10,
            "specs": "",
            "reason": "",
        }
        fan = Component.model_validate(old_data)
        self.assertEqual(fan.quantity, 1)
        self.assertEqual(fan.line_total, 10)

    def test_budget_parser_ignores_resolution_and_refresh_rate(self) -> None:
        self.assertEqual(extract_budget("1440p 游戏，预算 10000 元，144Hz"), 10000)
        self.assertEqual(extract_budget("$1500 gaming 1440p"), 1500)

    def test_fallback_supports_chinese_and_selected_currency(self) -> None:
        plan = fallback_plan("\u9884\u7b9710000\u5143\uff0c\u6e38\u620f")
        build = fallback_build(plan, currency_code="CNY")
        self.assertEqual(plan.use_case, "\u6e38\u620f")
        self.assertGreater(build.total_price, 9000)
        self.assertLessEqual(build.total_price, plan.budget)

    def test_fallback_default_budget_uses_selected_currency(self) -> None:
        plan = fallback_plan("\u6e38\u620f\u7535\u8111", currency_code="CNY")
        self.assertGreater(plan.budget, 10000)

    def test_unavailable_currency_verification_does_not_pass(self) -> None:
        plan = fallback_plan("$1500 gaming")
        build = fallback_build(plan, currency_code="USD")
        with patch("agent.harness.make_llm", side_effect=RuntimeError("offline")):
            result = CurrencyChecker().run(build, "USD", "$", 1.0)
        self.assertFalse(result.passed)
        self.assertIn("\u4e0d\u53ef\u7528", result.notes)

    def test_budget_refinement_updates_percent_and_explicit_values(self) -> None:
        self.assertEqual(_refined_budget(10000, "\u9884\u7b97\u589e\u52a020%"), 12000)
        self.assertEqual(_refined_budget(10000, "\u9884\u7b97\u6539\u62108000\u5143"), 8000)
        self.assertEqual(_refined_budget(10000, "\u5347\u7ea7\u663e\u5361"), 10000)

    def test_memory_query_is_isolated_by_currency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "builds.db"
            for currency, symbol, rate in (("USD", "$", 1.0), ("CNY", "\u00a5", 7.25)):
                plan = fallback_plan("\u9884\u7b971500\u5143\uff0c\u6e38\u620f 1440p")
                build = fallback_build(plan, currency_code=currency)
                evaluation = EvalResult(passed=True, score=8)
                harness = HarnessResult(
                    overall_passed=True,
                    parts=PartsCheckResult(passed=True, score=8),
                )
                record = make_record(
                    user_input="\u6e38\u620f 1440p",
                    plan=plan,
                    build=build,
                    evaluation=evaluation,
                    harness=harness,
                    currency_code=currency,
                    currency_symbol=symbol,
                    exchange_rate=rate,
                )
                save_record(record, db_path)

            query_plan = fallback_plan("\u9884\u7b971500\u5143\uff0c\u6e38\u620f 1440p")
            results = find_similar_builds(
                "\u6e38\u620f 1440p",
                query_plan,
                currency_code="USD",
                db_path=db_path,
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].currency_code, "USD")


if __name__ == "__main__":
    unittest.main()
