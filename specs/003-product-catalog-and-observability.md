# SPEC-003: Product Catalog and LLM Observability

## Status

Implemented

## Problem

The Builder previously selected products from model knowledge without a bounded
product source, and the application did not report how many tokens each agent
consumed.

## Scope

- Import the existing product CSV datasets into a normalized SQLite catalog.
- Search the catalog after planning and before building.
- Give the Builder a compact, budget-filtered candidate set.
- Validate prices from the database without an LLM when every selected product
  matches a candidate.
- Track input tokens, output tokens, total tokens, call count, and latency.
- Persist usage metrics in exported build records.

## Invariants

- Historical builds remain in `builds.db`; products remain in `products.db`.
- CSV files are import sources, not the runtime query interface.
- Product search returns no more than three candidates per category.
- Product prices are stored in CNY and converted for the selected display currency.
- The Builder must prioritize exact catalog model names.
- Missing catalog categories may use the existing model fallback.
- Database-verified prices must not be rejected only because they are round numbers.
- A strict full-tower requirement must exclude mid-tower cases from candidates.
- Token accounting must not change agent output.

## Acceptance Criteria

- **AC-003-01:** Product CSV data is imported into an indexed SQLite database.
- **AC-003-02:** Candidate search filters products using category budget ceilings.
- **AC-003-03:** The workflow exposes candidate count and category coverage.
- **AC-003-04:** Exact database matches allow currency validation without an LLM.
- **AC-003-05:** Token metadata is aggregated by agent and for the complete run.
- **AC-003-06:** Usage metrics are included in persisted build JSON.
- **AC-003-07:** Round prices inside the product database range are treated as verified.
- **AC-003-08:** A full-tower requirement does not return a mid-tower candidate.

## Test Traceability

| Criterion | Test |
|---|---|
| AC-003-01, AC-003-02 | `tests/test_core.py::CoreRegressionTests::test_product_catalog_imports_and_filters_by_budget` |
| AC-003-03 | `tests/test_core.py::CoreRegressionTests::test_agent_workflow_processes_complete_result_in_one_run` |
| AC-003-04 | `tests/test_core.py::CoreRegressionTests::test_database_prices_skip_currency_llm_when_all_parts_match` |
| AC-003-05 | `tests/test_core.py::CoreRegressionTests::test_usage_callback_aggregates_provider_metadata` |
| AC-003-06 | Covered by the `BuildRecord` model and workflow persistence path |
| AC-003-07 | `tests/test_core.py::CoreRegressionTests::test_evaluator_trusts_database_price_range_over_round_number_rule` |
| AC-003-08 | `tests/test_core.py::CoreRegressionTests::test_product_catalog_imports_and_filters_by_budget` |

## Out of Scope

- Live JD or Taobao price APIs.
- Automated web scraping.
- Product benchmark ranking.
- Vector search over product reviews.
