# SPEC-002: Build Data and Pricing Integrity

## Status

Implemented

## Problem

LLM-generated totals can be incorrect, especially for components such as fans
where one component line represents multiple physical units.

## Scope

Component quantities and build totals are enforced by Pydantic models rather
than trusted from LLM output.

## Invariants

- Every component quantity is an integer greater than or equal to one.
- `line_total` always equals unit price multiplied by quantity.
- `BuildResult.total_price` always equals the sum of component line totals.
- Legacy component data without quantity defaults to one.

## Acceptance Criteria

- **AC-002-01:** Six fans at 12 currency units each have a line total of 72.
- **AC-002-02:** Build totals include component quantities.
- **AC-002-03:** An LLM-provided total is replaced by the calculated total.
- **AC-002-04:** Legacy component JSON without quantity remains valid.

## Test Traceability

| Criterion | Test |
|---|---|
| AC-002-01, AC-002-02 | `tests/test_core.py::CoreRegressionTests::test_component_quantity_multiplies_line_and_build_totals` |
| AC-002-03 | `tests/test_core.py::CoreRegressionTests::test_build_total_is_recomputed_from_components` |
| AC-002-04 | `tests/test_core.py::CoreRegressionTests::test_old_component_data_defaults_quantity_to_one` |

## Out of Scope

- Live retailer inventory.
- Taxes and shipping.
- Pack pricing where one SKU contains multiple physical units.
