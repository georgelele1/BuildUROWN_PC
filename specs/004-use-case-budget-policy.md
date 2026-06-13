# SPEC-004: Use-Case and Budget-Tier Procurement Policy

## Status

Implemented

## Problem

Fixed component price limits do not generalize across budgets or currencies.
Planning must decide where money creates useful performance, where safety cannot
be reduced, and where the lowest adequate product is preferred.

## Policy Inputs

- User use case and explicit constraints.
- Total budget converted to a comparable budget tier.
- Selected currency exchange rate.
- Product database candidates and compatibility metadata.

## Budget Tiers

- `entry`
- `value`
- `mainstream`
- `high_end`
- `enthusiast`

## Procurement Profiles

- Office with integrated graphics.
- Gaming.
- Content creation.
- AI and machine learning.
- General purpose.

Each profile defines performance, safety, and economy categories plus target and
maximum budget shares.

## Selection Modes

- `performance_value`: spend where marginal performance is useful.
- `safety_value`: satisfy compatibility, quality, and capacity before price.
- `minimum_adequate`: choose the least expensive candidate satisfying constraints.

## Invariants

- Rules use proportions, not fixed component prices.
- Planner priorities are normalized by use case and budget tier.
- Unused budget does not need to be spent.
- Economy categories cannot consume performance budget without an explicit preference.
- Database prices are evidence, not universal pricing rules.
- Strict physical constraints must be proven by product metadata.

## Acceptance Criteria

- **AC-004-01:** Different total budgets produce different budget tiers.
- **AC-004-02:** Office and gaming profiles produce different priorities.
- **AC-004-03:** Candidate ceilings use total-budget percentages.
- **AC-004-04:** Economy categories select the lowest adequate candidates.
- **AC-004-05:** Evaluator flags a component above its profile maximum share.
- **AC-004-06:** Policy classification is currency-independent.

## Test Traceability

| Criterion | Test |
|---|---|
| AC-004-01 through AC-004-04, AC-004-06 | `tests/test_core.py::CoreRegressionTests::test_office_igpu_policy_compresses_low_priority_categories` |
| AC-004-05 | Deterministic evaluator policy checks |
