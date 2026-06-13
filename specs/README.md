# Project Specifications

This directory is the source of truth for intended behavior.

Each feature specification should define:

1. The problem and scope.
2. Inputs, outputs, and invariants.
3. Acceptance criteria with stable IDs.
4. The tests that verify each criterion.
5. Explicitly excluded behavior.

## Workflow

1. Write or update a specification before changing behavior.
2. Add tests for its acceptance criteria.
3. Implement the smallest change that satisfies the tests.
4. Run `python -m unittest discover -s tests -v`.
5. Update the traceability table when behavior changes.

## Specifications

| ID | Feature | Status |
|---|---|---|
| [SPEC-001](001-unified-agent-workflow.md) | Unified agent workflow | Implemented |
| [SPEC-002](002-build-data-integrity.md) | Build data and pricing integrity | Implemented |
| [SPEC-003](003-product-catalog-and-observability.md) | Product catalog and LLM observability | Implemented |
| [SPEC-004](004-use-case-budget-policy.md) | Use-case budget and value policy | Implemented |

Use [_template.md](_template.md) when defining a new feature.
