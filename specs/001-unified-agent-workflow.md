# SPEC-001: Unified Agent Workflow

## Status

Implemented

## Problem

The application previously relied on UI-controlled Python sequencing and required
separate actions for image prompt creation and image generation. A user should
provide configuration once and receive one complete processed result.

## Scope

LangGraph owns the workflow sequence and state transfer:

```text
Memory -> Planner -> Product Search -> Builder -> Evaluator -> Harness
       -> Visual -> Image Check -> Usage Summary -> Persist
```

`VisualAgent` owns both prompt generation and optional image generation.

## Inputs

The workflow requires:

- User PC requirements.
- Currency code, symbol, and exchange rate.
- Visual style, color theme, and additional visual features.
- Image generation enabled/disabled.
- Image model, size, and quality.
- Persistence paths and persistence enabled/disabled.

## Outputs

The final workflow state contains:

- Structured plan.
- PC build.
- Evaluation.
- Harness result.
- Image prompt.
- Optional generated image path.
- Optional persisted build record and JSON path.

## Invariants

- The builder receives the planner output.
- The evaluator receives the same plan and build returned by earlier nodes.
- The visual prompt is generated exactly once per workflow run.
- Image generation only runs when `generate_image` is true.
- Persistence runs after all validation and visual processing.
- Disabling image generation must not prevent JSON persistence.

## Acceptance Criteria

- **AC-001-01:** One workflow invocation executes all eight graph nodes in order.
- **AC-001-02:** The final result contains plan, build, evaluation, harness, and image prompt.
- **AC-001-03:** User-selected model, size, and quality are passed to image generation.
- **AC-001-04:** When image generation is disabled, a prompt is still returned and image path is empty.
- **AC-001-05:** A graph node with no state update does not terminate the workflow.
- **AC-001-06:** The UI exposes all visual options before the workflow starts.

## Test Traceability

| Criterion | Test |
|---|---|
| AC-001-01, AC-001-02, AC-001-04, AC-001-05 | `tests/test_core.py::CoreRegressionTests::test_agent_workflow_processes_complete_result_in_one_run` |
| AC-001-03 | `tests/test_core.py::CoreRegressionTests::test_visual_agent_integrates_prompt_and_image_generation` |
| AC-001-06 | Manual Streamlit startup and UI inspection |

## Out of Scope

- Parallel graph execution.
- Human approval between individual graph nodes.
- Automatic workflow resumption after process termination.
- Provider-independent image generation.
