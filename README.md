# PC Builder AI Agent

An AI-assisted PC configuration system that converts natural-language requirements into a complete hardware build, validates price and compatibility, generates a visual concept, and stores the result for later comparison.

The application is designed for users who know their budget and intended use but may not know which components to choose, whether the parts are compatible, whether the prices are reasonable, or what the finished PC may look like.

## Key Features

- Natural-language requirement and budget parsing
- Scenario-aware budget allocation for gaming, office, creator, and AI/ML builds
- Local SQLite product catalog with CSV import and compatibility filtering
- Structured PC build generation using Pydantic models
- Deterministic and LLM-assisted compatibility evaluation
- Price verification against local catalog ranges and LLM fallback estimates
- RAM kit validation for module count, capacity, price, and DDR generation
- Optional OpenAI image generation and image validation
- Historical build memory, similarity lookup, and configuration refinement
- Product-page crawling and marketplace candidate review workflow
- Token usage and latency tracking
- JSON and CSV export through the Streamlit interface

## Workflow

The main pipeline is implemented with LangGraph:

```text
User requirements
      |
      v
Memory lookup
      |
      v
Planner Agent -> budget and requirement plan
      |
      v
Product Catalog -> compatible local candidates
      |
      v
Builder Agent -> complete component list
      |
      v
Evaluator Agent -> deterministic and LLM audit
      |
      v
Harness -> price, quantity, compatibility, and requirement checks
      |
      v
Visual Agent -> image prompt and optional generated image
      |
      v
Image Check -> dimensions and visual consistency
      |
      v
Usage Summary -> token and latency metrics
      |
      v
Persistence -> SQLite build record and JSON export
```

The workflow state is defined in `agent/workflow.py` and passes typed objects such as `PlanResult`, `BuildResult`, `EvalResult`, and `HarnessResult` between nodes.

## Project Layout

```text
pc-builder/
|-- main.py                         # Streamlit application
|-- requirements.txt                # Python dependencies
|-- .env.example                    # Environment variable template
|-- agent/
|   |-- workflow.py                 # LangGraph workflow and state
|   |-- models.py                   # Shared Pydantic data models
|   |-- chains.py                   # LLM setup, JSON parsing, and fallbacks
|   |-- budget_policy.py            # Scenario and budget-tier policies
|   |-- product_catalog.py          # SQLite catalog and candidate search
|   |-- harness.py                  # Price, part, RAM, and image validation
|   |-- memory.py                   # Build persistence and similarity lookup
|   |-- refine.py                   # Natural-language build refinement
|   |-- usage.py                    # Token and latency tracking
|   |-- agents/
|   |   |-- planner.py              # Requirement planning
|   |   |-- builder.py              # Hardware build generation
|   |   |-- evaluator.py            # Build auditing
|   |   |-- image_prompt.py         # Visual prompt generation
|   |   |-- image_generator.py      # OpenAI image API integration
|   |   `-- visual.py               # Combined visual pipeline
|   `-- ingestion/
|       |-- models.py               # Crawl and marketplace data models
|       |-- fetcher.py              # HTTP fetching, robots, and rate limits
|       |-- adapters.py             # JSON-LD and vendor page parsers
|       |-- crawler.py              # Catalog crawl orchestration
|       |-- matcher.py              # Official/marketplace product matching
|       `-- repository.py           # Ingestion database operations
|-- scripts/
|   |-- update_catalog.py           # Crawl configured product pages
|   `-- manage_marketplace.py       # Import, match, review, and apply prices
|-- data/
|   |-- crawl_sources.json          # Active crawler source manifest
|   |-- crawl_sources.example.json  # Crawler configuration example
|   |-- official_products.example.json
|   |-- marketplace_candidates.example.json
|   |-- products.db                 # Generated product catalog
|   `-- builds.db                   # Generated build history
|-- tests/
|   `-- test_core.py                # Core regression tests
`-- outputs/                        # Generated images and exports
```

## Core Modules

### `PCBuilderWorkflow`

`agent.workflow.PCBuilderWorkflow` is the main application service. Its `run()` method executes the complete workflow and supports an `on_step` callback for Streamlit progress updates.

### Agents

- `PlannerAgent` converts the user request into budget, use case, priorities, constraints, resolution, and form-factor targets.
- `PCBuildAgent` selects and prices components using the plan, catalog candidates, memory context, and budget policy.
- `EvaluatorAgent` checks completeness, budget limits, database price evidence, compatibility, and use-case suitability.
- `VisualAgent` creates the image prompt and optionally calls the OpenAI image API.
- `RefineAgent` applies natural-language changes to an existing plan and build without rerunning every workflow stage.

### Product Catalog

`ProductCatalog` imports compatible CSV datasets into SQLite and retrieves candidates by:

- component category
- category budget ceiling
- CPU and motherboard socket
- motherboard and RAM DDR generation
- case/form-factor constraints
- office integrated-graphics policy
- price and value-selection mode

### Validation Harness

`agent/harness.py` contains three checkers:

| Checker | Responsibility |
|---|---|
| `CurrencyChecker` | Verifies catalog or estimated prices, quantity, line totals, and verification coverage |
| `PartsChecker` | Checks required categories, budget, compatibility, requirements, and RAM layout |
| `ImageChecker` | Checks image file properties and optionally evaluates visual consistency |

RAM is represented by physical modules. For example, `2x16GB` must use:

```json
{
  "category": "RAM",
  "quantity": 2,
  "price": 372.5,
  "specs": "2x16GB DDR5-6000"
}
```

The line total is therefore `2 x 372.5 = 745`. The harness rejects configurations that describe two modules but use `quantity=1`, or that apply a kit price to every module.

## Requirements

- Python 3.10 or newer
- An OpenAI API key for normal LLM execution
- Network access for OpenAI calls, image generation, and catalog crawling

The system includes fallback planning and build generation, but full evaluation and live estimation require an API key.

## Installation

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=your_openai_api_key
PC_BUILDER_MODEL=gpt-4o-mini
OPENAI_IMAGE_MODEL=gpt-image-2
```

## Run the Application

```powershell
streamlit run main.py
```

Open `http://localhost:8501` if the browser does not open automatically.

Example requests:

```text
Budget 10000 CNY gaming PC for 1440p, black case, quiet cooling
5000 CNY office PC, integrated graphics, no RGB, compact case
Video editing workstation with 64GB RAM and strong upgrade path
CUDA workstation with the largest practical GPU memory under $4000
```

Image generation can be disabled in the UI to avoid image API usage.

## Data Storage

### Product database

`data/products.db` stores the searchable product catalog. The ingestion subsystem may also add:

- official product records
- marketplace candidates
- product mappings
- price observations and history
- crawl sources, pages, and run summaries

### Build database

`data/builds.db` stores:

- original user input
- plan and selected components
- evaluation and harness results
- currency and budget metadata
- image metadata
- usage metrics
- complete serialized build records

Both databases are runtime data and should be backed up before a large catalog update.

## Catalog Update

Add exact product pages to `data/crawl_sources.json`. Supported adapters currently include:

- `jsonld`: pages containing Schema.org `Product` JSON-LD
- `lianli`: supported LIAN LI product pages

Test the configuration without promoting observations:

```powershell
python scripts/update_catalog.py --dry-run
```

Run the update:

```powershell
python scripts/update_catalog.py --delay 1.5 --timeout 30
```

Do not use search-result pages as exact product pages. Marketplace prices should follow the reviewed candidate workflow below.

## Marketplace Price Workflow

Import official products and marketplace candidates:

```powershell
python scripts/manage_marketplace.py import-official data/official_products.json
python scripts/manage_marketplace.py import-candidates data/marketplace_candidates.json
```

Match candidates and export the review queue:

```powershell
python scripts/manage_marketplace.py match --platform jd
python scripts/manage_marketplace.py review-list --limit 100 --output outputs/review.json
```

Approve or reject an individual mapping:

```powershell
python scripts/manage_marketplace.py approve PRODUCT_ID jd SKU
python scripts/manage_marketplace.py reject PRODUCT_ID jd SKU
```

Apply confirmed prices to the product catalog:

```powershell
python scripts/manage_marketplace.py apply-prices
```

The matcher considers brand, model, category, size, version, color, and package quantity to reduce incorrect product-price associations.

## Testing

Run all regression tests:

```powershell
python -m unittest discover -s tests -v
```

Run a syntax check:

```powershell
python -m compileall -q agent scripts tests main.py
```

The tests cover workflow execution, fallback behavior, catalog filtering, ingestion, marketplace matching, persistence, token tracking, budget parsing, pricing checks, and RAM kit validation.

## Generated Files

The following are generated at runtime and are ignored by Git:

- `.env`
- `.venv/`
- `data/products.db`
- `outputs/`
- Python cache files

Keep API keys out of source control and back up local databases before destructive or large-scale updates.
