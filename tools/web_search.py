"""
Tool: web_search
Searches online for real PC component prices and availability.
Used by Agent 1 when the local product database is empty.

Important:
- Every product should include product_url.
- Agent 2 will use product_url to fetch the correct product image via og:image.
"""

import json
import logging
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

logger = logging.getLogger("tools.web_search")


def _clean_json(raw: str) -> str:
    clean = raw.strip()

    if clean.startswith("```"):
        parts = clean.split("```")
        if len(parts) >= 2:
            clean = parts[1]
        clean = clean.strip()
        if clean.startswith("json"):
            clean = clean[4:].strip()

    return clean.strip()


def search_pc_components(
    user_input: str,
    intent: dict,
    categories: list[str],
    n: int = 3,
) -> dict:
    """
    Search online for real PC components matching the user's budget and use case.

    Returns:
        {
          "CPU": [...],
          "GPU": [...],
          ...
        }

    Each product must include:
        id, brand, name, price, specs, recommended, score, product_url
    """

    budget = intent.get("budget", 1500)
    use_cases = ", ".join(intent.get("use_cases", ["General"]))
    tier = intent.get("tier", "Mid-range")

    logger.info(f"Searching online for ${budget} {use_cases} PC components")

    search_prompt = f"""
Search for current PC component prices and recommendations for this build.

User request: {user_input}
Budget: ${budget:,} USD
Use cases: {use_cases}
Tier: {tier}
Categories needed: {', '.join(categories)}

Find exactly {n} real product options per category.

VERY IMPORTANT:
Every product MUST include a real product_url.
Prefer official manufacturer pages when possible.
Otherwise use Newegg, Amazon, Micro Center, Best Buy, B&H, or PCPartPicker product pages.

Return ONLY valid JSON.
Do not include markdown.
Do not include explanations.

Required JSON format:
{{
  "components": {{
    "CPU": [
      {{
        "id": "cpu_1",
        "brand": "AMD",
        "name": "Ryzen 5 7600X",
        "price": 199,
        "specs": "6C/12T, AM5, 105W",
        "recommended": true,
        "score": 8.5,
        "product_url": "https://www.amd.com/...",
        "socket": "AM5",
        "tdp": 105
      }}
    ],
    "GPU": [],
    "Motherboard": [],
    "RAM": [],
    "Storage": [],
    "PSU": [],
    "Case": [],
    "Cooling": [],
    "Fans": []
  }},
  "source": "web_search",
  "price_date": "2026"
}}

Rules:
- Use real existing products.
- Do not invent product URLs.
- product_url must be a real URL string.
- Recommended picks total should be close to ${budget:,}.
- For Motherboard include socket, ram_type, form_factor.
- For RAM include ram_type.
- For PSU include wattage.
- For GPU include tdp and length_mm if known.
- For Cooling include tdp and height_mm if known.
- For Case include max_gpu_length_mm, max_cooler_height_mm, form_factors_supported if known.
"""

    try:
        llm = ChatOpenAI(
            model=os.getenv("PC_BUILDER_MODEL", "gpt-5.5"),
            api_key=os.getenv("OPENAI_API_KEY"),
            max_tokens=5000,
            temperature=0,
            timeout=120,
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a PC hardware expert. "
                "Return only valid JSON. "
                "Every product must include a real product_url."
            ),
            ("human", "{input}"),
        ])

        chain = prompt | llm
        response = chain.invoke({"input": search_prompt})

        clean = _clean_json(response.content)
        result = json.loads(clean)

        components = result.get("components", {})
        if not components:
            logger.warning("Web search returned empty components")
            return {}

        # Defensive cleanup
        for cat, products in components.items():
            if not isinstance(products, list):
                components[cat] = []
                continue

            for i, p in enumerate(products):
                if "id" not in p or not p["id"]:
                    p["id"] = f"{cat.lower()}_{i + 1}"

                p.setdefault("brand", "")
                p.setdefault("name", "")
                p.setdefault("price", 0)
                p.setdefault("specs", "")
                p.setdefault("recommended", i == 0)
                p.setdefault("score", 7.0)
                p.setdefault("product_url", "")

        logger.info(f"Web search returned {sum(len(v) for v in components.values())} products")
        return components

    except json.JSONDecodeError as e:
        logger.error(f"Web search JSON parse failed: {e}")
        return {}
    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return {}


def search_single_category(
    category: str,
    budget_share: int,
    use_cases: list[str],
    n: int = 3,
) -> list[dict]:
    """
    Search online for a single component category.
    """

    use_cases_str = ", ".join(use_cases)

    prompt_text = f"""
Search for current {category} options for a PC build.

Budget for this component: up to ${budget_share} USD
Use cases: {use_cases_str}

Find exactly {n} real product options.

VERY IMPORTANT:
Each product MUST include a real product_url.
Prefer official manufacturer pages, Newegg, Amazon, Micro Center, Best Buy, B&H, or PCPartPicker.

Return ONLY a valid JSON array:
[
  {{
    "id": "{category.lower()}_1",
    "brand": "string",
    "name": "string",
    "price": number,
    "specs": "short specs",
    "recommended": true,
    "score": 8.0,
    "product_url": "https://real-product-page-url"
  }}
]
"""

    try:
        llm = ChatOpenAI(
            model=os.getenv("PC_BUILDER_MODEL", "gpt-5.5"),
            api_key=os.getenv("OPENAI_API_KEY"),
            max_tokens=1200,
            temperature=0,
            timeout=60,
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a PC hardware expert. "
                "Return only valid JSON. "
                "Every product must include product_url."
            ),
            ("human", "{input}"),
        ])

        chain = prompt | llm
        response = chain.invoke({"input": prompt_text})

        clean = _clean_json(response.content)
        result = json.loads(clean)

        if not isinstance(result, list):
            return []

        for i, p in enumerate(result):
            p.setdefault("id", f"{category.lower()}_{i + 1}")
            p.setdefault("brand", "")
            p.setdefault("name", "")
            p.setdefault("price", 0)
            p.setdefault("specs", "")
            p.setdefault("recommended", i == 0)
            p.setdefault("score", 7.0)
            p.setdefault("product_url", "")

        return result

    except Exception as e:
        logger.error(f"Single category search failed for {category}: {e}")
        return []