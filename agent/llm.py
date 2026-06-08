"""
LLM — LangChain ChatOpenAI model singleton (GPT-5.5).

Single place to configure the model, temperature, and timeout.
All agents import `llm` and `streaming_llm` from here.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# Standard model — used by all JSON-output chains
llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=os.getenv("OPENAI_API_KEY"),
    max_tokens=4096,
    temperature=0,          # deterministic for structured outputs
    timeout=90,
    max_retries=2,
)

# Streaming model — used by the report agent (Agent 3)
streaming_llm = ChatOpenAI(
    model="gpt-5.5",
    api_key=os.getenv("OPENAI_API_KEY"),
    max_tokens=3000,
    temperature=0.2,        # slight creativity for the narrative report
    timeout=120,
    max_retries=2,
    streaming=True,
)