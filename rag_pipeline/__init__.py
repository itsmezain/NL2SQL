"""
rag_pipeline
============
FAISS-based RAG Pipeline + CoT-augmented Agent for PremSQL.

Public API
----------
RAGAgent              — drop-in for BaseLineAgent with CoT+RAG on /query
FAISSVectorStore      — dual FAISS index (NL-SQL pairs + schema chunks)
SchemaRAGRetriever    — semantic retrieval from the FAISS store
RAGPromptBuilder      — builds RAG-augmented prompts
RAGText2SQLGenerator  — standalone RAG generator (without PremSQL agent)
build_index_from_*    — one-time index builders for Spider / BIRD / custom data

Quick start
-----------
# Step 1: build the FAISS index once
from rag_pipeline import build_index_from_custom
build_index_from_custom(pairs, schema_chunks, "./faiss_index")

# Step 2: use the agent (in start_agent.py)
from rag_pipeline import RAGAgent
agent = RAGAgent(
    session_name="demo",
    db_connection_uri="sqlite:///my.db",
    faiss_index_dir="./faiss_index",
    ollama_model="deepseek-coder:6.7b",
    analyser_model=...,
    plot_tool=...,
)
response = agent("/query How many students are in each department?")
response.show_dataframe()
"""

from .store import FAISSVectorStore
from .retriever import SchemaRAGRetriever, RetrievalResult, FewShotExample, SchemaChunk
from .prompt import RAGPromptBuilder, build_rag_prompt
from .generator import RAGText2SQLGenerator, GenerationResult
from .indexer import (
    build_index_from_spider,
    build_index_from_bird,
    build_index_from_both,
    build_index_from_custom,
)
from .agent import RAGAgent, RAGQueryResponse

__all__ = [
    # Agent (main entry point for start_agent.py)
    "RAGAgent",
    "RAGQueryResponse",
    # Store
    "FAISSVectorStore",
    # Retriever
    "SchemaRAGRetriever",
    "RetrievalResult",
    "FewShotExample",
    "SchemaChunk",
    # Prompt
    "RAGPromptBuilder",
    "build_rag_prompt",
    # Generator (standalone)
    "RAGText2SQLGenerator",
    "GenerationResult",
    # Indexers
    "build_index_from_spider",
    "build_index_from_bird",
    "build_index_from_both",
    "build_index_from_custom",
]