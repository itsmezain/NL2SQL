"""
rag_pipeline/generator.py
--------------------------
RAG-Augmented Text-to-SQL Generator.

Mirrors the full pipeline: P1 → P2 → P3.1 → P3.2 → P3.3 → P4
in the synopsis Level-2 DFD.

Wraps PremSQL's Text2SQLGeneratorOllama with:
  1. FAISS-based schema + few-shot retrieval  (RAG)
  2. RAG-augmented prompt construction
  3. SQL syntax validation
  4. Execution-guided self-correction (already in PremSQL)

Usage:
    from rag_pipeline import RAGText2SQLGenerator

    gen = RAGText2SQLGenerator(
        model_name="deepseek-coder:6.7b",
        faiss_index_dir="./faiss_index",
        db_path="./my_database.sqlite",
    )
    result = gen.generate("Show me all customers from Paris")
    print(result.sql)
    print(result.query_result)
"""

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from .store import FAISSVectorStore
from .retriever import SchemaRAGRetriever
from .prompt import RAGPromptBuilder


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Complete output from one RAG-augmented generation call."""
    question: str
    sql: str                                        # final SQL (after validation/correction)
    raw_sql: str                                    # SQL as first output by the LLM
    prompt: str                                     # full prompt sent to the LLM
    query_result: Optional[List[Any]] = None        # rows returned from execution
    error: Optional[str] = None                     # execution error if any
    self_corrected: bool = False                    # was self-correction applied?
    correction_attempts: int = 0
    latency_seconds: float = 0.0
    few_shot_count: int = 0
    schema_chunks_count: int = 0


# ---------------------------------------------------------------------------
# Ollama client (lightweight, no extra dependency beyond `requests`)
# ---------------------------------------------------------------------------

class _OllamaClient:
    """Minimal Ollama HTTP client. Requires `requests`."""

    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        try:
            import requests
            self._requests = requests
        except ImportError:
            raise ImportError("requests is required: pip install requests")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Send a prompt to Ollama and return the generated text."""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "stop": ["\n\n\n", "-- Question", "# Question"],
            },
        }
        try:
            resp = self._requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=600,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception as e:
            raise RuntimeError(f"Ollama request failed: {e}")


# ---------------------------------------------------------------------------
# SQL Validator (P3.3 in the synopsis)
# ---------------------------------------------------------------------------

class _SQLValidator:
    """
    Lightweight SQL syntax validator.
    Uses sqlite3 to dry-run parse the query without executing it.
    """

    @staticmethod
    def is_valid(sql: str) -> bool:
        """Check if SQL is syntactically valid using sqlite3 parser."""
        try:
            conn = sqlite3.connect(":memory:")
            conn.execute(f"EXPLAIN {sql}")
            conn.close()
            return True
        except sqlite3.Error:
            return False

    @staticmethod
    def clean(sql: str) -> str:
        """Strip markdown fences and extra whitespace from LLM output."""
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"```\s*", "", sql)
        sql = sql.strip().rstrip(";").strip()
        # Take only the first statement if the LLM outputs multiple
        if ";" in sql:
            sql = sql.split(";")[0].strip()
        return sql


# ---------------------------------------------------------------------------
# Main RAG Generator
# ---------------------------------------------------------------------------

class RAGText2SQLGenerator:
    """
    End-to-end RAG-augmented NL-to-SQL generator.

    Pipeline (matches synopsis architecture):
      NL Query
        → SchemaRAGRetriever (FAISS few-shot + schema retrieval)
        → RAGPromptBuilder   (construct enriched prompt)
        → Ollama LLM         (CodeLLaMA / deepseek-coder via Ollama)
        → SQLValidator       (syntax check + self-correction)
        → SQL Execution      (SQLAlchemy / sqlite3)
        → Result
    """

    def __init__(
        self,
        model_name: str = "deepseek-coder:6.7b",
        faiss_index_dir: Optional[str] = None,
        store: Optional[FAISSVectorStore] = None,
        db_path: Optional[str] = None,
        db_uri: Optional[str] = None,
        db_id: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434",
        top_k_examples: int = 3,
        top_k_schema: int = 5,
        max_correction_attempts: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        """
        Args:
            model_name             : Ollama model tag (e.g. "deepseek-coder:6.7b")
            faiss_index_dir        : path to saved FAISSVectorStore directory
            store                  : pre-loaded FAISSVectorStore (alternative to dir)
            db_path                : path to the target SQLite database
            db_uri                 : SQLAlchemy URI (alternative to db_path)
            db_id                  : logical name of the database
            ollama_base_url        : Ollama server URL
            top_k_examples         : few-shot examples to retrieve
            top_k_schema           : schema chunks to retrieve
            max_correction_attempts: max self-correction retries on invalid SQL
            temperature            : LLM sampling temperature
            max_tokens             : max tokens for SQL generation
        """
        self.db_path = db_path
        self.db_uri = db_uri
        self.db_id = db_id or (os.path.splitext(os.path.basename(db_path))[0] if db_path else "db")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_correction_attempts = max_correction_attempts

        # Load FAISS store
        if store:
            self._store = store
        elif faiss_index_dir:
            self._store = FAISSVectorStore.load(faiss_index_dir)
        else:
            print("[RAGText2SQLGenerator] Warning: no FAISS index provided. "
                  "Running without RAG retrieval (schema-only mode).")
            self._store = None

        # Retriever
        self._retriever = SchemaRAGRetriever(
            store=self._store,
            top_k_examples=top_k_examples,
            top_k_schema=top_k_schema,
        ) if self._store else None

        # Prompt builder
        self._prompt_builder = RAGPromptBuilder(
            include_full_schema=True,
            include_relevant_chunks=(self._store is not None),
            include_few_shot=(self._store is not None),
        )

        # Ollama client
        self._llm = _OllamaClient(
            model_name=model_name,
            base_url=ollama_base_url,
        )

        # SQL validator
        self._validator = _SQLValidator()

        print(f"[RAGText2SQLGenerator] Ready.")
        print(f"  Model   : {model_name}")
        print(f"  DB      : {db_path or db_uri or 'none'}")
        print(f"  RAG     : {'enabled' if self._store else 'disabled'}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, question: str) -> GenerationResult:
        """
        Generate SQL for a natural language question.

        Args:
            question : user's natural language query
        Returns:
            GenerationResult with SQL, query result, and metadata
        """
        t_start = time.time()

        # Step 1: RAG retrieval (P2 Schema Linking in DFD)
        if self._retriever:
            retrieval = self._retriever.retrieve(
                query=question,
                db_id=self.db_id,
                db_path=self.db_path,
                db_uri=self.db_uri,
            )
        else:
            # No RAG: still extract full schema
            from .retriever import RetrievalResult, extract_full_schema_from_sqlite, extract_full_schema_from_uri
            retrieval = RetrievalResult(query=question, db_id=self.db_id)
            if self.db_path:
                retrieval.full_schema_ddl = extract_full_schema_from_sqlite(self.db_path)
            elif self.db_uri:
                retrieval.full_schema_ddl = extract_full_schema_from_uri(self.db_uri)

        # Step 2: Build RAG-augmented prompt (P3.1 Prompt Builder in DFD)
        prompt = self._prompt_builder.build(retrieval)

        # Step 3: LLM inference (P3.2 LLM Inference in DFD)
        raw_output = self._llm.generate(
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        sql = self._validator.clean(raw_output)
        raw_sql = sql

        # Step 4: Validate + self-correct (P3.3 SQL Validator in DFD)
        sql, corrected, attempts = self._validate_and_correct(
            sql=sql,
            prompt=prompt,
            question=question,
        )

        # Step 5: Execute SQL (P4 in DFD)
        query_result, exec_error = self._execute_sql(sql)

        result = GenerationResult(
            question=question,
            sql=sql,
            raw_sql=raw_sql,
            prompt=prompt,
            query_result=query_result,
            error=exec_error,
            self_corrected=corrected,
            correction_attempts=attempts,
            latency_seconds=round(time.time() - t_start, 2),
            few_shot_count=len(retrieval.few_shot_examples),
            schema_chunks_count=len(retrieval.relevant_schema_chunks),
        )
        return result

    def generate_batch(self, questions: List[str]) -> List[GenerationResult]:
        """Generate SQL for a list of questions."""
        results = []
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q[:60]}...")
            results.append(self.generate(q))
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_and_correct(
        self,
        sql: str,
        prompt: str,
        question: str,
    ):
        """
        Attempt to self-correct invalid SQL by re-prompting the LLM
        with the error message appended.

        Returns: (final_sql, was_corrected, num_attempts)
        """
        if self._validator.is_valid(sql):
            return sql, False, 0

        corrected = False
        attempts = 0
        current_sql = sql

        for attempt in range(self.max_correction_attempts):
            attempts += 1
            # Try executing to get the real error message
            _, error = self._execute_sql(current_sql)
            error_msg = error or "Invalid SQL syntax"

            correction_prompt = (
                f"{prompt}\n\n"
                f"# Generated SQL (contains errors):\n{current_sql}\n\n"
                f"# Error:\n{error_msg}\n\n"
                f"# Corrected SQL (fix the error above, output ONLY the SQL):"
            )
            raw_output = self._llm.generate(
                prompt=correction_prompt,
                temperature=0.0,   # deterministic for correction
                max_tokens=self.max_tokens,
            )
            new_sql = self._validator.clean(raw_output)
            if self._validator.is_valid(new_sql):
                current_sql = new_sql
                corrected = True
                break
            current_sql = new_sql  # continue trying even if still invalid

        return current_sql, corrected, attempts

    def _execute_sql(self, sql: str):
        """
        Execute the SQL against the target database.
        Returns (rows, error_message).
        """
        if not sql:
            return None, "Empty SQL"

        try:
            if self.db_path:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute(sql)
                rows = cursor.fetchmany(100)   # limit to 100 rows
                conn.close()
                return rows, None

            elif self.db_uri:
                from sqlalchemy import create_engine, text
                engine = create_engine(self.db_uri)
                with engine.connect() as conn:
                    result = conn.execute(text(sql))
                    rows = result.fetchmany(100)
                    return [tuple(r) for r in rows], None

            else:
                return None, "No database configured"

        except Exception as e:
            return None, str(e)

