"""
cot_pipeline/generator.py
--------------------------
CoT-Augmented Text-to-SQL Generator.

Combines:
  - Chain-of-Thought reasoning (CoTReasoner)
  - Optional FAISS RAG retrieval (from rag_pipeline)
  - SQL validation + self-correction
  - SQL execution via sqlite3 / SQLAlchemy

This is the single entry point you call in your project.
It's also compatible with PremSQL's existing executor interface.

Usage:
    from cot_pipeline import CoTText2SQLGenerator

    gen = CoTText2SQLGenerator(
        model_name="deepseek-coder:6.7b",
        db_path="./university.sqlite",
        strategy="auto",               # zero_shot | few_shot | structured | self_consistent | auto
        faiss_index_dir="./faiss_index",  # optional: plug in the RAG pipeline
    )
    result = gen.generate("Find the student with the highest GPA in each department")
    print(result.reasoning_trace)
    print(result.final_sql)
    print(result.query_result)
"""

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Optional, List, Any, Literal

from .reasoner import CoTReasoner, CoTResult
from .prompts import format_few_shot_cot_examples


# ---------------------------------------------------------------------------
# Ollama client (same thin wrapper as in rag_pipeline)
# ---------------------------------------------------------------------------

class _OllamaClient:
    def __init__(self, model_name: str, base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        import requests
        self._requests = requests

    def generate(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "stop": ["\n\n\n", "# Question", "Example 1:"],
            },
        }
        resp = self._requests.post(
            f"{self.base_url}/api/generate", json=payload, timeout=600
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


# ---------------------------------------------------------------------------
# Schema extractor
# ---------------------------------------------------------------------------

def _get_schema_ddl(db_path: Optional[str] = None, db_uri: Optional[str] = None) -> str:
    if db_path and os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            cur = conn.cursor()
            cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")
            ddls = [r[0].strip() for r in cur.fetchall() if r[0]]
            conn.close()
            return "\n\n".join(ddls)
        except Exception as e:
            print(f"[CoT] Schema extraction error: {e}")
    elif db_uri:
        try:
            from sqlalchemy import create_engine, inspect
            engine = create_engine(db_uri)
            inspector = inspect(engine)
            ddls = []
            for table in inspector.get_table_names():
                cols = inspector.get_columns(table)
                col_defs = ", ".join(f"{c['name']} {c['type']}" for c in cols)
                ddls.append(f"CREATE TABLE {table} ({col_defs});")
            return "\n\n".join(ddls)
        except Exception as e:
            print(f"[CoT] Schema extraction error (URI): {e}")
    return ""


# ---------------------------------------------------------------------------
# SQL Validator
# ---------------------------------------------------------------------------

def _clean_sql(text: str) -> str:
    text = re.sub(r"```sql\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*", "", text)
    text = text.strip().rstrip(";").strip()
    if ";" in text:
        text = text.split(";")[0].strip()
    return text


def _is_valid_sql(sql: str) -> bool:
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute(f"EXPLAIN {sql}")
        conn.close()
        return True
    except sqlite3.Error:
        return False


# ---------------------------------------------------------------------------
# Final result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CoTGenerationResult:
    """Full result from CoTText2SQLGenerator.generate()."""
    question: str
    strategy_used: str
    final_sql: str
    reasoning_trace: str
    query_result: Optional[List[Any]] = None
    error: Optional[str] = None
    self_corrected: bool = False
    correction_attempts: int = 0
    latency_seconds: float = 0.0
    num_llm_calls: int = 0
    few_shot_count: int = 0      # if RAG pipeline is plugged in
    schema_chunks_count: int = 0

    def print_summary(self):
        """Pretty-print the result to the console."""
        print("\n" + "="*65)
        print(f"Question   : {self.question}")
        print(f"Strategy   : {self.strategy_used}")
        print(f"LLM calls  : {self.num_llm_calls}")
        print(f"Latency    : {self.latency_seconds}s")
        print(f"Corrected  : {self.self_corrected} ({self.correction_attempts} attempt(s))")
        print(f"\n--- Reasoning Trace ---")
        # Print only first 600 chars to keep console clean
        trace = self.reasoning_trace
        print(trace[:600] + ("..." if len(trace) > 600 else ""))
        print(f"\n--- Final SQL ---")
        print(self.final_sql)
        if self.error:
            print(f"\n⚠️  Error: {self.error}")
        elif self.query_result is not None:
            print(f"\n--- Query Result ({len(self.query_result)} row(s)) ---")
            for row in self.query_result[:8]:
                print(f"  {row}")
        print("="*65)


# ---------------------------------------------------------------------------
# Main CoT Generator
# ---------------------------------------------------------------------------

CoTStrategy = Literal["zero_shot", "few_shot", "structured", "self_consistent", "auto"]


class CoTText2SQLGenerator:
    """
    Chain-of-Thought augmented NL-to-SQL generator.

    Supports 5 strategies:
      "zero_shot"       — 1 call, step-by-step instructions in prompt
      "few_shot"        — 1 call, with worked CoT examples
      "structured"      — 4 sequential calls (DIN-SQL style decomposition)
      "self_consistent" — N calls + majority vote
      "auto"            — automatically picks strategy based on query complexity

    Optionally integrates with rag_pipeline (FAISS) for schema + few-shot retrieval.

    Also integrates with PremSQL's executor:
        from premsql.executors import SQLiteExecutor
        gen = CoTText2SQLGenerator(..., premsql_executor=SQLiteExecutor())
    """

    def __init__(
        self,
        model_name: str = "deepseek-coder:6.7b",
        db_path: Optional[str] = None,
        db_uri: Optional[str] = None,
        strategy: CoTStrategy = "auto",
        ollama_base_url: str = "http://localhost:11434",
        # CoT parameters
        temperature_reason: float = 0.3,
        temperature_sql: float = 0.0,
        max_tokens_reason: int = 600,
        max_tokens_sql: int = 300,
        n_samples: int = 3,            # for self_consistent only
        # Optional RAG integration
        faiss_index_dir: Optional[str] = None,
        top_k_rag_examples: int = 3,
        top_k_rag_schema: int = 3,
        # Optional PremSQL executor integration
        premsql_executor=None,
        # Self-correction
        max_correction_attempts: int = 2,
    ):
        self.db_path = db_path
        self.db_uri = db_uri
        self.strategy = strategy
        self.n_samples = n_samples
        self.max_correction_attempts = max_correction_attempts
        self.premsql_executor = premsql_executor

        # LLM
        self._llm = _OllamaClient(model_name=model_name, base_url=ollama_base_url)

        # CoT Reasoner
        self._reasoner = CoTReasoner(
            llm=self._llm,
            temperature_reason=temperature_reason,
            temperature_sql=temperature_sql,
            max_tokens_reason=max_tokens_reason,
            max_tokens_sql=max_tokens_sql,
        )

        # Optional RAG
        self._rag_retriever = None
        if faiss_index_dir and os.path.isdir(faiss_index_dir):
            try:
                from rag_pipeline import FAISSVectorStore, SchemaRAGRetriever
                store = FAISSVectorStore.load(faiss_index_dir)
                self._rag_retriever = SchemaRAGRetriever(
                    store=store,
                    top_k_examples=top_k_rag_examples,
                    top_k_schema=top_k_rag_schema,
                )
                print(f"[CoTGenerator] RAG pipeline loaded from: {faiss_index_dir}")
            except ImportError:
                print("[CoTGenerator] Warning: rag_pipeline not found. Running without RAG.")

        print(f"[CoTText2SQLGenerator] Ready | model={model_name} | strategy={strategy}")

    # -----------------------------------------------------------------------
    # Main generate method
    # -----------------------------------------------------------------------

    def generate(
        self,
        question: str,
        db_id: Optional[str] = None,
        cot_examples: Optional[list] = None,   # custom CoT few-shot examples
    ) -> CoTGenerationResult:
        """
        Generate SQL for a natural language question using Chain-of-Thought.

        Args:
            question     : the user's natural language query
            db_id        : database identifier (used for RAG filtering)
            cot_examples : custom CoT examples for few_shot strategy
        """
        t_start = time.time()

        # 1. Get schema DDL
        schemas = _get_schema_ddl(self.db_path, self.db_uri)

        # 2. Optional RAG retrieval
        rag_few_shot_str = ""
        few_shot_count = 0
        schema_chunks_count = 0

        if self._rag_retriever:
            retrieval = self._rag_retriever.retrieve(
                query=question,
                db_id=db_id,
                db_path=self.db_path,
                db_uri=self.db_uri,
            )
            # Build a plain few-shot string from RAG results (for zero_shot / few_shot strategies)
            if retrieval.few_shot_examples:
                lines = []
                for ex in retrieval.few_shot_examples:
                    lines.append(f"Q: {ex.question}\nSQL: {ex.sql}")
                rag_few_shot_str = "\n\n".join(lines)
                few_shot_count = len(retrieval.few_shot_examples)

            # If RAG returned a richer schema (e.g. relevant chunks), append to schemas
            if retrieval.relevant_schema_chunks and not schemas:
                schemas = "\n\n".join(c.ddl for c in retrieval.relevant_schema_chunks)
            schema_chunks_count = len(retrieval.relevant_schema_chunks)

        # 3. Run the selected CoT strategy
        cot_result = self._run_strategy(
            question=question,
            schemas=schemas,
            rag_few_shot_str=rag_few_shot_str,
            cot_examples=cot_examples,
        )

        # 4. Clean and validate SQL
        sql = _clean_sql(cot_result.final_sql)
        sql, corrected, correction_attempts = self._validate_and_correct(
            sql=sql,
            question=question,
            schemas=schemas,
        )

        # 5. Execute SQL
        query_result, exec_error = self._execute(sql)

        return CoTGenerationResult(
            question=question,
            strategy_used=cot_result.strategy,
            final_sql=sql,
            reasoning_trace=cot_result.reasoning_trace,
            query_result=query_result,
            error=exec_error,
            self_corrected=corrected,
            correction_attempts=correction_attempts,
            latency_seconds=round(time.time() - t_start, 2),
            num_llm_calls=cot_result.num_llm_calls + correction_attempts,
            few_shot_count=few_shot_count,
            schema_chunks_count=schema_chunks_count,
        )

    def generate_batch(self, questions: List[str], **kwargs) -> List[CoTGenerationResult]:
        """Generate SQL for a list of questions."""
        results = []
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q[:60]}...")
            results.append(self.generate(q, **kwargs))
        return results

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _run_strategy(
        self,
        question: str,
        schemas: str,
        rag_few_shot_str: str,
        cot_examples: Optional[list],
    ) -> CoTResult:
        """Dispatch to the correct CoTReasoner method."""
        if self.strategy == "zero_shot":
            return self._reasoner.reason_zero_shot(
                question, schemas, few_shot_examples=rag_few_shot_str
            )
        elif self.strategy == "few_shot":
            return self._reasoner.reason_few_shot(
                question, schemas, cot_examples=cot_examples
            )
        elif self.strategy == "structured":
            return self._reasoner.reason_structured(question, schemas)
        elif self.strategy == "self_consistent":
            return self._reasoner.reason_self_consistent(
                question, schemas,
                few_shot_examples=rag_few_shot_str,
                n_samples=self.n_samples,
            )
        else:  # "auto"
            return self._reasoner.reason_auto(
                question, schemas, few_shot_examples=rag_few_shot_str
            )

    def _validate_and_correct(self, sql: str, question: str, schemas: str):
        """Self-correct invalid SQL using CoT reasoning."""
        if _is_valid_sql(sql):
            return sql, False, 0

        corrected = False
        attempts = 0
        current_sql = sql

        for _ in range(self.max_correction_attempts):
            _, error = self._execute(current_sql)
            error_msg = error or "Invalid SQL syntax"
            attempts += 1

            correction_prompt = (
                f"# Database Schema:\n{schemas}\n\n"
                f"# Question: {question}\n\n"
                f"# Previous SQL (incorrect):\n{current_sql}\n\n"
                f"# Error:\n{error_msg}\n\n"
                f"# Task: Think about what is wrong and write the corrected SQL query.\n"
                f"# Corrected SQL:"
            )
            raw = self._llm.generate(correction_prompt, temperature=0.0, max_tokens=300)
            new_sql = _clean_sql(raw)
            if _is_valid_sql(new_sql):
                current_sql = new_sql
                corrected = True
                break
            current_sql = new_sql

        return current_sql, corrected, attempts

    def _execute(self, sql: str):
        """Execute SQL and return (rows, error)."""
        if not sql:
            return None, "Empty SQL"

        # Use PremSQL executor if provided
        if self.premsql_executor:
            try:
                result = self.premsql_executor.execute_sql(
                    sql=sql,
                    dsn_or_db_path=self.db_path or self.db_uri,
                )
                if result.get("error"):
                    return None, result["error"]
                return result.get("result", []), None
            except Exception as e:
                return None, str(e)

        # Native sqlite3
        if self.db_path:
            try:
                conn = sqlite3.connect(self.db_path)
                cur = conn.cursor()
                cur.execute(sql)
                rows = cur.fetchmany(100)
                conn.close()
                return rows, None
            except Exception as e:
                return None, str(e)

        # SQLAlchemy URI
        if self.db_uri:
            try:
                from sqlalchemy import create_engine, text
                engine = create_engine(self.db_uri)
                with engine.connect() as conn:
                    rows = conn.execute(text(sql)).fetchmany(100)
                    return [tuple(r) for r in rows], None
            except Exception as e:
                return None, str(e)

        return None, "No database configured"
