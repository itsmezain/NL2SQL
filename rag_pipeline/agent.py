"""
rag_pipeline/agent.py
----------------------
RAGAgent — PremSQL BaseLineAgent enhanced with FAISS RAG + Chain-of-Thought.

Inherits from BaseLineAgent so it works as a drop-in everywhere PremSQL
expects an agent (AgentServer, playground, etc.).

What it changes:
  /query   → intercepted → CoT+RAG generates SQL (our cot_pipeline + rag_pipeline)
  /analyse → delegates to BaseLineAgent (PremSQL's analyser worker, unchanged)
  /plot    → delegates to BaseLineAgent (PremSQL's plot worker, unchanged)
  /followup→ delegates to BaseLineAgent (PremSQL's followup worker, unchanged)

Usage (from start_agent.py):
    from rag_pipeline import RAGAgent
    agent = RAGAgent(
        session_name="university_demo",
        db_connection_uri="sqlite:///demo_university.db",
        faiss_index_dir="./faiss_index",
        ollama_model="deepseek-coder:6.7b",
        analyser_model=analyser_model,
        plot_tool=SimpleMatplotlibTool(),
        cot_strategy="auto",         # zero_shot | few_shot | structured | auto
    )
"""

import os
import sqlite3
from typing import Optional, Any

from premsql.agents import BaseLineAgent
from premsql.generators import Text2SQLGeneratorOllama
from premsql.executors import ExecutorUsingLangChain

# Import our CoT pipeline
import sys
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from cot_pipeline import CoTText2SQLGenerator


# ---------------------------------------------------------------------------
# Response wrapper
# ---------------------------------------------------------------------------

class RAGQueryResponse:
    """
    Wraps the CoT generation result to match PremSQL's agent response interface.

    PremSQL's /query response has:
        response.show_dataframe()   — display results as a table
        response["sql"]             — the SQL query
        response["result"]          — raw rows

    This class supports both the dict-style and method-style access so it
    works with PremSQL's playground UI.
    """

    def __init__(self, cot_result):
        self._cot = cot_result
        self._df = self._make_df()

    def _make_df(self):
        try:
            import pandas as pd
            rows = self._cot.query_result or []
            if rows:
                return pd.DataFrame(rows)
            return pd.DataFrame()
        except Exception:
            return None

    # Dict-style access (used internally by PremSQL workers)
    def __getitem__(self, key: str):
        return {
            "sql":       self._cot.final_sql,
            "result":    self._cot.query_result,
            "table":     self._df,
            "dataframe": self._df,
            "error":     self._cot.error,
            "reasoning": self._cot.reasoning_trace,
            "strategy":  self._cot.strategy_used,
        }[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    # PremSQL's response.show_dataframe()
    def show_dataframe(self):
        if self._df is not None and not self._df.empty:
            try:
                print(self._df.to_string(index=False))
            except Exception:
                print(self._df)
        else:
            print("(no results)")

    # Readable repr for debugging
    def __repr__(self):
        rows = len(self._cot.query_result or [])
        return (
            f"RAGQueryResponse(\n"
            f"  strategy  = {self._cot.strategy_used}\n"
            f"  sql       = {self._cot.final_sql[:80]}...\n"
            f"  rows      = {rows}\n"
            f"  corrected = {self._cot.self_corrected}\n"
            f"  latency   = {self._cot.latency_seconds}s\n"
            f"  few_shot  = {self._cot.few_shot_count}\n"
            f")"
        )


# ---------------------------------------------------------------------------
# RAGAgent
# ---------------------------------------------------------------------------

class RAGAgent(BaseLineAgent):
    """
    PremSQL BaseLineAgent with /query replaced by CoT+FAISS RAG generation.

    Constructor params
    ------------------
    session_name       : unique name for this agent session (PremSQL requirement)
    db_connection_uri  : SQLAlchemy URI, e.g. "sqlite:///my.db"
    ollama_model       : Ollama model tag, e.g. "deepseek-coder:6.7b"
    analyser_model     : any PremSQL generator for /analyse and /plot workers
    plot_tool          : PremSQL plot tool, e.g. SimpleMatplotlibTool()
    faiss_index_dir    : path to your saved FAISSVectorStore directory.
                         Pass None to run CoT without RAG retrieval.
    cot_strategy       : "auto" (recommended) | "zero_shot" | "few_shot" |
                         "structured" | "self_consistent"
    executor           : PremSQL executor for /analyse worker (default: LangChain)
    """

    def __init__(
        self,
        session_name: str,
        db_connection_uri: str,
        ollama_model: str,
        analyser_model,
        plot_tool,
        faiss_index_dir: Optional[str] = None,
        cot_strategy: str = "auto",
        executor=None,
    ):
        # --- 1. Build the standard PremSQL generator for /analyse /plot /followup ---
        # specialized_model1 here is just a placeholder that satisfies BaseLineAgent's
        # constructor — for /query we override __call__ and bypass it entirely.
        _text2sql_placeholder = Text2SQLGeneratorOllama(
            model_name=ollama_model,
            experiment_name=f"{session_name}_placeholder",
            type="test",
        )

        # --- 2. Initialise BaseLineAgent (sets up /analyse /plot /followup workers) ---
        super().__init__(
            session_name=session_name,
            db_connection_uri=db_connection_uri,
            specialized_model1=_text2sql_placeholder,
            specialized_model2=analyser_model,
            executor=executor or ExecutorUsingLangChain(),
            auto_filter_tables=False,
            plot_tool=plot_tool,
        )

        # --- 3. Parse db_path from URI (needed by CoTText2SQLGenerator) ---
        db_path: Optional[str] = None
        db_uri_for_cot: Optional[str] = None

        if db_connection_uri.startswith("sqlite:///"):
            # sqlite:///absolute/path or sqlite:///relative/path
            db_path = db_connection_uri.replace("sqlite:///", "")
            # Ensure absolute path
            if not os.path.isabs(db_path):
                db_path = os.path.abspath(db_path)
        else:
            db_uri_for_cot = db_connection_uri

        # --- 4. Build our CoT+RAG generator (used only for /query) ---
        self._cot_gen = CoTText2SQLGenerator(
            model_name=ollama_model,
            db_path=db_path,
            db_uri=db_uri_for_cot,
            strategy=cot_strategy,
            faiss_index_dir=faiss_index_dir,
            temperature_reason=0.3,
            temperature_sql=0.0,
            max_tokens_reason=600,
            max_tokens_sql=300,
            max_correction_attempts=2,
        )

        self._session_name = session_name
        self._cot_strategy = cot_strategy
        self._faiss_dir = faiss_index_dir

        print(
            f"\n[RAGAgent] '{session_name}' ready\n"
            f"  DB      : {db_path or db_connection_uri}\n"
            f"  CoT     : {cot_strategy}\n"
            f"  RAG     : {'enabled -> ' + faiss_index_dir if faiss_index_dir else 'disabled'}\n"
        )

    # -----------------------------------------------------------------------
    # Override __call__ to intercept /query
    # -----------------------------------------------------------------------

    def __call__(self, question: str = None, input_dataframe=None, server_mode=False, command: str = None) -> Any:
        """
        Route commands:
          /query    -> CoT+RAG generator (our implementation)
          /analyse  -> PremSQL BaseLineAgent analyser worker
          /plot     -> PremSQL BaseLineAgent plot worker
          /followup -> PremSQL BaseLineAgent followup worker

        Accepts both 'question' kwarg (PremSQL server mode) and
        positional 'command' (direct CLI usage) for compatibility.
        """
        # Support both calling conventions
        text = question or command or ""
        text = text.strip()

        if server_mode:
            if self.route_worker_kwargs is not None:
                kwargs = self.route_worker_kwargs.get("plot", None)
                kwargs = (
                    {"plot_image": False}
                    if kwargs is None
                    else {**kwargs, "plot_image": False}
                )
                self.route_worker_kwargs["plot"] = kwargs

        if text.lower().startswith("/query"):
            q = text[len("/query"):].strip()
            if not q:
                print("[RAGAgent] Empty question after /query")
                return RAGQueryResponse(_EmptyResult())
            output = self._rag_cot_query(q)
            # In server mode, convert to AgentOutput + push history
            if server_mode:
                return self._cot_result_to_agent_output(output, text)
            return output

        # Everything else goes to PremSQL's parent __call__
        return super().__call__(question=text, input_dataframe=input_dataframe, server_mode=server_mode)


    # -----------------------------------------------------------------------
    # /query handler
    # -----------------------------------------------------------------------

    def _rag_cot_query(self, question: str) -> RAGQueryResponse:
        """
        Generate SQL using CoT+RAG, execute it, return a PremSQL-compatible response.
        """
        print(f"\n[RAGAgent /query] Question: {question}")
        print(f"[RAGAgent /query] Running CoT strategy: {self._cot_strategy}")

        cot_result = self._cot_gen.generate(question)

        print(f"[RAGAgent /query] Strategy used  : {cot_result.strategy_used}")
        print(f"[RAGAgent /query] LLM calls      : {cot_result.num_llm_calls}")
        print(f"[RAGAgent /query] Latency        : {cot_result.latency_seconds}s")
        print(f"[RAGAgent /query] Self-corrected : {cot_result.self_corrected}")
        print(f"[RAGAgent /query] Few-shot used  : {cot_result.few_shot_count}")
        print(f"[RAGAgent /query] SQL            : {cot_result.final_sql}")

        if cot_result.error:
            print(f"[RAGAgent /query] WARNING Error: {cot_result.error}")

        return RAGQueryResponse(cot_result)

    def _cot_result_to_agent_output(self, rag_response, original_question: str):
        """Convert RAGQueryResponse to AgentOutput for server mode."""
        from premsql.agents.models import AgentOutput, ExitWorkerOutput
        import pandas as pd

        cot = rag_response._cot

        # Build output_dataframe dict in PremSQL format
        output_df = None
        if cot.query_result and len(cot.query_result) > 0:
            try:
                df = pd.DataFrame(cot.query_result)
                output_df = {
                    "columns": df.columns.tolist(),
                    "data": df.to_dict(orient="list"),
                }
            except Exception:
                pass

        # Build ExitWorkerOutput first (needed for history)
        exit_output = ExitWorkerOutput(
            session_name=self.session_name,
            question=original_question,
            db_connection_uri=self.db_connection_uri,
            route_taken="query",
            sql_string=cot.final_sql or "",
            sql_reasoning=(
                f"CoT strategy: {cot.strategy_used}, "
                f"LLM calls: {cot.num_llm_calls}, "
                f"latency: {cot.latency_seconds}s, "
                f"few-shot: {cot.few_shot_count}"
            ),
            sql_output_dataframe=output_df,
            error_from_sql_worker=cot.error,
        )

        # Push to history
        self.history.push(output=exit_output)

        # Convert to AgentOutput
        return self.convert_exit_output_to_agent_output(exit_output=exit_output)


# ---------------------------------------------------------------------------
# Dummy result for empty queries (avoids crashing RAGQueryResponse)
# ---------------------------------------------------------------------------

class _EmptyResult:
    final_sql = ""
    query_result = None
    error = "Empty question"
    reasoning_trace = ""
    strategy_used = "none"
    self_corrected = False
    latency_seconds = 0.0
    num_llm_calls = 0
    few_shot_count = 0
    schema_chunks_count = 0
    correction_attempts = 0