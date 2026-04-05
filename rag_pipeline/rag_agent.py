"""
rag_pipeline/rag_agent.py
--------------------------
RAG-enhanced Agent that plugs into PremSQL's AgentServer.

Wraps RAGText2SQLGenerator for /query routes while keeping the existing
BaseLineAgent workers for /analyse, /plot, and /followup routes.

This is the adapter that makes the standalone RAG pipeline work with
the PremSQL playground UI end-to-end.
"""

import json
import sqlite3
from typing import Optional

import pandas as pd

from premsql.agents.base import AgentBase
from premsql.agents.models import ExitWorkerOutput
from premsql.agents.router import SimpleRouterWorker
from premsql.agents.baseline.workers import (
    BaseLineAnalyserWorker,
    BaseLineFollowupWorker,
    BaseLinePlotWorker,
)
from premsql.generators.base import Text2SQLGeneratorBase
from premsql.agents.tools.plot.base import BasePlotTool
from premsql.logger import setup_console_logger

from .generator import RAGText2SQLGenerator
from .store import FAISSVectorStore

logger = setup_console_logger("[RAG-AGENT]")


class RAGAgent(AgentBase):
    """
    A PremSQL Agent that uses the RAG pipeline for SQL generation.

    For /query routes: Uses RAGText2SQLGenerator (FAISS retrieval + enriched prompts)
    For /analyse, /plot, /followup: Uses standard BaseLineAgent workers
    """

    def __init__(
        self,
        session_name: str,
        db_connection_uri: str,
        # RAG-specific params
        faiss_index_dir: Optional[str] = None,
        store: Optional[FAISSVectorStore] = None,
        ollama_model: str = "deepseek-coder:6.7b",
        ollama_base_url: str = "http://localhost:11434",
        top_k_examples: int = 3,
        top_k_schema: int = 5,
        max_correction_attempts: int = 3,
        # For analyse/plot/followup workers
        analyser_model: Optional[Text2SQLGeneratorBase] = None,
        plot_tool: Optional[BasePlotTool] = None,
        # Standard agent params
        session_db_path: Optional[str] = None,
        route_worker_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__(
            session_name=session_name,
            db_connection_uri=db_connection_uri,
            session_db_path=session_db_path,
            route_worker_kwargs=route_worker_kwargs or {},
        )

        # Extract db_path from the URI
        self._db_path = None
        if db_connection_uri.startswith("sqlite:///"):
            self._db_path = db_connection_uri.replace("sqlite:///", "")

        # Derive a db_id from the filename
        import os
        self._db_id = os.path.splitext(
            os.path.basename(self._db_path)
        )[0] if self._db_path else "db"

        # --- RAG Generator (handles /query) ---
        self.rag_generator = RAGText2SQLGenerator(
            model_name=ollama_model,
            faiss_index_dir=faiss_index_dir,
            store=store,
            db_path=self._db_path,
            db_uri=db_connection_uri,
            db_id=self._db_id,
            ollama_base_url=ollama_base_url,
            top_k_examples=top_k_examples,
            top_k_schema=top_k_schema,
            max_correction_attempts=max_correction_attempts,
        )

        # --- Standard workers for analyse/plot/followup ---
        self.router = SimpleRouterWorker()

        if analyser_model:
            self.analysis_worker = BaseLineAnalyserWorker(generator=analyser_model)
            self.followup_worker = BaseLineFollowupWorker(generator=analyser_model)
        else:
            self.analysis_worker = None
            self.followup_worker = None

        if analyser_model and plot_tool:
            self.plotter_worker = BaseLinePlotWorker(
                generator=analyser_model, plot_tool=plot_tool
            )
        else:
            self.plotter_worker = None

        logger.info(f"RAGAgent ready for session: {session_name}")

    def run(
        self, question: str, input_dataframe: Optional[pd.DataFrame] = None
    ) -> ExitWorkerOutput:
        """
        Main entry point. Routes the question and executes the appropriate worker.
        """
        decision = self.router.run(question=question, input_dataframe=input_dataframe)
        route = decision.route_to
        logger.info(f"Routing to: {route}")

        if route == "query":
            return self._handle_query(question)
        elif route == "analyse":
            return self._handle_analyse(question, input_dataframe)
        elif route == "plot":
            return self._handle_plot(question, input_dataframe)
        elif route == "followup":
            return self._handle_followup(question)
        else:
            return self._handle_query(question)  # default fallback

    def _handle_query(self, question: str) -> ExitWorkerOutput:
        """Use RAG pipeline to generate and execute SQL."""
        try:
            result = self.rag_generator.generate(question)

            # Convert query results to the DataFrame dict format PremSQL expects
            output_df_dict = None
            if result.query_result is not None and len(result.query_result) > 0:
                output_df_dict = self._result_to_df_dict(
                    result.sql, result.query_result
                )

            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="query",
                sql_string=result.sql,
                sql_reasoning=(
                    f"RAG: {result.few_shot_count} few-shot examples, "
                    f"{result.schema_chunks_count} schema chunks, "
                    f"latency: {result.latency_seconds}s"
                    + (f", self-corrected ({result.correction_attempts} attempts)"
                       if result.self_corrected else "")
                ),
                sql_output_dataframe=output_df_dict,
                error_from_sql_worker=result.error,
            )
        except Exception as e:
            logger.error(f"RAG query error: {e}")
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="query",
                error_from_sql_worker=str(e),
            )

    def _handle_analyse(
        self, question: str, input_dataframe: Optional[pd.DataFrame]
    ) -> ExitWorkerOutput:
        """Use the standard analyser worker."""
        if self.analysis_worker is None:
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="analyse",
                error_from_analysis_worker="Analysis worker not configured",
            )

        # Get dataframe from history if not provided
        df = input_dataframe
        if df is None:
            history_entries = self.history.get(limit=10)
            for entry in history_entries:
                content = entry["message"]
                if content and content.show_output_dataframe() is not None:
                    hist_df = content.show_output_dataframe()
                    if len(hist_df) > 0:
                        df = hist_df
                        break

        try:
            worker_output = self.analysis_worker.run(
                question=question, input_dataframe=df
            )
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="analyse",
                analysis=worker_output.analysis,
                analysis_reasoning=worker_output.analysis_reasoning,
                analysis_input_dataframe=worker_output.input_dataframe,
                error_from_analysis_worker=worker_output.error_from_model,
            )
        except Exception as e:
            logger.error(f"Analysis error: {e}")
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="analyse",
                error_from_analysis_worker=str(e),
            )

    def _handle_plot(
        self, question: str, input_dataframe: Optional[pd.DataFrame]
    ) -> ExitWorkerOutput:
        """Use the standard plot worker."""
        if self.plotter_worker is None:
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="plot",
                error_from_plot_worker="Plot worker not configured",
            )

        df = input_dataframe
        if df is None:
            history_entries = self.history.get(limit=10)
            for entry in history_entries:
                content = entry["message"]
                if content and content.show_output_dataframe() is not None:
                    hist_df = content.show_output_dataframe()
                    if len(hist_df) > 0:
                        df = hist_df
                        break

        try:
            kwargs = self.route_worker_kwargs.get("plot", {}) if self.route_worker_kwargs else {}
            worker_output = self.plotter_worker.run(
                question=question, input_dataframe=df, **kwargs
            )
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="plot",
                plot_config=worker_output.plot_config,
                plot_input_dataframe=worker_output.input_dataframe,
                plot_output_dataframe=worker_output.output_dataframe,
                image_to_plot=worker_output.image_plot,
                plot_reasoning=worker_output.plot_reasoning,
                error_from_plot_worker=worker_output.error_from_model,
            )
        except Exception as e:
            logger.error(f"Plot error: {e}")
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="plot",
                error_from_plot_worker=str(e),
            )

    def _handle_followup(self, question: str) -> ExitWorkerOutput:
        """Use the standard followup worker or provide a default response."""
        history_entries = self.history.get(limit=1)

        if not history_entries:
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="followup",
                followup_suggestion="Please ask a query first before using followup.",
                followup_route_to_take="query",
            )

        if self.followup_worker is None:
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="followup",
                followup_suggestion="Followup worker not configured. Try rephrasing as a /query.",
                followup_route_to_take="query",
            )

        try:
            prev_output = history_entries[0]["message"]
            followup_output = self.followup_worker.run(
                prev_output=prev_output,
                user_feedback=question,
                db_schema="",
            )
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="followup",
                followup_suggestion=followup_output.suggestion,
                followup_route_to_take=followup_output.alternative_route or "query",
                error_from_followup_worker=followup_output.error_from_model,
            )
        except Exception as e:
            logger.error(f"Followup error: {e}")
            return ExitWorkerOutput(
                session_name=self.session_name,
                question=question,
                db_connection_uri=self.db_connection_uri,
                route_taken="followup",
                followup_suggestion=str(e),
                followup_route_to_take="query",
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _result_to_df_dict(self, sql: str, rows: list) -> Optional[dict]:
        """
        Convert raw SQL result rows into the dict format PremSQL expects:
        {"columns": [...], "data": {"col1": [...], "col2": [...]}}
        """
        if not rows:
            return None

        try:
            # Get column names from the database
            col_names = self._get_column_names(sql)
            if not col_names or len(col_names) != len(rows[0]):
                col_names = [f"col_{i}" for i in range(len(rows[0]))]

            df = pd.DataFrame(rows, columns=col_names)
            return {
                "columns": df.columns.tolist(),
                "data": df.to_dict(orient="list"),
            }
        except Exception as e:
            logger.error(f"Error converting result to DataFrame: {e}")
            return None

    def _get_column_names(self, sql: str) -> Optional[list]:
        """Get column names by executing a LIMIT 0 version of the query."""
        if not self._db_path:
            return None
        try:
            conn = sqlite3.connect(self._db_path)
            cursor = conn.cursor()
            cursor.execute(sql)
            col_names = [desc[0] for desc in cursor.description] if cursor.description else None
            conn.close()
            return col_names
        except Exception:
            return None
