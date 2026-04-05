"""
rag_pipeline/retriever.py
--------------------------
Schema RAG Retriever.

Mirrors the P2 "Schema Linking" and "RAG Schema Retrieval (FAISS Semantic Search)"
blocks in the synopsis DFD.

Given a user's NL query and a target database schema, this module:
  1. Retrieves semantically similar NL-SQL examples (few-shot)
  2. Retrieves the most relevant schema chunks for the query
  3. Returns a structured RetrievalResult ready for the prompt builder
"""

import sqlite3
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from .store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FewShotExample:
    """A single retrieved NL-SQL demonstration example."""
    question: str
    sql: str
    db_id: str
    score: float = 0.0
    source: str = ""


@dataclass
class SchemaChunk:
    """A single retrieved schema DDL chunk."""
    db_id: str
    table: str
    ddl: str
    score: float = 0.0


@dataclass
class RetrievalResult:
    """
    Full retrieval output for one NL query.
    Passed to the PromptBuilder to construct the RAG-augmented prompt.
    """
    query: str
    few_shot_examples: List[FewShotExample] = field(default_factory=list)
    relevant_schema_chunks: List[SchemaChunk] = field(default_factory=list)
    full_schema_ddl: str = ""           # Complete DDL of the target db (always included)
    db_id: Optional[str] = None

    def summary(self) -> str:
        return (
            f"Query: {self.query[:60]}...\n"
            f"  Few-shot examples : {len(self.few_shot_examples)}\n"
            f"  Schema chunks     : {len(self.relevant_schema_chunks)}\n"
            f"  Full schema lines : {len(self.full_schema_ddl.splitlines())}"
        )


# ---------------------------------------------------------------------------
# Schema extractor (live DB)
# ---------------------------------------------------------------------------

def extract_full_schema_from_sqlite(db_path: str) -> str:
    """
    Read every CREATE TABLE statement from a live SQLite database.
    Returns them as a single string — this is the 'full schema DDL'
    that always goes into the prompt.
    """
    if not os.path.exists(db_path):
        return ""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
        )
        ddls = [row[0].strip() for row in cursor.fetchall() if row[0]]
        conn.close()
        return "\n\n".join(ddls)
    except Exception as e:
        print(f"[retriever] Warning: could not extract schema from {db_path}: {e}")
        return ""


def extract_full_schema_from_uri(db_uri: str) -> str:
    """
    Attempt to extract schema from a SQLAlchemy-style URI.
    Currently supports sqlite:///path and falls back for others.
    """
    if db_uri.startswith("sqlite:///"):
        db_path = db_uri.replace("sqlite:///", "")
        return extract_full_schema_from_sqlite(db_path)

    # For PostgreSQL/MySQL — use SQLAlchemy inspection
    try:
        from sqlalchemy import create_engine, inspect, text
        engine = create_engine(db_uri)
        inspector = inspect(engine)
        ddls = []
        with engine.connect() as conn:
            for table_name in inspector.get_table_names():
                cols = inspector.get_columns(table_name)
                col_defs = ", ".join(
                    f"{c['name']} {str(c['type'])}" for c in cols
                )
                ddls.append(f"CREATE TABLE {table_name} ({col_defs});")
        return "\n\n".join(ddls)
    except Exception as e:
        print(f"[retriever] Could not extract schema from URI: {e}")
        return ""


# ---------------------------------------------------------------------------
# Main Retriever class
# ---------------------------------------------------------------------------

class SchemaRAGRetriever:
    """
    Retrieves few-shot NL-SQL examples and relevant schema chunks
    from the FAISS vector store for a given user query.

    This sits between P1 (NL Query Processing) and P3 (SQL Generation)
    in the synopsis Level-1 DFD.
    """

    def __init__(
        self,
        store: FAISSVectorStore,
        top_k_examples: int = 3,
        top_k_schema: int = 5,
        same_db_priority: bool = True,
    ):
        """
        Args:
            store              : loaded FAISSVectorStore
            top_k_examples     : number of few-shot NL-SQL examples to retrieve
            top_k_schema       : number of schema chunks to retrieve
            same_db_priority   : prefer examples from the same db_id when possible
        """
        self.store = store
        self.top_k_examples = top_k_examples
        self.top_k_schema = top_k_schema
        self.same_db_priority = same_db_priority

    def retrieve(
        self,
        query: str,
        db_id: Optional[str] = None,
        db_path: Optional[str] = None,
        db_uri: Optional[str] = None,
    ) -> RetrievalResult:
        """
        Main retrieval entry point.

        Args:
            query   : user's natural language question
            db_id   : database identifier (used for filtering/prioritisation)
            db_path : path to the target SQLite database (for full schema DDL)
            db_uri  : SQLAlchemy URI alternative to db_path
        Returns:
            RetrievalResult ready to pass to PromptBuilder
        """
        result = RetrievalResult(query=query, db_id=db_id)

        # 1. Retrieve few-shot NL-SQL examples
        result.few_shot_examples = self._retrieve_examples(query, db_id)

        # 2. Retrieve relevant schema chunks from FAISS
        result.relevant_schema_chunks = self._retrieve_schema_chunks(query, db_id)

        # 3. Extract the full schema DDL from the live database
        if db_path:
            result.full_schema_ddl = extract_full_schema_from_sqlite(db_path)
        elif db_uri:
            result.full_schema_ddl = extract_full_schema_from_uri(db_uri)

        return result

    def _retrieve_examples(
        self, query: str, db_id: Optional[str]
    ) -> List[FewShotExample]:
        """
        Retrieve semantically similar NL-SQL examples.

        Strategy (matches synopsis):
          - First try same-db examples if db_id is given
          - Fill remaining slots with cross-db examples
        """
        examples: List[FewShotExample] = []
        seen_questions = set()

        # Priority 1: same db
        if db_id and self.same_db_priority:
            same_db_hits = self.store.search_nl_sql(
                query, top_k=self.top_k_examples, db_id=db_id
            )
            for hit in same_db_hits:
                q = hit.get("question", "")
                if q and q not in seen_questions:
                    seen_questions.add(q)
                    examples.append(FewShotExample(
                        question=q,
                        sql=hit.get("sql", ""),
                        db_id=hit.get("db_id", ""),
                        score=hit.get("score", 0.0),
                        source=hit.get("source", ""),
                    ))

        # Priority 2: cross-db to fill remaining slots
        remaining = self.top_k_examples - len(examples)
        if remaining > 0:
            cross_hits = self.store.search_nl_sql(
                query, top_k=self.top_k_examples * 3   # overfetch then dedupe
            )
            for hit in cross_hits:
                if len(examples) >= self.top_k_examples:
                    break
                q = hit.get("question", "")
                if q and q not in seen_questions:
                    seen_questions.add(q)
                    examples.append(FewShotExample(
                        question=q,
                        sql=hit.get("sql", ""),
                        db_id=hit.get("db_id", ""),
                        score=hit.get("score", 0.0),
                        source=hit.get("source", ""),
                    ))

        return examples

    def _retrieve_schema_chunks(
        self, query: str, db_id: Optional[str]
    ) -> List[SchemaChunk]:
        """Retrieve relevant schema DDL chunks from the FAISS schema index."""
        hits = self.store.search_schema(
            query, top_k=self.top_k_schema, db_id=db_id
        )
        return [
            SchemaChunk(
                db_id=h.get("db_id", ""),
                table=h.get("table", ""),
                ddl=h.get("ddl", ""),
                score=h.get("score", 0.0),
            )
            for h in hits
        ]
