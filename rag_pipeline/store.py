"""
rag_pipeline/store.py
---------------------
FAISS Vector Store for NL-SQL pairs and schema embeddings.

Mirrors the D1: FAISS Vector Store block in the synopsis DFD.
Stores two types of entries:
  1. NL-SQL pairs  → used as few-shot examples in the prompt
  2. Schema chunks → used for schema linking / grounding

Usage:
    store = FAISSVectorStore(embedding_model="all-MiniLM-L6-v2")
    store.add_nl_sql_pairs([{"question": "...", "sql": "...", "db_id": "..."}])
    store.add_schema_chunks([{"db_id": "...", "table": "...", "ddl": "..."}])
    store.save("./faiss_index")

    store2 = FAISSVectorStore.load("./faiss_index")
    results = store2.search_nl_sql("Show me all customers from Paris", top_k=3)
"""

import os
import json
import pickle
import numpy as np
from typing import List, Dict, Any, Literal, Optional

try:
    import faiss
except ImportError:
    raise ImportError("faiss-cpu is required. Run: pip install faiss-cpu")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "sentence-transformers is required. Run: pip install sentence-transformers"
    )


class FAISSVectorStore:
    """
    Dual-index FAISS store.

    Index A  →  NL-SQL pairs          (few-shot retrieval)
    Index B  →  schema DDL chunks     (schema linking)
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Args:
            embedding_model: Any sentence-transformers model name.
                             "all-MiniLM-L6-v2" is fast and lightweight (~80 MB).
                             "all-mpnet-base-v2"  is stronger but slower.
        """
        print(f"[FAISSVectorStore] Loading embedding model: {embedding_model}")
        self.encoder = SentenceTransformer(embedding_model)
        self.embedding_model_name = embedding_model
        self.dim = self.encoder.get_sentence_embedding_dimension()

        # --- NL-SQL index ---
        self._nl_sql_index = faiss.IndexFlatIP(self.dim)   # Inner Product (cosine after norm)
        self._nl_sql_meta: List[Dict[str, Any]] = []        # parallel list to the index rows

        # --- Schema chunk index ---
        self._schema_index = faiss.IndexFlatIP(self.dim)
        self._schema_meta: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised embeddings (for cosine similarity via IP)."""
        vecs = self.encoder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        faiss.normalize_L2(vecs)
        return vecs.astype("float32")

    # ------------------------------------------------------------------
    # Adding data
    # ------------------------------------------------------------------

    def add_nl_sql_pairs(self, pairs: List[Dict[str, Any]]) -> None:
        """
        Add NL-SQL training pairs to the few-shot index.

        Each dict must contain at minimum:
            "question" : str   — natural language question
            "sql"      : str   — ground-truth SQL
        Optional keys:
            "db_id"    : str   — database identifier
            "difficulty": str  — easy / medium / hard
        """
        if not pairs:
            return
        texts = [p["question"] for p in pairs]
        vecs = self._embed(texts)
        self._nl_sql_index.add(vecs)
        self._nl_sql_meta.extend(pairs)
        print(f"[FAISSVectorStore] Added {len(pairs)} NL-SQL pairs "
              f"(total: {len(self._nl_sql_meta)})")

    def add_schema_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Add schema DDL chunks to the schema index.

        Each dict must contain:
            "db_id" : str   — database name
            "ddl"   : str   — CREATE TABLE ... or column description string
        Optional:
            "table" : str   — table name this chunk belongs to
        """
        if not chunks:
            return
        texts = [c["ddl"] for c in chunks]
        vecs = self._embed(texts)
        self._schema_index.add(vecs)
        self._schema_meta.extend(chunks)
        print(f"[FAISSVectorStore] Added {len(chunks)} schema chunks "
              f"(total: {len(self._schema_meta)})")

    # ------------------------------------------------------------------
    # Searching
    # ------------------------------------------------------------------

    def search_nl_sql(
        self,
        query: str,
        top_k: int = 3,
        db_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most semantically similar NL-SQL pairs.

        Args:
            query  : user's natural language question
            top_k  : number of examples to retrieve
            db_id  : if provided, only return examples from this database
        Returns:
            List of metadata dicts, each with 'question', 'sql', 'score'.
        """
        if self._nl_sql_index.ntotal == 0:
            return []

        vec = self._embed([query])
        # Fetch more candidates when filtering by db_id
        fetch_k = min(top_k * 10, self._nl_sql_index.ntotal) if db_id else top_k
        scores, indices = self._nl_sql_index.search(vec, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = dict(self._nl_sql_meta[idx])
            meta["score"] = float(score)
            if db_id and meta.get("db_id") != db_id:
                continue
            results.append(meta)
            if len(results) >= top_k:
                break

        return results

    def search_schema(
        self,
        query: str,
        top_k: int = 5,
        db_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant schema chunks for the query.

        Args:
            query  : user's natural language question
            top_k  : number of schema chunks to retrieve
            db_id  : if provided, filter to this database only
        """
        if self._schema_index.ntotal == 0:
            return []

        vec = self._embed([query])
        fetch_k = min(top_k * 10, self._schema_index.ntotal) if db_id else top_k
        scores, indices = self._schema_index.search(vec, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = dict(self._schema_meta[idx])
            meta["score"] = float(score)
            if db_id and meta.get("db_id") != db_id:
                continue
            results.append(meta)
            if len(results) >= top_k:
                break

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str) -> None:
        """Save both FAISS indices and metadata to disk."""
        os.makedirs(directory, exist_ok=True)

        faiss.write_index(self._nl_sql_index,
                          os.path.join(directory, "nl_sql.index"))
        faiss.write_index(self._schema_index,
                          os.path.join(directory, "schema.index"))

        meta = {
            "nl_sql_meta": self._nl_sql_meta,
            "schema_meta": self._schema_meta,
            "embedding_model": self.embedding_model_name,
            "dim": self.dim,
        }
        with open(os.path.join(directory, "meta.pkl"), "wb") as f:
            pickle.dump(meta, f)

        print(f"[FAISSVectorStore] Saved index to '{directory}' "
              f"({len(self._nl_sql_meta)} NL-SQL pairs, "
              f"{len(self._schema_meta)} schema chunks)")

    @classmethod
    def load(cls, directory: str) -> "FAISSVectorStore":
        """Load a previously saved FAISSVectorStore from disk."""
        with open(os.path.join(directory, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)

        store = cls(embedding_model=meta["embedding_model"])
        store._nl_sql_index = faiss.read_index(
            os.path.join(directory, "nl_sql.index"))
        store._schema_index = faiss.read_index(
            os.path.join(directory, "schema.index"))
        store._nl_sql_meta = meta["nl_sql_meta"]
        store._schema_meta = meta["schema_meta"]

        print(f"[FAISSVectorStore] Loaded index from '{directory}' "
              f"({len(store._nl_sql_meta)} NL-SQL pairs, "
              f"{len(store._schema_meta)} schema chunks)")
        return store

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, int]:
        return {
            "nl_sql_pairs": len(self._nl_sql_meta),
            "schema_chunks": len(self._schema_meta),
            "embedding_dim": self.dim,
        }
