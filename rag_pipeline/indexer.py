"""
rag_pipeline/indexer.py
-----------------------
Builds the FAISS vector store from Spider / BIRD training datasets.

This is a one-time setup step. Run it once; then the store is saved to disk
and reloaded cheaply at inference time.

Mirrors the "D1: FAISS Vector Store ← Training Dataset (Spider/BIRD)" 
flow in the synopsis DFD (Level 0 and Level 1).

Usage (CLI):
    python -m rag_pipeline.indexer \
        --spider_path  ./data/spider \
        --bird_path    ./data/bird \
        --output_dir   ./faiss_index \
        --model        all-MiniLM-L6-v2

Usage (Python):
    from rag_pipeline.indexer import build_index_from_spider
    build_index_from_spider("./data/spider", "./faiss_index")
"""

import os
import json
import sqlite3
import argparse
from typing import List, Dict, Any, Optional

from .store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Schema extraction helpers
# ---------------------------------------------------------------------------

def extract_schema_chunks_from_sqlite(db_path: str, db_id: str) -> List[Dict[str, Any]]:
    """
    Read all CREATE TABLE statements from a SQLite file and return them
    as individual schema chunks (one per table).
    """
    chunks = []
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")
        for table_name, ddl in cursor.fetchall():
            if ddl:
                chunks.append({
                    "db_id": db_id,
                    "table": table_name,
                    "ddl": ddl.strip(),
                })
        conn.close()
    except Exception as e:
        print(f"[indexer] Warning: could not read schema from {db_path}: {e}")
    return chunks


def extract_schema_chunks_from_tables_json(tables_json_path: str) -> List[Dict[str, Any]]:
    """
    Fallback: extract schema info from Spider's tables.json (which describes
    all databases without needing the actual SQLite files).
    """
    chunks = []
    if not os.path.exists(tables_json_path):
        return chunks

    with open(tables_json_path, "r") as f:
        tables_data = json.load(f)

    for db in tables_data:
        db_id = db.get("db_id", "unknown")
        table_names = db.get("table_names_original", [])
        column_names = db.get("column_names_original", [])   # [(table_idx, col_name), ...]
        column_types = db.get("column_types", [])

        # Group columns by table
        tables: Dict[int, List[str]] = {}
        for i, (tbl_idx, col_name) in enumerate(column_names):
            if tbl_idx == -1:   # '*' column — skip
                continue
            col_type = column_types[i] if i < len(column_types) else "TEXT"
            tables.setdefault(tbl_idx, []).append(f"{col_name} {col_type.upper()}")

        for tbl_idx, col_defs in tables.items():
            if tbl_idx >= len(table_names):
                continue
            table_name = table_names[tbl_idx]
            ddl = f"CREATE TABLE {table_name} (\n  " + ",\n  ".join(col_defs) + "\n);"
            chunks.append({"db_id": db_id, "table": table_name, "ddl": ddl})

    return chunks


# ---------------------------------------------------------------------------
# NL-SQL pair extraction
# ---------------------------------------------------------------------------

def load_spider_pairs(spider_path: str) -> List[Dict[str, Any]]:
    """Load NL-SQL pairs from Spider train_spider.json + train_others.json."""
    pairs = []
    for fname in ["train_spider.json", "train_others.json", "dev.json"]:
        fpath = os.path.join(spider_path, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r") as f:
            data = json.load(f)
        for item in data:
            pairs.append({
                "question": item.get("question", ""),
                "sql": item.get("query", ""),
                "db_id": item.get("db_id", ""),
                "source": "spider",
            })
        print(f"[indexer] Loaded {len(data)} pairs from {fname}")
    return pairs


def load_bird_pairs(bird_path: str) -> List[Dict[str, Any]]:
    """Load NL-SQL pairs from BIRD train.json."""
    pairs = []
    for fname in ["train.json", "dev.json"]:
        fpath = os.path.join(bird_path, fname)
        if not os.path.exists(fpath):
            fpath = os.path.join(bird_path, "train", fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r") as f:
            data = json.load(f)
        for item in data:
            pairs.append({
                "question": item.get("question", ""),
                "sql": item.get("SQL", item.get("query", "")),
                "db_id": item.get("db_id", ""),
                "difficulty": item.get("difficulty", ""),
                "source": "bird",
            })
        print(f"[indexer] Loaded {len(data)} pairs from {fname}")
    return pairs


# ---------------------------------------------------------------------------
# Schema extraction from SQLite db folders
# ---------------------------------------------------------------------------

def load_spider_schema_chunks(spider_path: str) -> List[Dict[str, Any]]:
    """
    Try loading from actual SQLite files first, then fall back to tables.json.
    """
    chunks = []

    # Try SQLite files
    db_folder = os.path.join(spider_path, "database")
    if os.path.isdir(db_folder):
        for db_id in os.listdir(db_folder):
            db_file = os.path.join(db_folder, db_id, f"{db_id}.sqlite")
            if os.path.exists(db_file):
                chunks.extend(extract_schema_chunks_from_sqlite(db_file, db_id))
        if chunks:
            print(f"[indexer] Extracted {len(chunks)} schema chunks from SQLite files")
            return chunks

    # Fallback to tables.json
    tables_json = os.path.join(spider_path, "tables.json")
    chunks = extract_schema_chunks_from_tables_json(tables_json)
    print(f"[indexer] Extracted {len(chunks)} schema chunks from tables.json")
    return chunks


def load_bird_schema_chunks(bird_path: str) -> List[Dict[str, Any]]:
    """Load schema chunks from BIRD's database folder."""
    chunks = []
    for split in ["train", "dev", ""]:
        db_folder = os.path.join(bird_path, split, "databases") if split else os.path.join(bird_path, "databases")
        if not os.path.isdir(db_folder):
            continue
        for db_id in os.listdir(db_folder):
            db_file = os.path.join(db_folder, db_id, f"{db_id}.sqlite")
            if os.path.exists(db_file):
                chunks.extend(extract_schema_chunks_from_sqlite(db_file, db_id))
    if chunks:
        print(f"[indexer] Extracted {len(chunks)} BIRD schema chunks")
    return chunks


# ---------------------------------------------------------------------------
# Main build functions
# ---------------------------------------------------------------------------

def build_index_from_spider(
    spider_path: str,
    output_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
    max_pairs: Optional[int] = None,
) -> FAISSVectorStore:
    """
    Build a FAISSVectorStore from the Spider dataset and save to disk.

    Args:
        spider_path    : path to extracted Spider dataset folder
        output_dir     : where to save the FAISS index
        embedding_model: sentence-transformers model name
        max_pairs      : limit pairs for quick testing (None = use all)
    """
    store = FAISSVectorStore(embedding_model=embedding_model)

    # NL-SQL pairs
    pairs = load_spider_pairs(spider_path)
    if max_pairs:
        pairs = pairs[:max_pairs]
    store.add_nl_sql_pairs(pairs)

    # Schema chunks
    chunks = load_spider_schema_chunks(spider_path)
    store.add_schema_chunks(chunks)

    store.save(output_dir)
    return store


def build_index_from_bird(
    bird_path: str,
    output_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
    max_pairs: Optional[int] = None,
) -> FAISSVectorStore:
    """Build a FAISSVectorStore from the BIRD dataset."""
    store = FAISSVectorStore(embedding_model=embedding_model)

    pairs = load_bird_pairs(bird_path)
    if max_pairs:
        pairs = pairs[:max_pairs]
    store.add_nl_sql_pairs(pairs)

    chunks = load_bird_schema_chunks(bird_path)
    store.add_schema_chunks(chunks)

    store.save(output_dir)
    return store


def build_index_from_both(
    spider_path: Optional[str],
    bird_path: Optional[str],
    output_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
    max_pairs: Optional[int] = None,
) -> FAISSVectorStore:
    """Build a combined FAISSVectorStore from Spider + BIRD."""
    store = FAISSVectorStore(embedding_model=embedding_model)

    all_pairs: List[Dict[str, Any]] = []
    all_chunks: List[Dict[str, Any]] = []

    if spider_path and os.path.isdir(spider_path):
        all_pairs.extend(load_spider_pairs(spider_path))
        all_chunks.extend(load_spider_schema_chunks(spider_path))

    if bird_path and os.path.isdir(bird_path):
        all_pairs.extend(load_bird_pairs(bird_path))
        all_chunks.extend(load_bird_schema_chunks(bird_path))

    if max_pairs:
        all_pairs = all_pairs[:max_pairs]

    store.add_nl_sql_pairs(all_pairs)
    store.add_schema_chunks(all_chunks)
    store.save(output_dir)
    return store


def build_index_from_custom(
    pairs: List[Dict[str, Any]],
    schema_chunks: List[Dict[str, Any]],
    output_dir: str,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> FAISSVectorStore:
    """
    Build a FAISSVectorStore from your own NL-SQL pairs and schema chunks.
    Useful when you want to use your own private database.

    Args:
        pairs         : list of {"question": ..., "sql": ..., "db_id": ...}
        schema_chunks : list of {"db_id": ..., "table": ..., "ddl": ...}
        output_dir    : where to save
    """
    store = FAISSVectorStore(embedding_model=embedding_model)
    store.add_nl_sql_pairs(pairs)
    store.add_schema_chunks(schema_chunks)
    store.save(output_dir)
    return store


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build FAISS index for NL2SQL RAG pipeline"
    )
    parser.add_argument("--spider_path", type=str, default=None,
                        help="Path to Spider dataset folder")
    parser.add_argument("--bird_path", type=str, default=None,
                        help="Path to BIRD dataset folder")
    parser.add_argument("--output_dir", type=str, default="./faiss_index",
                        help="Where to save the FAISS index")
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2",
                        help="Sentence-transformers model name")
    parser.add_argument("--max_pairs", type=int, default=None,
                        help="Limit number of pairs (for testing)")
    args = parser.parse_args()

    build_index_from_both(
        spider_path=args.spider_path,
        bird_path=args.bird_path,
        output_dir=args.output_dir,
        embedding_model=args.model,
        max_pairs=args.max_pairs,
    )
    print(f"\n✅ FAISS index saved to: {args.output_dir}")
