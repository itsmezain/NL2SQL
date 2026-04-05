"""
rag_pipeline/build_index.py
-----------------------------
Build a FAISS index using PremSQL's dataset classes (Spider / BIRD).

This bridges PremSQL's HuggingFace-based dataset system with the
RAG pipeline's FAISS vector store.

Usage:
    # Build from Spider (downloads automatically from HuggingFace)
    python -m rag_pipeline.build_index --dataset spider --output_dir ./faiss_index

    # Build from BIRD
    python -m rag_pipeline.build_index --dataset bird --output_dir ./faiss_index

    # Quick test with max 100 pairs
    python -m rag_pipeline.build_index --dataset spider --output_dir ./faiss_index --max_pairs 100
"""

import os
import json
import sqlite3
import argparse
from typing import List, Dict, Any, Optional
from pathlib import Path

from .store import FAISSVectorStore
from .indexer import extract_schema_chunks_from_sqlite


def _load_pairs_from_premsql_dataset(dataset_obj) -> List[Dict[str, Any]]:
    """
    Extract NL-SQL pairs from a PremSQL dataset object.
    Works with SpiderUnifiedDataset, BirdDataset, DomainsDataset, etc.
    """
    pairs = []
    for i in range(len(dataset_obj)):
        item = dataset_obj[i]
        question = item.get("question", "")
        sql = item.get("SQL", item.get("query", ""))
        db_id = item.get("db_id", "")

        if question and sql:
            pairs.append({
                "question": question,
                "sql": sql,
                "db_id": db_id,
            })
    return pairs


def _extract_schema_from_premsql_dataset(dataset_obj) -> List[Dict[str, Any]]:
    """
    Extract schema chunks from the SQLite databases referenced by the dataset.
    """
    chunks = []
    seen_dbs = set()

    for i in range(len(dataset_obj)):
        item = dataset_obj[i]
        db_id = item.get("db_id", "")
        db_path = item.get("db_path", "")

        if not db_path or db_id in seen_dbs:
            continue

        if os.path.exists(db_path):
            seen_dbs.add(db_id)
            db_chunks = extract_schema_chunks_from_sqlite(db_path, db_id)
            chunks.extend(db_chunks)

    return chunks


def build_from_spider(
    output_dir: str,
    dataset_folder: str = "./data",
    embedding_model: str = "all-MiniLM-L6-v2",
    max_pairs: Optional[int] = None,
    split: str = "train",
) -> FAISSVectorStore:
    """
    Build FAISS index from Spider dataset using PremSQL's SpiderUnifiedDataset.
    Downloads automatically from HuggingFace if not already present.
    """
    from premsql.datasets.real.spider import SpiderUnifiedDataset

    print(f"[build_index] Loading Spider dataset (split={split})...")
    print(f"[build_index] Dataset folder: {dataset_folder}")
    print(f"[build_index] This will download from HuggingFace if not cached.")

    dataset = SpiderUnifiedDataset(split=split, dataset_folder=dataset_folder)

    # Need to call setup to populate db_path
    for content in dataset.dataset:
        content["db_path"] = str(
            Path(dataset.dataset_path)
            / dataset.database_folder_name
            / content["db_id"]
            / f"{content['db_id']}.sqlite"
        )
        if "query" in content and "SQL" not in content:
            content["SQL"] = content["query"]

    print(f"[build_index] Dataset loaded: {len(dataset)} entries")

    # Extract NL-SQL pairs
    pairs = _load_pairs_from_premsql_dataset(dataset)
    if max_pairs:
        pairs = pairs[:max_pairs]
    print(f"[build_index] NL-SQL pairs: {len(pairs)}")

    # Extract schema chunks
    chunks = _extract_schema_from_premsql_dataset(dataset)
    print(f"[build_index] Schema chunks: {len(chunks)}")

    # Build store
    store = FAISSVectorStore(embedding_model=embedding_model)
    store.add_nl_sql_pairs(pairs)
    store.add_schema_chunks(chunks)
    store.save(output_dir)

    print(f"[build_index] FAISS index saved to: {output_dir}")
    return store


def build_from_bird(
    output_dir: str,
    dataset_folder: str = "./data",
    embedding_model: str = "all-MiniLM-L6-v2",
    max_pairs: Optional[int] = None,
    split: str = "train",
) -> FAISSVectorStore:
    """
    Build FAISS index from BIRD dataset using PremSQL's BirdDataset.
    """
    from premsql.datasets.real.bird import BirdDataset

    print(f"[build_index] Loading BIRD dataset (split={split})...")
    dataset = BirdDataset(split=split, dataset_folder=dataset_folder)

    for content in dataset.dataset:
        db_folder_name = "train_databases" if split == "train" else "dev_databases"
        content["db_path"] = str(
            Path(dataset.dataset_path)
            / db_folder_name
            / content["db_id"]
            / f"{content['db_id']}.sqlite"
        )

    print(f"[build_index] Dataset loaded: {len(dataset)} entries")

    pairs = _load_pairs_from_premsql_dataset(dataset)
    if max_pairs:
        pairs = pairs[:max_pairs]
    print(f"[build_index] NL-SQL pairs: {len(pairs)}")

    chunks = _extract_schema_from_premsql_dataset(dataset)
    print(f"[build_index] Schema chunks: {len(chunks)}")

    store = FAISSVectorStore(embedding_model=embedding_model)
    store.add_nl_sql_pairs(pairs)
    store.add_schema_chunks(chunks)
    store.save(output_dir)

    print(f"[build_index] FAISS index saved to: {output_dir}")
    return store


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build FAISS index from PremSQL datasets"
    )
    parser.add_argument(
        "--dataset", type=str, default="spider",
        choices=["spider", "bird"],
        help="Which dataset to use"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./faiss_index",
        help="Where to save the FAISS index"
    )
    parser.add_argument(
        "--data_folder", type=str, default="./data",
        help="Dataset download/cache folder"
    )
    parser.add_argument(
        "--model", type=str, default="all-MiniLM-L6-v2",
        help="Sentence-transformers model"
    )
    parser.add_argument(
        "--max_pairs", type=int, default=None,
        help="Limit pairs for quick testing"
    )
    parser.add_argument(
        "--split", type=str, default="train",
        choices=["train", "validation"],
        help="Dataset split to index"
    )
    args = parser.parse_args()

    if args.dataset == "spider":
        build_from_spider(
            output_dir=args.output_dir,
            dataset_folder=args.data_folder,
            embedding_model=args.model,
            max_pairs=args.max_pairs,
            split=args.split,
        )
    elif args.dataset == "bird":
        build_from_bird(
            output_dir=args.output_dir,
            dataset_folder=args.data_folder,
            embedding_model=args.model,
            max_pairs=args.max_pairs,
            split=args.split,
        )

    print("Done!")
