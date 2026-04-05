"""
cot_pipeline
============
Chain-of-Thought (CoT) Prompting for PremSQL NL2SQL.

Four strategies, one generator:
  "zero_shot"       — 1 call, structured reasoning in prompt
  "few_shot"        — 1 call, with worked CoT examples
  "structured"      — 4 sequential calls (DIN-SQL style)
  "self_consistent" — N calls + majority vote
  "auto"            — auto-picks based on query complexity

Quick start:
    from cot_pipeline import CoTText2SQLGenerator

    gen = CoTText2SQLGenerator(
        model_name="deepseek-coder:6.7b",
        db_path="./university.sqlite",
        strategy="auto",
    )
    result = gen.generate("Find the student with the highest GPA in each department")
    result.print_summary()

With RAG + CoT combined:
    gen = CoTText2SQLGenerator(
        model_name="deepseek-coder:6.7b",
        db_path="./university.sqlite",
        strategy="structured",
        faiss_index_dir="./faiss_index",   # from rag_pipeline
    )
"""

from .generator import CoTText2SQLGenerator, CoTGenerationResult
from .reasoner import CoTReasoner, CoTResult, CoTStep
from .prompts import (
    ZERO_SHOT_COT_PROMPT,
    FEW_SHOT_COT_PROMPT,
    STEP1_SCHEMA_LINKING_PROMPT,
    STEP2_QUERY_CLASSIFICATION_PROMPT,
    STEP3_SKELETON_PROMPT,
    STEP4_SQL_GENERATION_PROMPT,
    format_few_shot_cot_examples,
    DEFAULT_FEW_SHOT_COT_EXAMPLES,
)

__all__ = [
    "CoTText2SQLGenerator",
    "CoTGenerationResult",
    "CoTReasoner",
    "CoTResult",
    "CoTStep",
    "ZERO_SHOT_COT_PROMPT",
    "FEW_SHOT_COT_PROMPT",
    "STEP1_SCHEMA_LINKING_PROMPT",
    "STEP2_QUERY_CLASSIFICATION_PROMPT",
    "STEP3_SKELETON_PROMPT",
    "STEP4_SQL_GENERATION_PROMPT",
    "format_few_shot_cot_examples",
    "DEFAULT_FEW_SHOT_COT_EXAMPLES",
]
