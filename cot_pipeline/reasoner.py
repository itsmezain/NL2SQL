"""
cot_pipeline/reasoner.py
-------------------------
Chain-of-Thought Reasoning Engine.

Orchestrates the CoT strategies defined in prompts.py.
Each strategy is a method that:
  - Accepts: question + schema + optional few-shot examples
  - Returns: CoTResult (reasoning trace + final SQL)

Strategies:
  reason_zero_shot()    → 1 LLM call, structured reasoning in prompt
  reason_few_shot()     → 1 LLM call, with worked CoT examples
  reason_structured()   → 4 sequential LLM calls (DIN-SQL style)
  reason_self_consistent() → N calls, majority-vote SQL selection
"""

import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from .prompts import (
    ZERO_SHOT_COT_PROMPT,
    FEW_SHOT_COT_PROMPT,
    STEP1_SCHEMA_LINKING_PROMPT,
    STEP2_QUERY_CLASSIFICATION_PROMPT,
    STEP3_SKELETON_PROMPT,
    STEP4_SQL_GENERATION_PROMPT,
    SELF_CONSISTENCY_VARIATION_PROMPT,
    format_few_shot_cot_examples,
    DEFAULT_FEW_SHOT_COT_EXAMPLES,
)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CoTStep:
    """One step in the structured CoT reasoning chain."""
    step_name: str
    prompt: str
    raw_output: str
    parsed_output: Dict[str, str] = field(default_factory=dict)


@dataclass
class CoTResult:
    """Complete output from a CoT reasoning call."""
    question: str
    strategy: str                          # "zero_shot" | "few_shot" | "structured" | "self_consistent"
    final_sql: str                         # the final SQL query
    reasoning_trace: str                   # full reasoning extracted from LLM output
    steps: List[CoTStep] = field(default_factory=list)   # for structured CoT
    candidates: List[str] = field(default_factory=list)  # for self-consistency
    latency_seconds: float = 0.0
    num_llm_calls: int = 0


# ---------------------------------------------------------------------------
# SQL extraction helpers
# ---------------------------------------------------------------------------

def _extract_sql_from_output(text: str) -> str:
    """
    Extract the SQL query from LLM output.

    Handles cases where the model:
    - Outputs reasoning in <reasoning> tags then SQL
    - Outputs "SQL:" prefix
    - Outputs just raw SQL
    - Wraps in markdown fences
    """
    if not text:
        return ""

    # Remove markdown fences
    text = re.sub(r"```sql\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*", "", text)

    # If there's a </reasoning> tag, take everything after it
    if "</reasoning>" in text:
        text = text.split("</reasoning>")[-1].strip()

    # If there's a "# SQL:" or "SQL:" line, take what follows
    sql_match = re.search(r"(?:^|\n)(?:#\s*)?(?:Final\s+)?SQL\s*:\s*\n?(.+?)(?:\n\n|$)",
                          text, re.IGNORECASE | re.DOTALL)
    if sql_match:
        return sql_match.group(1).strip()

    # Take the last non-empty line that looks like SQL
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        if any(kw in line.upper() for kw in ["SELECT", "INSERT", "UPDATE", "DELETE", "WITH"]):
            return line

    # Fallback: return cleaned text
    return text.strip().split(";")[0].strip()


def _extract_reasoning_from_output(text: str) -> str:
    """Extract the <reasoning> block from LLM output."""
    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # If no tags, return everything before the SQL line
    if "SQL:" in text:
        return text.split("SQL:")[0].strip()
    return text.strip()


def _extract_field(text: str, field_name: str) -> str:
    """Extract a labelled field from structured LLM output (e.g. 'Query Type: ...')."""
    pattern = rf"^{re.escape(field_name)}\s*:\s*(.+)$"
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else ""


def _majority_vote(sqls: List[str]) -> str:
    """
    Select the most common SQL from a list of candidates.
    Normalises whitespace before comparison.
    """
    if not sqls:
        return ""
    normalised = [re.sub(r"\s+", " ", s.upper().strip()) for s in sqls]
    counts: Dict[str, int] = {}
    for norm, orig in zip(normalised, sqls):
        if norm not in counts:
            counts[norm] = {"count": 0, "original": orig}
        counts[norm]["count"] += 1
    best = max(counts.values(), key=lambda x: x["count"])
    return best["original"]


# ---------------------------------------------------------------------------
# CoT Reasoner
# ---------------------------------------------------------------------------

class CoTReasoner:
    """
    Orchestrates Chain-of-Thought reasoning strategies for NL2SQL.

    Works with any LLM backend that implements a `generate(prompt, **kwargs) -> str` interface.
    The _OllamaClient from generator.py satisfies this interface.
    """

    def __init__(
        self,
        llm,                              # any object with .generate(prompt) -> str
        temperature_reason: float = 0.3,  # slightly higher for reasoning (more exploratory)
        temperature_sql: float = 0.0,     # deterministic for final SQL
        max_tokens_reason: int = 600,
        max_tokens_sql: int = 300,
    ):
        """
        Args:
            llm              : LLM client with a .generate(prompt, temperature, max_tokens) method
            temperature_reason: sampling temp for reasoning steps (higher = more creative)
            temperature_sql   : sampling temp for final SQL (lower = more deterministic)
            max_tokens_reason : max tokens for reasoning steps
            max_tokens_sql    : max tokens for the final SQL output
        """
        self.llm = llm
        self.temperature_reason = temperature_reason
        self.temperature_sql = temperature_sql
        self.max_tokens_reason = max_tokens_reason
        self.max_tokens_sql = max_tokens_sql

    # -----------------------------------------------------------------------
    # Strategy 1: Zero-Shot CoT
    # -----------------------------------------------------------------------

    def reason_zero_shot(
        self,
        question: str,
        schemas: str,
        additional_knowledge: str = "",
        few_shot_examples: str = "",
    ) -> CoTResult:
        """
        Zero-shot CoT: single LLM call with structured reasoning instructions.

        Best for: simple to medium queries.
        Pros:  fast (1 call), no example annotations needed.
        Cons:  model must self-guide the reasoning without examples.
        """
        t0 = time.time()

        prompt = ZERO_SHOT_COT_PROMPT.format(
            schemas=schemas,
            additional_knowledge=additional_knowledge or "",
            few_shot_examples=few_shot_examples or "",
            question=question,
        )

        raw_output = self.llm.generate(
            prompt,
            temperature=self.temperature_reason,
            max_tokens=self.max_tokens_reason + self.max_tokens_sql,
        )

        reasoning = _extract_reasoning_from_output(raw_output)
        sql = _extract_sql_from_output(raw_output)

        return CoTResult(
            question=question,
            strategy="zero_shot",
            final_sql=sql,
            reasoning_trace=reasoning,
            steps=[CoTStep("zero_shot", prompt, raw_output)],
            latency_seconds=round(time.time() - t0, 2),
            num_llm_calls=1,
        )

    # -----------------------------------------------------------------------
    # Strategy 2: Few-Shot CoT
    # -----------------------------------------------------------------------

    def reason_few_shot(
        self,
        question: str,
        schemas: str,
        additional_knowledge: str = "",
        cot_examples: Optional[List[Dict]] = None,
    ) -> CoTResult:
        """
        Few-shot CoT: single LLM call with annotated worked examples.

        Best for: when you have good domain-specific CoT examples.
        Pros:  model sees complete reasoning chains, strong for standard patterns.
        Cons:  longer prompt; example quality matters a lot.

        Args:
            cot_examples : list of dicts matching FEW_SHOT_COT_EXAMPLE_TEMPLATE fields.
                           Defaults to DEFAULT_FEW_SHOT_COT_EXAMPLES.
        """
        t0 = time.time()

        examples_str = format_few_shot_cot_examples(cot_examples or DEFAULT_FEW_SHOT_COT_EXAMPLES)

        prompt = FEW_SHOT_COT_PROMPT.format(
            schemas=schemas,
            additional_knowledge=additional_knowledge or "",
            few_shot_cot_examples=examples_str,
            question=question,
        )

        raw_output = self.llm.generate(
            prompt,
            temperature=self.temperature_reason,
            max_tokens=self.max_tokens_reason + self.max_tokens_sql,
        )

        reasoning = _extract_reasoning_from_output(raw_output)
        sql = _extract_sql_from_output(raw_output)

        return CoTResult(
            question=question,
            strategy="few_shot",
            final_sql=sql,
            reasoning_trace=reasoning,
            steps=[CoTStep("few_shot_cot", prompt, raw_output)],
            latency_seconds=round(time.time() - t0, 2),
            num_llm_calls=1,
        )

    # -----------------------------------------------------------------------
    # Strategy 3: Structured CoT (DIN-SQL style, 4 sequential calls)
    # -----------------------------------------------------------------------

    def reason_structured(
        self,
        question: str,
        schemas: str,
        additional_knowledge: str = "",
    ) -> CoTResult:
        """
        Structured CoT: 4 sequential LLM calls, each solving one sub-task.

        Sub-tasks:
          1. Schema Linking    → which tables/columns are needed?
          2. Query Classification → what SQL type? what clauses?
          3. Skeleton Building → SQL structure with placeholders
          4. SQL Generation    → fill placeholders → final SQL

        Best for: complex multi-table queries, nested subqueries, aggregations.
        Pros:  highest accuracy on hard queries; each step is checkable.
        Cons:  4× LLM calls = higher latency.
        """
        t0 = time.time()
        steps = []

        # --- Step 1: Schema Linking ---
        s1_prompt = STEP1_SCHEMA_LINKING_PROMPT.format(
            schemas=schemas,
            question=question,
        )
        s1_raw = self.llm.generate(
            s1_prompt,
            temperature=self.temperature_reason,
            max_tokens=self.max_tokens_reason,
        )
        steps.append(CoTStep(
            step_name="schema_linking",
            prompt=s1_prompt,
            raw_output=s1_raw,
            parsed_output={
                "tables": _extract_field(s1_raw, "Relevant Tables"),
                "columns": _extract_field(s1_raw, "Relevant Columns"),
                "join_path": _extract_field(s1_raw, "Join Path"),
                "reasoning": _extract_field(s1_raw, "Reasoning"),
            },
        ))

        # --- Step 2: Query Classification ---
        s2_prompt = STEP2_QUERY_CLASSIFICATION_PROMPT.format(
            question=question,
            schema_linking_result=s1_raw,
            schemas=schemas,
        )
        s2_raw = self.llm.generate(
            s2_prompt,
            temperature=self.temperature_reason,
            max_tokens=self.max_tokens_reason,
        )
        steps.append(CoTStep(
            step_name="query_classification",
            prompt=s2_prompt,
            raw_output=s2_raw,
            parsed_output={
                "query_type": _extract_field(s2_raw, "Query Type"),
                "clauses": _extract_field(s2_raw, "Clauses Needed"),
                "aggregation": _extract_field(s2_raw, "Aggregation Function"),
                "subquery": _extract_field(s2_raw, "Subquery Needed"),
            },
        ))

        # --- Step 3: SQL Skeleton ---
        s3_prompt = STEP3_SKELETON_PROMPT.format(
            question=question,
            schema_linking_result=s1_raw,
            classification_result=s2_raw,
            schemas=schemas,
        )
        s3_raw = self.llm.generate(
            s3_prompt,
            temperature=self.temperature_reason,
            max_tokens=self.max_tokens_reason,
        )
        steps.append(CoTStep(
            step_name="skeleton_building",
            prompt=s3_prompt,
            raw_output=s3_raw,
        ))

        # --- Step 4: Final SQL Generation ---
        s4_prompt = STEP4_SQL_GENERATION_PROMPT.format(
            question=question,
            schemas=schemas,
            schema_linking_result=s1_raw,
            classification_result=s2_raw,
            skeleton=s3_raw.strip(),
        )
        s4_raw = self.llm.generate(
            s4_prompt,
            temperature=self.temperature_sql,   # deterministic for final SQL
            max_tokens=self.max_tokens_sql,
        )
        sql = _extract_sql_from_output(s4_raw)
        steps.append(CoTStep(
            step_name="sql_generation",
            prompt=s4_prompt,
            raw_output=s4_raw,
        ))

        # Build full reasoning trace for logging
        reasoning_trace = (
            f"=== Step 1: Schema Linking ===\n{s1_raw}\n\n"
            f"=== Step 2: Query Classification ===\n{s2_raw}\n\n"
            f"=== Step 3: SQL Skeleton ===\n{s3_raw}\n\n"
            f"=== Step 4: Final SQL ===\n{s4_raw}"
        )

        return CoTResult(
            question=question,
            strategy="structured",
            final_sql=sql,
            reasoning_trace=reasoning_trace,
            steps=steps,
            latency_seconds=round(time.time() - t0, 2),
            num_llm_calls=4,
        )

    # -----------------------------------------------------------------------
    # Strategy 4: Self-Consistency CoT
    # -----------------------------------------------------------------------

    def reason_self_consistent(
        self,
        question: str,
        schemas: str,
        additional_knowledge: str = "",
        few_shot_examples: str = "",
        n_samples: int = 3,
    ) -> CoTResult:
        """
        Self-Consistency CoT: generate N independent reasoning paths,
        then select the SQL that appears most often (majority vote).

        Best for: ambiguous queries where the correct SQL is uncertain.
        Pros:  higher reliability; catches random model errors.
        Cons:  N× LLM calls; slower.

        Args:
            n_samples : number of independent reasoning paths to generate.
                        3–5 is a good range. More = better but slower.
        """
        t0 = time.time()
        candidates = []
        steps = []

        for i in range(1, n_samples + 1):
            prompt = SELF_CONSISTENCY_VARIATION_PROMPT.format(
                schemas=schemas,
                additional_knowledge=additional_knowledge or "",
                few_shot_examples=few_shot_examples or "",
                question=question,
                attempt_n=i,
                total_attempts=n_samples,
            )
            # Use slightly different temperatures to get diverse outputs
            temp = self.temperature_reason + (i - 1) * 0.1
            raw_output = self.llm.generate(
                prompt,
                temperature=min(temp, 0.7),
                max_tokens=self.max_tokens_reason + self.max_tokens_sql,
            )
            sql = _extract_sql_from_output(raw_output)
            candidates.append(sql)
            steps.append(CoTStep(
                step_name=f"sample_{i}",
                prompt=prompt,
                raw_output=raw_output,
                parsed_output={"sql": sql},
            ))

        final_sql = _majority_vote(candidates)

        reasoning_trace = "\n\n".join(
            f"--- Sample {i+1} ---\n{s.raw_output}"
            for i, s in enumerate(steps)
        )
        reasoning_trace += f"\n\n--- Majority Vote Result ---\n{final_sql}"

        return CoTResult(
            question=question,
            strategy="self_consistent",
            final_sql=final_sql,
            reasoning_trace=reasoning_trace,
            steps=steps,
            candidates=candidates,
            latency_seconds=round(time.time() - t0, 2),
            num_llm_calls=n_samples,
        )

    # -----------------------------------------------------------------------
    # Convenience: auto-select strategy based on query complexity
    # -----------------------------------------------------------------------

    def reason_auto(
        self,
        question: str,
        schemas: str,
        additional_knowledge: str = "",
        few_shot_examples: str = "",
    ) -> CoTResult:
        """
        Automatically choose the CoT strategy based on detected query complexity.

        Heuristics (fast keyword scan before LLM call):
          - Simple queries  → zero_shot  (fast, 1 call)
          - Multi-table     → few_shot   (1 call, guided by examples)
          - Complex/nested  → structured (4 calls, highest accuracy)

        This lets you call one method for all queries and get good results
        without manually picking a strategy.
        """
        q_lower = question.lower()

        # Complexity signals
        multi_table_signals = ["join", "and the", "along with", "together with",
                               "for each", "per", "between"]
        complex_signals = ["highest", "lowest", "most", "least", "top", "bottom",
                           "except", "not in", "other than", "compared to",
                           "greater than", "more than", "average", "total", "rank"]
        aggregation_signals = ["how many", "count", "sum", "average", "total",
                               "max", "min", "number of"]

        is_complex = any(s in q_lower for s in complex_signals)
        is_multi_table = any(s in q_lower for s in multi_table_signals)
        is_aggregation = any(s in q_lower for s in aggregation_signals)

        # Decision tree
        if is_complex or (is_multi_table and is_aggregation):
            strategy = "structured"
        elif is_multi_table or is_aggregation:
            strategy = "few_shot"
        else:
            strategy = "zero_shot"

        print(f"[CoTReasoner] Auto-selected strategy: {strategy}")

        if strategy == "structured":
            return self.reason_structured(question, schemas, additional_knowledge)
        elif strategy == "few_shot":
            return self.reason_few_shot(question, schemas, additional_knowledge)
        else:
            return self.reason_zero_shot(question, schemas, additional_knowledge,
                                         few_shot_examples)
