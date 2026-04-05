"""
rag_pipeline/prompt.py
-----------------------
RAG-Augmented Prompt Builder.

Mirrors the P3.1 "Prompt Builder" block in the synopsis Level-2 DFD.

Takes a RetrievalResult and constructs a structured prompt that includes:
  - Full database schema DDL
  - Semantically retrieved schema chunks (highlighted relevant tables)
  - Few-shot NL-SQL demonstration examples
  - The user's actual question

The prompt format is compatible with PremSQL's existing BASE_TEXT2SQL_PROMPT
convention, so it can be passed directly to Text2SQLGeneratorOllama.
"""

from typing import Optional
from .retriever import RetrievalResult


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# Base instruction block (same style as PremSQL's BASE_TEXT2SQL_PROMPT)
_BASE_INSTRUCTION = """# Follow these instructions:
You will be given the schema of a relational database and a natural language question.
Your job is to write a correct, executable SQL query that answers the question.

Rules:
1. Do NOT add ``` at the start or end of the query.
2. Do NOT include any explanation — output ONLY the SQL query.
3. Use only the tables and columns that exist in the given schema.
4. If a JOIN is needed, use the correct foreign key relationships.
5. Use aliases where necessary for clarity.
6. The schema below IS the dataset. When the user asks "what is in this dataset", "show me the data", "what tables exist", or any exploratory question, write a SQL query that answers it. For example:
   - "what is in this dataset?" → SELECT name FROM sqlite_master WHERE type='table'
   - "show me some data" → SELECT * FROM <first_table> LIMIT 10
   - "describe the students table" → SELECT * FROM students LIMIT 5
7. NEVER refuse to write SQL. Always generate a valid SQL query, even for vague questions. Pick the most relevant table from the schema and query it.
8. If the question is ambiguous, select data from ALL tables using the first table in the schema."""


_SCHEMA_SECTION = """
# Database Schema
The following are the CREATE TABLE statements for the database "{db_id}":

{ddl}"""


_RELEVANT_TABLES_SECTION = """
# Most Relevant Tables for This Query
The following tables are most likely needed to answer the question:

{relevant_ddls}"""


_FEW_SHOT_SECTION = """
# Similar Example Queries
Here are similar questions and their correct SQL queries for reference:

{examples}"""


_QUESTION_SECTION = """
# Question
{question}

# SQL Query"""


# ---------------------------------------------------------------------------
# Builder class
# ---------------------------------------------------------------------------

class RAGPromptBuilder:
    """
    Constructs the final RAG-augmented prompt from a RetrievalResult.

    Three modes (set include_* flags):
      - Full RAG    : schema + relevant chunks + few-shot + question
      - Schema only : schema + relevant chunks + question  (no few-shot)
      - Minimal     : schema + question  (baseline, no RAG)
    """

    def __init__(
        self,
        include_full_schema: bool = True,
        include_relevant_chunks: bool = True,
        include_few_shot: bool = True,
        max_schema_chars: int = 6000,
        max_example_sql_chars: int = 300,
    ):
        """
        Args:
            include_full_schema      : include all CREATE TABLE statements
            include_relevant_chunks  : highlight the FAISS-retrieved relevant tables
            include_few_shot         : inject retrieved NL-SQL examples
            max_schema_chars         : truncate full schema if it exceeds this (LLM context)
            max_example_sql_chars    : truncate long example SQLs
        """
        self.include_full_schema = include_full_schema
        self.include_relevant_chunks = include_relevant_chunks
        self.include_few_shot = include_few_shot
        self.max_schema_chars = max_schema_chars
        self.max_example_sql_chars = max_example_sql_chars

    def build(self, retrieval: RetrievalResult) -> str:
        """
        Build the complete prompt string.

        Args:
            retrieval : output from SchemaRAGRetriever.retrieve()
        Returns:
            Fully formatted prompt string ready for the LLM.
        """
        parts = [_BASE_INSTRUCTION]

        # 1. Full database schema
        if self.include_full_schema and retrieval.full_schema_ddl:
            ddl = retrieval.full_schema_ddl
            if len(ddl) > self.max_schema_chars:
                ddl = ddl[:self.max_schema_chars] + "\n-- [schema truncated for context limit]"
            parts.append(_SCHEMA_SECTION.format(
                db_id=retrieval.db_id or "target_database",
                ddl=ddl,
            ))

        # 2. Relevant schema chunks from FAISS (highlighted tables)
        if self.include_relevant_chunks and retrieval.relevant_schema_chunks:
            relevant_ddls = self._format_relevant_chunks(retrieval)
            if relevant_ddls:
                parts.append(_RELEVANT_TABLES_SECTION.format(
                    relevant_ddls=relevant_ddls
                ))

        # 3. Few-shot examples
        if self.include_few_shot and retrieval.few_shot_examples:
            examples_text = self._format_few_shot(retrieval)
            if examples_text:
                parts.append(_FEW_SHOT_SECTION.format(examples=examples_text))

        # 4. The actual question
        parts.append(_QUESTION_SECTION.format(question=retrieval.query))

        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    def _format_relevant_chunks(self, retrieval: RetrievalResult) -> str:
        """Format the retrieved schema chunks, deduplicated by table."""
        seen_tables = set()
        lines = []
        for chunk in retrieval.relevant_schema_chunks:
            key = f"{chunk.db_id}::{chunk.table}"
            if key in seen_tables:
                continue
            seen_tables.add(key)
            lines.append(chunk.ddl)
        return "\n\n".join(lines)

    def _format_few_shot(self, retrieval: RetrievalResult) -> str:
        """Format few-shot examples as numbered Q&A pairs."""
        formatted = []
        for i, ex in enumerate(retrieval.few_shot_examples, 1):
            sql = ex.sql
            if len(sql) > self.max_example_sql_chars:
                sql = sql[:self.max_example_sql_chars] + " -- [truncated]"
            formatted.append(
                f"Example {i}:\n"
                f"  Question : {ex.question}\n"
                f"  SQL      : {sql}"
            )
        return "\n\n".join(formatted)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def build_rag_prompt(
    retrieval: RetrievalResult,
    include_full_schema: bool = True,
    include_relevant_chunks: bool = True,
    include_few_shot: bool = True,
) -> str:
    """
    Quick one-liner to build a RAG prompt without instantiating the builder.

    Example:
        prompt = build_rag_prompt(retrieval_result)
    """
    builder = RAGPromptBuilder(
        include_full_schema=include_full_schema,
        include_relevant_chunks=include_relevant_chunks,
        include_few_shot=include_few_shot,
    )
    return builder.build(retrieval)
