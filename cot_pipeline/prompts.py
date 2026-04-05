"""
cot_pipeline/prompts.py
-----------------------
All Chain-of-Thought prompt templates for NL2SQL.

Three strategies are implemented, each based on research:

1. ZERO-SHOT CoT  — "Let's think step by step"
   Adds structured reasoning steps to a single prompt.
   Source: Kojima et al. (2022) "Large Language Models are Zero-Shot Reasoners"

2. FEW-SHOT CoT   — Annotated examples with full reasoning chains
   The model sees complete worked examples before answering.
   Source: Wei et al. (2022) "Chain-of-Thought Prompting Elicits Reasoning in LLMs"

3. STRUCTURED CoT — Decomposed subtask prompting (DIN-SQL style)
   Breaks the problem into 4 explicit sub-steps called sequentially:
     Step 1: Schema Linking   → which tables/columns are relevant?
     Step 2: Query Classification → what SQL type is needed?
     Step 3: Query Skeleton   → build the clause structure
     Step 4: SQL Generation   → produce the final SQL
   Source: Pourreza & Rafiei (NeurIPS 2023) "DIN-SQL"

PremSQL's BASE_TEXT2SQL_PROMPT already has:
  {schemas}, {additional_knowledge}, {few_shot_examples}, {question}

Our CoT templates extend this by injecting the reasoning chain into the
prompt BEFORE the final "# SQL:" output line, so it's fully compatible.
"""

# =============================================================================
# STRATEGY 1 — ZERO-SHOT CoT
# =============================================================================
# Inserts "Let's think step by step" reasoning instructions directly.
# Cheapest: single LLM call. Good for simple-to-medium queries.

ZERO_SHOT_COT_PROMPT = """# Follow these instructions:
You will be given the schema of a relational database and a natural language question.
Your task is to reason step by step and then write the correct SQL query.

Rules:
1. Do NOT add ``` at start or end of the query.
2. Output your reasoning inside <reasoning> tags, then output ONLY the SQL after the tags.
3. Use only tables and columns that exist in the given schema.
4. End your reasoning with the final SQL on its own line after </reasoning>.

# Database Schema:
{schemas}

{additional_knowledge}

{few_shot_examples}

# Question: {question}

# Let's think step by step:

<reasoning>
Step 1 — Identify relevant tables:
  Look at the question and identify which tables from the schema are needed.

Step 2 — Identify relevant columns:
  For each identified table, select the columns that map to the question's intent.

Step 3 — Determine JOIN conditions:
  If more than one table is needed, identify the foreign key relationships to join them.

Step 4 — Identify filters and conditions:
  Translate any WHERE, HAVING, ORDER BY, LIMIT conditions from the question.

Step 5 — Determine aggregation:
  Check if the question asks for COUNT, SUM, AVG, MAX, MIN, or GROUP BY.

Step 6 — Write the SQL:
  Now combine the above into a complete, correct SQL query.
</reasoning>

# SQL:"""


# =============================================================================
# STRATEGY 2 — FEW-SHOT CoT
# =============================================================================
# Provides worked examples where both the reasoning AND the SQL are shown.
# Each example follows the same 6-step reasoning format.
# The model learns the pattern from examples and applies it to the new question.

FEW_SHOT_COT_EXAMPLE_TEMPLATE = """
Example {n}:
Question: {question}

<reasoning>
Step 1 — Relevant tables  : {tables}
Step 2 — Relevant columns : {columns}
Step 3 — JOIN conditions  : {joins}
Step 4 — Filters          : {filters}
Step 5 — Aggregation      : {aggregation}
Step 6 — SQL construction : {construction}
</reasoning>

SQL: {sql}
"""

FEW_SHOT_COT_PROMPT = """# Follow these instructions:
You will be given schemas of tables of a database and a question.
Study the worked examples below carefully — each shows the reasoning process
that leads to the correct SQL. Then apply the same process to the final question.

Rules:
1. Do NOT add ``` at start or end of the query.
2. Show your reasoning inside <reasoning> tags before outputting the SQL.
3. Output ONLY the SQL after </reasoning>.

# Database Schema:
{schemas}

{additional_knowledge}

# Worked Examples (with reasoning):
{few_shot_cot_examples}

# Now answer this question using the same reasoning process:
Question: {question}

<reasoning>
Step 1 — Relevant tables  :
Step 2 — Relevant columns :
Step 3 — JOIN conditions  :
Step 4 — Filters          :
Step 5 — Aggregation      :
Step 6 — SQL construction :
</reasoning>

# SQL:"""


# =============================================================================
# STRATEGY 3 — STRUCTURED CoT  (DIN-SQL decomposition)
# =============================================================================
# The problem is broken into 4 sequential subtasks.
# Each subtask is a SEPARATE LLM call.
# The output of each call feeds into the next prompt.
# This is the most powerful strategy for complex multi-table queries.
#
# Call sequence:
#   STEP1_SCHEMA_LINKING_PROMPT
#       ↓  (output: linked tables + columns)
#   STEP2_QUERY_CLASSIFICATION_PROMPT
#       ↓  (output: query type + clause plan)
#   STEP3_SKELETON_PROMPT
#       ↓  (output: SQL skeleton with placeholders)
#   STEP4_SQL_GENERATION_PROMPT
#       ↓  (output: final executable SQL)

# --- Sub-prompt 1: Schema Linking ---
STEP1_SCHEMA_LINKING_PROMPT = """# Task: Schema Linking

Given the database schema and the question below, identify which tables and columns
are needed to answer the question.

Think carefully:
- Read every table in the schema.
- Match keywords in the question to table names and column names.
- Consider synonyms (e.g. "grade" might map to a "score" column).
- Include any tables needed for JOIN paths, even if not directly mentioned.

# Database Schema:
{schemas}

# Question: {question}

# Output your analysis in this exact format:
Relevant Tables: <comma-separated list of table names>
Relevant Columns: <table.column pairs, e.g. students.name, enrollments.grade>
Join Path: <describe how tables connect via foreign keys, or "None" if single table>
Reasoning: <one sentence explaining your choices>"""


# --- Sub-prompt 2: Query Classification ---
STEP2_QUERY_CLASSIFICATION_PROMPT = """# Task: Query Classification

Given the question and the schema linking result below, classify the SQL query
and determine which SQL clauses are needed.

# Question: {question}

# Schema Linking Result:
{schema_linking_result}

# Database Schema:
{schemas}

# Classification Options:
- SIMPLE_SELECT   : single table, no aggregation, no join
- SINGLE_JOIN     : two or more tables joined, no aggregation
- AGGREGATION     : COUNT / SUM / AVG / MIN / MAX, possibly with GROUP BY
- COMPLEX_JOIN    : multi-table join WITH aggregation
- NESTED_SUBQUERY : requires a subquery (e.g. "the student with the highest...")
- SET_OPERATION   : UNION / INTERSECT / EXCEPT

# Output your analysis in this exact format:
Query Type: <one of the options above>
Clauses Needed: <comma-separated list: SELECT, FROM, JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT>
Aggregation Function: <COUNT/SUM/AVG/MIN/MAX or None>
Subquery Needed: <Yes / No>
Reasoning: <one sentence>"""


# --- Sub-prompt 3: Query Skeleton ---
STEP3_SKELETON_PROMPT = """# Task: SQL Skeleton Construction

Build a SQL skeleton (template) for the query.
Use <COLUMN>, <TABLE>, <CONDITION>, <VALUE> as placeholders where exact
values will be filled in the next step.

# Question: {question}

# Schema Linking Result:
{schema_linking_result}

# Query Classification Result:
{classification_result}

# Database Schema:
{schemas}

# Rules:
- Write a structurally correct SQL skeleton.
- Use placeholder tokens like <COLUMN>, <VALUE>, <CONDITION>.
- Do NOT guess column names — only use names that appear in the schema.
- Include all clauses identified in the classification step.

# SQL Skeleton:"""


# --- Sub-prompt 4: Final SQL Generation ---
STEP4_SQL_GENERATION_PROMPT = """# Task: Final SQL Generation

Fill in the SQL skeleton with the correct column names, values, and conditions
from the schema to produce the final executable SQL query.

# Question: {question}

# Database Schema:
{schemas}

# Schema Linking Result:
{schema_linking_result}

# Query Classification:
{classification_result}

# SQL Skeleton:
{skeleton}

# Rules:
1. Do NOT add ``` at start or end of the query.
2. Replace all placeholders with real values from the schema.
3. Ensure all column names exist in the schema — double-check before writing.
4. The query must be executable as-is on the database.
5. Output ONLY the final SQL query, nothing else.

# Final SQL:"""


# =============================================================================
# Self-Consistency CoT (wrapper strategy)
# =============================================================================
# Generate N independent reasoning paths and pick the most common SQL output.
# Used with any of the above strategies.
# Not a new prompt template — handled in the reasoner logic.

SELF_CONSISTENCY_VARIATION_PROMPT = """# Follow these instructions:
You will be given the schema of a relational database and a question.
Reason step by step and write the SQL. This is attempt {attempt_n} of {total_attempts}.
Be thorough and careful.

# Database Schema:
{schemas}

{additional_knowledge}

{few_shot_examples}

# Question: {question}

# Reasoning (step by step):
1. Which tables are needed?
2. Which columns are needed?
3. Are JOINs required? If so, which tables and on which keys?
4. Are any filters (WHERE/HAVING) needed?
5. Is aggregation (GROUP BY / COUNT etc.) needed?
6. Write the final SQL.

# SQL:"""


# =============================================================================
# Helper: Built-in few-shot CoT examples
# =============================================================================
# These are domain-agnostic examples that work as default few-shot demonstrations.
# They follow the 6-step reasoning format used in FEW_SHOT_COT_PROMPT.

DEFAULT_FEW_SHOT_COT_EXAMPLES = [
    {
        "question": "How many students are enrolled in each department?",
        "tables": "students",
        "columns": "students.department, students.student_id",
        "joins": "None — single table",
        "filters": "None",
        "aggregation": "COUNT(student_id) grouped by department",
        "construction": "SELECT with GROUP BY department, COUNT aggregate",
        "sql": "SELECT department, COUNT(student_id) AS student_count FROM students GROUP BY department",
    },
    {
        "question": "List the names of students who got an A grade in any course",
        "tables": "students, enrollments",
        "columns": "students.name, enrollments.grade, enrollments.student_id",
        "joins": "students.student_id = enrollments.student_id",
        "filters": "WHERE enrollments.grade = 'A'",
        "aggregation": "None",
        "construction": "INNER JOIN students with enrollments on student_id, filter grade = A",
        "sql": "SELECT DISTINCT s.name FROM students s JOIN enrollments e ON s.student_id = e.student_id WHERE e.grade = 'A'",
    },
    {
        "question": "Find the department with the highest average GPA",
        "tables": "students",
        "columns": "students.department, students.gpa",
        "joins": "None — single table",
        "filters": "None",
        "aggregation": "AVG(gpa) grouped by department, ORDER BY DESC LIMIT 1",
        "construction": "SELECT with GROUP BY, AVG aggregate, ORDER BY avg_gpa DESC LIMIT 1",
        "sql": "SELECT department, AVG(gpa) AS avg_gpa FROM students GROUP BY department ORDER BY avg_gpa DESC LIMIT 1",
    },
]


def format_few_shot_cot_examples(examples: list = None) -> str:
    """
    Format a list of CoT few-shot example dicts into the string format
    used by FEW_SHOT_COT_PROMPT.

    Args:
        examples : list of dicts with keys matching FEW_SHOT_COT_EXAMPLE_TEMPLATE.
                   Defaults to DEFAULT_FEW_SHOT_COT_EXAMPLES.
    Returns:
        Formatted string ready to insert into FEW_SHOT_COT_PROMPT.
    """
    if examples is None:
        examples = DEFAULT_FEW_SHOT_COT_EXAMPLES

    formatted = []
    for i, ex in enumerate(examples, 1):
        formatted.append(FEW_SHOT_COT_EXAMPLE_TEMPLATE.format(
            n=i,
            question=ex["question"],
            tables=ex["tables"],
            columns=ex["columns"],
            joins=ex["joins"],
            filters=ex["filters"],
            aggregation=ex["aggregation"],
            construction=ex["construction"],
            sql=ex["sql"],
        ))
    return "\n".join(formatted)
