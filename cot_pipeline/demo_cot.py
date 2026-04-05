"""
demo_cot.py
-----------
Demonstrates all 4 Chain-of-Thought strategies for NL2SQL.

Run:
    # Compare all strategies (requires Ollama + deepseek-coder:6.7b)
    python demo_cot.py --mode compare

    # Test only prompts (no Ollama needed — see what the prompts look like)
    python demo_cot.py --mode prompts_only

    # Run one specific strategy
    python demo_cot.py --mode full --strategy structured
"""

import os
import sqlite3
import argparse


DB_PATH = "./demo_university.sqlite"


# ---------------------------------------------------------------------------
# Setup demo database (reuse from demo_rag.py or create fresh)
# ---------------------------------------------------------------------------

def ensure_demo_db():
    if os.path.exists(DB_PATH):
        return
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE students (
            student_id INTEGER PRIMARY KEY, name TEXT, age INTEGER,
            department TEXT, gpa REAL, enroll_year INTEGER
        );
        CREATE TABLE courses (
            course_id INTEGER PRIMARY KEY, course_name TEXT,
            department TEXT, credits INTEGER, instructor TEXT
        );
        CREATE TABLE enrollments (
            enrollment_id INTEGER PRIMARY KEY,
            student_id INTEGER REFERENCES students(student_id),
            course_id INTEGER REFERENCES courses(course_id),
            grade TEXT, semester TEXT
        );
        INSERT INTO students VALUES
            (1,'Ali Zain',23,'Computer Science',3.8,2022),
            (2,'Ayesha Khan',22,'Data Science',3.6,2021),
            (3,'Rohit Sharma',24,'Computer Science',3.2,2020),
            (4,'Priya Patel',21,'Mathematics',3.9,2023),
            (5,'Omar Sheikh',23,'Data Science',3.5,2022);
        INSERT INTO courses VALUES
            (101,'Database Systems','Computer Science',4,'Dr. Farha'),
            (102,'Machine Learning','Data Science',4,'Dr. Ahmed'),
            (103,'Linear Algebra','Mathematics',3,'Dr. Mehta'),
            (104,'Natural Language Processing','Computer Science',4,'Dr. Farha'),
            (105,'Data Visualization','Data Science',3,'Dr. Singh');
        INSERT INTO enrollments VALUES
            (1,1,101,'A','Fall 2023'),(2,1,104,'A-','Fall 2023'),
            (3,2,102,'B+','Fall 2023'),(4,2,105,'A','Fall 2023'),
            (5,3,101,'B','Spring 2023'),(6,4,103,'A+','Fall 2023'),
            (7,5,102,'B+','Spring 2023'),(8,5,105,'A-','Fall 2023');
    """)
    conn.commit()
    conn.close()
    print(f"✅ Demo database ready: {DB_PATH}")


# ---------------------------------------------------------------------------
# Mode 1: Show prompts only (no LLM needed)
# ---------------------------------------------------------------------------

def show_prompts_only():
    """Print what each strategy's prompt looks like — no Ollama needed."""
    from cot_pipeline.prompts import (
        ZERO_SHOT_COT_PROMPT,
        FEW_SHOT_COT_PROMPT,
        STEP1_SCHEMA_LINKING_PROMPT,
        STEP2_QUERY_CLASSIFICATION_PROMPT,
        STEP3_SKELETON_PROMPT,
        STEP4_SQL_GENERATION_PROMPT,
        format_few_shot_cot_examples,
    )

    sample_schema = """CREATE TABLE students (
    student_id INTEGER PRIMARY KEY, name TEXT, department TEXT, gpa REAL
);
CREATE TABLE enrollments (
    enrollment_id INTEGER PRIMARY KEY,
    student_id INTEGER REFERENCES students(student_id),
    grade TEXT, semester TEXT
);"""

    question = "Find the student with the highest GPA in the Computer Science department"

    print("\n" + "="*70)
    print("STRATEGY 1: ZERO-SHOT CoT PROMPT")
    print("="*70)
    prompt = ZERO_SHOT_COT_PROMPT.format(
        schemas=sample_schema,
        additional_knowledge="",
        few_shot_examples="",
        question=question,
    )
    print(prompt)

    print("\n" + "="*70)
    print("STRATEGY 2: FEW-SHOT CoT PROMPT (first 1200 chars)")
    print("="*70)
    examples = format_few_shot_cot_examples()
    prompt2 = FEW_SHOT_COT_PROMPT.format(
        schemas=sample_schema,
        additional_knowledge="",
        few_shot_cot_examples=examples,
        question=question,
    )
    print(prompt2[:1200] + "...")

    print("\n" + "="*70)
    print("STRATEGY 3: STRUCTURED CoT — Step 1 Prompt (Schema Linking)")
    print("="*70)
    print(STEP1_SCHEMA_LINKING_PROMPT.format(schemas=sample_schema, question=question))

    print("\n" + "="*70)
    print("STRATEGY 3: STRUCTURED CoT — Step 2 Prompt (Query Classification)")
    print("="*70)
    fake_s1_result = """Relevant Tables: students
Relevant Columns: students.name, students.department, students.gpa
Join Path: None — single table
Reasoning: Only the students table has GPA and department info."""
    print(STEP2_QUERY_CLASSIFICATION_PROMPT.format(
        question=question,
        schema_linking_result=fake_s1_result,
        schemas=sample_schema,
    ))

    print("\n" + "="*70)
    print("All 4 step prompts are in cot_pipeline/prompts.py")
    print("="*70)


# ---------------------------------------------------------------------------
# Mode 2: Full pipeline with all strategies compared
# ---------------------------------------------------------------------------

def compare_strategies(strategy: str = "all"):
    from cot_pipeline import CoTText2SQLGenerator

    # Test questions ordered by complexity
    questions = [
        # Simple (→ auto picks zero_shot)
        "List all students in the Data Science department",
        # Aggregation (→ auto picks few_shot)
        "How many students are enrolled in each department?",
        # Complex multi-table + aggregation (→ auto picks structured)
        "Find the student with the highest GPA who got an A grade in Fall 2023",
    ]

    strategies = ["zero_shot", "few_shot", "structured", "auto"] if strategy == "all" else [strategy]

    for strat in strategies:
        print(f"\n{'#'*70}")
        print(f"  STRATEGY: {strat.upper()}")
        print(f"{'#'*70}")

        gen = CoTText2SQLGenerator(
            model_name="deepseek-coder:6.7b",
            db_path=DB_PATH,
            strategy=strat,
            temperature_reason=0.3,
            temperature_sql=0.0,
            max_tokens_reason=500,
            max_tokens_sql=250,
        )

        for q in questions:
            try:
                result = gen.generate(q)
                result.print_summary()
            except Exception as e:
                print(f"\n❌ Error for '{q}': {e}")


# ---------------------------------------------------------------------------
# Mode 3: RAG + CoT combined
# ---------------------------------------------------------------------------

def run_rag_plus_cot():
    """
    Combine the RAG pipeline (FAISS few-shot retrieval) with
    structured CoT reasoning for the best possible results.
    """
    from cot_pipeline import CoTText2SQLGenerator

    FAISS_DIR = "./demo_faiss_index"

    # Build RAG index if not present
    if not os.path.isdir(FAISS_DIR):
        print("Building demo FAISS index first...")
        try:
            from rag_pipeline import build_index_from_custom
            from demo_rag import SAMPLE_NL_SQL_PAIRS, SAMPLE_SCHEMA_CHUNKS
            build_index_from_custom(SAMPLE_NL_SQL_PAIRS, SAMPLE_SCHEMA_CHUNKS, FAISS_DIR)
        except ImportError:
            print("rag_pipeline not found. Running CoT without RAG.")
            FAISS_DIR = None

    gen = CoTText2SQLGenerator(
        model_name="deepseek-coder:6.7b",
        db_path=DB_PATH,
        strategy="structured",         # Best strategy for complex queries
        faiss_index_dir=FAISS_DIR,     # Plug in RAG
        temperature_reason=0.3,
        temperature_sql=0.0,
        max_correction_attempts=2,
    )

    question = "Which instructor teaches the most students across all semesters?"
    print(f"\n🔍 RAG + Structured CoT Demo")
    print(f"Question: {question}\n")

    result = gen.generate(question)
    result.print_summary()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chain-of-Thought NL2SQL Demo")
    parser.add_argument("--mode", choices=["prompts_only", "compare", "rag_cot"],
                        default="prompts_only",
                        help=(
                            "prompts_only: show prompt templates (no Ollama needed)\n"
                            "compare: run all strategies (needs Ollama)\n"
                            "rag_cot: combined RAG+CoT pipeline (needs Ollama + faiss_index)"
                        ))
    parser.add_argument("--strategy",
                        choices=["zero_shot", "few_shot", "structured",
                                 "self_consistent", "auto", "all"],
                        default="all",
                        help="Strategy to use in compare mode")
    args = parser.parse_args()

    ensure_demo_db()

    if args.mode == "prompts_only":
        show_prompts_only()
    elif args.mode == "compare":
        compare_strategies(args.strategy)
    elif args.mode == "rag_cot":
        run_rag_plus_cot()
