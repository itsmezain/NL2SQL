"""
demo_rag.py
-----------
End-to-end demo of the RAG Pipeline integrated with PremSQL + Ollama.

Run this file directly:
    python demo_rag.py

What it does:
  1. Creates a small sample SQLite database (students + courses)
  2. Builds a FAISS index from sample NL-SQL pairs (no Spider download needed)
  3. Generates SQL for several natural language questions using deepseek-coder:6.7b
  4. Prints the prompt, generated SQL, and query results

Requirements:
    pip install faiss-cpu sentence-transformers requests

Ollama must be running with deepseek-coder:6.7b:
    ollama pull deepseek-coder:6.7b
    ollama serve
"""

import os
import sqlite3
import json

# -------------------------------------------------------------------------
# 0. Setup: create a demo SQLite database
# -------------------------------------------------------------------------

DB_PATH = "./demo_university.sqlite"
FAISS_DIR = "./demo_faiss_index"


def create_demo_database():
    """Create a simple university database for the demo."""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.executescript("""
        CREATE TABLE students (
            student_id   INTEGER PRIMARY KEY,
            name         TEXT NOT NULL,
            age          INTEGER,
            department   TEXT,
            gpa          REAL,
            enroll_year  INTEGER
        );

        CREATE TABLE courses (
            course_id    INTEGER PRIMARY KEY,
            course_name  TEXT NOT NULL,
            department   TEXT,
            credits      INTEGER,
            instructor   TEXT
        );

        CREATE TABLE enrollments (
            enrollment_id INTEGER PRIMARY KEY,
            student_id    INTEGER REFERENCES students(student_id),
            course_id     INTEGER REFERENCES courses(course_id),
            grade         TEXT,
            semester      TEXT
        );

        INSERT INTO students VALUES
            (1, 'Ali Zain',     23, 'Computer Science', 3.8, 2022),
            (2, 'Ayesha Khan',  22, 'Data Science',     3.6, 2021),
            (3, 'Rohit Sharma', 24, 'Computer Science', 3.2, 2020),
            (4, 'Priya Patel',  21, 'Mathematics',      3.9, 2023),
            (5, 'Omar Sheikh',  23, 'Data Science',     3.5, 2022);

        INSERT INTO courses VALUES
            (101, 'Database Systems',     'Computer Science', 4, 'Dr. Farha'),
            (102, 'Machine Learning',     'Data Science',     4, 'Dr. Ahmed'),
            (103, 'Linear Algebra',       'Mathematics',      3, 'Dr. Mehta'),
            (104, 'Natural Language Proc','Computer Science', 4, 'Dr. Farha'),
            (105, 'Data Visualization',   'Data Science',     3, 'Dr. Singh');

        INSERT INTO enrollments VALUES
            (1, 1, 101, 'A',  'Fall 2023'),
            (2, 1, 104, 'A-', 'Fall 2023'),
            (3, 2, 102, 'B+', 'Fall 2023'),
            (4, 2, 105, 'A',  'Fall 2023'),
            (5, 3, 101, 'B',  'Spring 2023'),
            (6, 4, 103, 'A+', 'Fall 2023'),
            (7, 5, 102, 'B+', 'Spring 2023'),
            (8, 5, 105, 'A-', 'Fall 2023');
    """)

    conn.commit()
    conn.close()
    print(f"✅ Demo database created: {DB_PATH}")


# -------------------------------------------------------------------------
# 1. Sample NL-SQL pairs for the FAISS index
#    (In real use: load from Spider/BIRD dataset via indexer.py)
# -------------------------------------------------------------------------

SAMPLE_NL_SQL_PAIRS = [
    {
        "question": "Show all students in the Computer Science department",
        "sql": "SELECT * FROM students WHERE department = 'Computer Science'",
        "db_id": "university",
    },
    {
        "question": "What is the average GPA of all students?",
        "sql": "SELECT AVG(gpa) AS avg_gpa FROM students",
        "db_id": "university",
    },
    {
        "question": "List all courses taught by Dr. Farha",
        "sql": "SELECT * FROM courses WHERE instructor = 'Dr. Farha'",
        "db_id": "university",
    },
    {
        "question": "How many students are enrolled in each department?",
        "sql": "SELECT department, COUNT(*) AS student_count FROM students GROUP BY department",
        "db_id": "university",
    },
    {
        "question": "Find students who got an A grade",
        "sql": "SELECT s.name, e.grade, c.course_name FROM students s JOIN enrollments e ON s.student_id = e.student_id JOIN courses c ON e.course_id = c.course_id WHERE e.grade = 'A'",
        "db_id": "university",
    },
    {
        "question": "List all students enrolled in Machine Learning",
        "sql": "SELECT s.name FROM students s JOIN enrollments e ON s.student_id = e.student_id JOIN courses c ON e.course_id = c.course_id WHERE c.course_name = 'Machine Learning'",
        "db_id": "university",
    },
    {
        "question": "Which department has the highest average GPA?",
        "sql": "SELECT department, AVG(gpa) AS avg_gpa FROM students GROUP BY department ORDER BY avg_gpa DESC LIMIT 1",
        "db_id": "university",
    },
    {
        "question": "Count the number of courses per department",
        "sql": "SELECT department, COUNT(*) AS course_count FROM courses GROUP BY department",
        "db_id": "university",
    },
    {
        "question": "Show students who enrolled after 2021",
        "sql": "SELECT * FROM students WHERE enroll_year > 2021",
        "db_id": "university",
    },
    {
        "question": "Find all courses with 4 credits",
        "sql": "SELECT * FROM courses WHERE credits = 4",
        "db_id": "university",
    },
]

SAMPLE_SCHEMA_CHUNKS = [
    {
        "db_id": "university",
        "table": "students",
        "ddl": "CREATE TABLE students (student_id INTEGER PRIMARY KEY, name TEXT NOT NULL, age INTEGER, department TEXT, gpa REAL, enroll_year INTEGER)",
    },
    {
        "db_id": "university",
        "table": "courses",
        "ddl": "CREATE TABLE courses (course_id INTEGER PRIMARY KEY, course_name TEXT NOT NULL, department TEXT, credits INTEGER, instructor TEXT)",
    },
    {
        "db_id": "university",
        "table": "enrollments",
        "ddl": "CREATE TABLE enrollments (enrollment_id INTEGER PRIMARY KEY, student_id INTEGER REFERENCES students(student_id), course_id INTEGER REFERENCES courses(course_id), grade TEXT, semester TEXT)",
    },
]


# -------------------------------------------------------------------------
# 2. Build the FAISS index from sample data
# -------------------------------------------------------------------------

def build_demo_faiss_index():
    """Build and save a FAISS index from the sample data above."""
    from rag_pipeline import build_index_from_custom

    print("\n📦 Building FAISS index from sample NL-SQL pairs...")
    store = build_index_from_custom(
        pairs=SAMPLE_NL_SQL_PAIRS,
        schema_chunks=SAMPLE_SCHEMA_CHUNKS,
        output_dir=FAISS_DIR,
        embedding_model="all-MiniLM-L6-v2",
    )
    print(f"✅ FAISS index saved to: {FAISS_DIR}")
    print(f"   Stats: {store.stats()}")
    return store


# -------------------------------------------------------------------------
# 3. Run the RAG generator
# -------------------------------------------------------------------------

def run_demo():
    from rag_pipeline import RAGText2SQLGenerator

    print("\n🚀 Initialising RAG-Augmented Generator (deepseek-coder:6.7b)...")
    gen = RAGText2SQLGenerator(
        model_name="deepseek-coder:6.7b",
        faiss_index_dir=FAISS_DIR,
        db_path=DB_PATH,
        db_id="university",
        ollama_base_url="http://localhost:11434",
        top_k_examples=3,
        top_k_schema=3,
        max_correction_attempts=3,
        temperature=0.1,
        max_tokens=300,
    )

    # Test questions
    test_questions = [
        "List all students in the Data Science department",
        "Who teaches the NLP course?",
        "Find the student with the highest GPA",
        "How many students enrolled in each course?",
        "Show students who got grade A or A- in Fall 2023",
    ]

    print("\n" + "="*70)
    print("RAG-AUGMENTED NL2SQL GENERATION RESULTS")
    print("="*70)

    for i, question in enumerate(test_questions, 1):
        print(f"\n[{i}/{len(test_questions)}] Question: {question}")
        print("-" * 60)

        try:
            result = gen.generate(question)

            print(f"  Few-shot examples used : {result.few_shot_count}")
            print(f"  Schema chunks used     : {result.schema_chunks_count}")
            print(f"  Self-corrected         : {result.self_corrected} ({result.correction_attempts} attempt(s))")
            print(f"  Latency                : {result.latency_seconds}s")
            print(f"\n  Generated SQL:")
            print(f"    {result.sql}")

            if result.error:
                print(f"\n  ⚠️  Execution error: {result.error}")
            elif result.query_result is not None:
                print(f"\n  Query Results ({len(result.query_result)} row(s)):")
                for row in result.query_result[:5]:
                    print(f"    {row}")

        except Exception as e:
            print(f"  ❌ Error: {e}")

    print("\n" + "="*70)
    print("Demo complete.")


# -------------------------------------------------------------------------
# 4. Retrieval-only demo (no Ollama needed)
# -------------------------------------------------------------------------

def run_retrieval_demo():
    """
    Demo that shows only the retrieval step (no LLM call).
    Useful for testing the FAISS pipeline without Ollama running.
    """
    from rag_pipeline import FAISSVectorStore, SchemaRAGRetriever, build_rag_prompt
    from rag_pipeline.retriever import extract_full_schema_from_sqlite

    print("\n🔍 Retrieval-Only Demo (no Ollama needed)\n")

    store = FAISSVectorStore.load(FAISS_DIR)
    retriever = SchemaRAGRetriever(store=store, top_k_examples=3, top_k_schema=2)

    questions = [
        "Which students have a GPA above 3.7?",
        "How many courses does each instructor teach?",
    ]

    for q in questions:
        print(f"Question: {q}")
        print("-" * 55)

        full_schema = extract_full_schema_from_sqlite(DB_PATH)

        from rag_pipeline.retriever import RetrievalResult
        retrieval = retriever.retrieve(
            query=q, db_id="university", db_path=DB_PATH
        )

        print(f"  Retrieved {len(retrieval.few_shot_examples)} few-shot examples:")
        for ex in retrieval.few_shot_examples:
            print(f"    [{ex.score:.3f}] Q: {ex.question[:55]}...")
            print(f"           SQL: {ex.sql[:65]}...")

        print(f"\n  Retrieved {len(retrieval.relevant_schema_chunks)} schema chunks:")
        for ch in retrieval.relevant_schema_chunks:
            print(f"    [{ch.score:.3f}] Table: {ch.table}")

        prompt = build_rag_prompt(retrieval)
        print(f"\n  Prompt length: {len(prompt)} chars")
        print(f"  Prompt preview (first 300 chars):")
        print(f"    {prompt[:300]}...")
        print()


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Pipeline Demo for NL2SQL")
    parser.add_argument(
        "--mode",
        choices=["full", "retrieval_only"],
        default="retrieval_only",
        help=(
            "'full' runs the complete pipeline (requires Ollama + deepseek-coder:6.7b), "
            "'retrieval_only' tests FAISS retrieval without LLM"
        ),
    )
    args = parser.parse_args()

    # Always set up the database and index first
    print("🗄️  Setting up demo database...")
    create_demo_database()
    build_demo_faiss_index()

    if args.mode == "full":
        run_demo()
    else:
        run_retrieval_demo()
