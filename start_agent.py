"""
start_agent.py
--------------
NL2SQL Agent Server — RAG + CoT + Ollama (deepseek-coder:6.7b)
Fully local Text-to-SQL agent powered by FAISS retrieval and Chain-of-Thought.

HOW TO RUN
----------
Terminal 1 (Playground UI):
    premsql launch all

Terminal 2 (this agent server):
    python start_agent.py

Then open the Playground in your browser, click "Register New Session",
and enter: http://localhost:8100

ARCHITECTURE
------------
  User query (/query)
      │
      ▼
  RAGAgent.__call__
      │
      ├── /query    → CoTText2SQLGenerator
      │                   ├── CoTReasoner (zero_shot / few_shot / structured / auto)
      │                   └── SchemaRAGRetriever (FAISS few-shot + schema chunks)
      │
      ├── /analyse  → BaseLineAgent analyser worker (PremSQL, unchanged)
      ├── /plot     → BaseLineAgent plot worker     (PremSQL, unchanged)
      └── /followup → BaseLineAgent followup worker (PremSQL, unchanged)
"""

import os
from premsql.playground import AgentServer
from premsql.generators import Text2SQLGeneratorOllama
from premsql.agents.tools import SimpleMatplotlibTool
from rag_pipeline import RAGAgent

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
OLLAMA_MODEL    = "qwen3-coder-next:cloud"
DB_PATH         = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_university.db")
DB_URI          = f"sqlite:///{DB_PATH}"
SESSION_NAME    = "university_demo"
AGENT_PORT      = 8100
COT_STRATEGY    = "auto"   # "auto" | "zero_shot" | "few_shot" | "structured"

# Path to the FAISS index (built by demo_rag.py or rag_pipeline/indexer.py)
FAISS_INDEX_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "demo_faiss_index"
)

print(f"[CONFIG] Ollama model   : {OLLAMA_MODEL}")
print(f"[CONFIG] Database       : {DB_PATH}")
print(f"[CONFIG] FAISS index    : {FAISS_INDEX_DIR}")
print(f"[CONFIG] CoT strategy   : {COT_STRATEGY}")
print(f"[CONFIG] Agent port     : http://localhost:{AGENT_PORT}")
print()

# ─────────────────────────────────────────────
# Shared analyser/plotter model
# (used for /analyse, /plot, /followup — these go through PremSQL unchanged)
# ─────────────────────────────────────────────
analyser_model = Text2SQLGeneratorOllama(
    model_name=OLLAMA_MODEL,
    experiment_name="demo_analyser",
    type="test",
)

# ─────────────────────────────────────────────
# Build FAISS index if it doesn't exist yet
# (runs automatically on first launch using demo data)
# ─────────────────────────────────────────────
if not os.path.isdir(FAISS_INDEX_DIR):
    print("[SETUP] FAISS index not found — building from demo data...")
    try:
        from demo_rag import create_demo_database, build_demo_faiss_index, SAMPLE_NL_SQL_PAIRS, SAMPLE_SCHEMA_CHUNKS, DB_PATH as DEMO_DB
        if not os.path.exists(DEMO_DB):
            create_demo_database()
        build_demo_faiss_index()
        print("[SETUP] FAISS index built successfully.\n")
    except Exception as e:
        print(f"[SETUP] Warning: could not build FAISS index: {e}")
        print("[SETUP] Agent will run without RAG (CoT only).\n")
        FAISS_INDEX_DIR = None

# ─────────────────────────────────────────────
# Default RAGAgent (for the registered session)
# ─────────────────────────────────────────────
agent = RAGAgent(
    session_name=SESSION_NAME,
    db_connection_uri=DB_URI,
    faiss_index_dir=FAISS_INDEX_DIR,
    ollama_model=OLLAMA_MODEL,
    analyser_model=analyser_model,
    plot_tool=SimpleMatplotlibTool(),
    cot_strategy=COT_STRATEGY,
)

# ─────────────────────────────────────────────
# NOTE on agent_factory:
# AgentServer does NOT support an agent_factory parameter in the current
# version of PremSQL. Dynamic CSV sessions are handled through the
# Playground UI's "Register New Session" flow — you start a separate
# agent server for each new database session.
#
# If you want to programmatically create sessions for new databases,
# use the helper below separately:
# ─────────────────────────────────────────────

def create_agent_for_db(session_name: str, db_connection_uri: str) -> RAGAgent:
    """
    Factory helper: create a new RAGAgent for any database URI.
    Call this manually when you want to spin up an agent for an uploaded DB.

    Example:
        new_agent = create_agent_for_db("my_session", "sqlite:///my.db")
        new_server = AgentServer(agent=new_agent, port=8101)
        new_server.launch()
    """
    print(f"[FACTORY] Creating RAGAgent | session={session_name} | db={db_connection_uri}")
    return RAGAgent(
        session_name=session_name,
        db_connection_uri=db_connection_uri,
        faiss_index_dir=FAISS_INDEX_DIR,
        ollama_model=OLLAMA_MODEL,
        analyser_model=analyser_model,
        plot_tool=SimpleMatplotlibTool(),
        cot_strategy=COT_STRATEGY,
    )

# ─────────────────────────────────────────────
# Launch
# ─────────────────────────────────────────────
print(f"[START] Launching agent server on http://localhost:{AGENT_PORT}")
print(f"        Session : {SESSION_NAME}")
print(f"        RAG     : {'ENABLED' if FAISS_INDEX_DIR else 'DISABLED (no FAISS index)'}")
print(f"        CoT     : {COT_STRATEGY}")
print()

agent_server = AgentServer(agent=agent, port=AGENT_PORT, agent_factory=create_agent_for_db)
agent_server.launch()