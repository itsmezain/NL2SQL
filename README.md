# NL2SQL | Fully Local RAG on Databases
**University of Allahabad - MCA Term 2 Project**

NL2SQL is an end-to-end framework designed to create secure, fully local Text-to-SQL solutions using small language models. It provides the essential tools to build and deploy generative AI pipelines for autonomous database analysis.

![Architecture](/assets/architecture.png)

## Available Features
- **Local-First Processing:** No third-party API keys required. Operates offline to keep your database schema and data completely secure.
- **RAG-Enhanced SQL Generation:** Integrated with FAISS for Retrieval-Augmented Generation (RAG). Automatically retrieves database schema DDLs and few-shot NL-SQL examples to guide the LLM.
- **Multiple Connector Support:** Compatible with local models via Ollama (e.g., `deepseek-coder:6.7b`).
- **Dynamic CSV Processing:** End users can directly upload CSV datasets or provide Kaggle dataset IDs to dynamically create agents on the fly.
- **Interactive Playground:** A Streamlit-based web interface for an intuitive, ChatGPT-like experience specifically tailored for querying and analyzing datasets using natural language.

---

## 🛠️ Installation Requirements

Requires Python 3.8 or higher. Install the dependencies via pip inside your virtual environment (`nl2sql`):

```bash
pip install -r requirements.txt
pip install faiss-cpu sentence-transformers requests
```

You must also have Ollama installed and running with `deepseek-coder`:
```bash
ollama run deepseek-coder:6.7b
```

---

## 🚀 How to Run the Project

The easiest way to start all the required microservices for the project is to simply run the Windows batch file:

```cmd
launch_playground.bat
```

This will open three command line windows running the backend services:
1. **Django Backend API** (Port 8000)
2. **Streamlit UI** (Port 8501)
3. **Agent Inference Server** (Port 8100)

---

## 💡 How to Use the UI
1. Navigate to Playground UI at `http://localhost:8501`.
2. Under "Upload CSVs or use Kaggle", upload your dataset to convert it to an SQLite Database.
3. Once converted, the system securely creates a natural language RAG agent specifically for that dataset.
4. Go to the "Chat" section, select your session, and start asking natural language questions!

### Example Prompts
- `/query Show me all students with CGPA above 8.5`
- `/query Which course has the most enrollments?`
- `/analyse What are the patterns in grade distributions?`
- `/plot Create a bar chart of students per department`

---

## 📦 Project Architecture Overview

The NL2SQL agentic framework leverages three key components:

1. **RAG Retriever (FAISS):** Searches for schema chunks and query examples matched to the user's natural language input.
2. **Generators:** Powered by `deepseek-coder:6.7b` wrapped using Ollama. Responsible for interpreting natural language prompts enriched with the RAG context and generating exact SQL strings.
3. **Executors & Self-Correction:** Validates the generated SQL, executes it against the local SQLite database, and handles subsequent logic paths if runtime errors occur.

---

**Developed for the Master of Computer Applications (MCA) Program.**
