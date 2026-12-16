"""
A minimal RAG agent.

- Ingest: reads PDFs / .txt / .md, chunks them, stores embeddings in ChromaDB (local).
- Agent: an LLM with tool calling. It DECIDES when to search your documents,
  can search several times, and answers using what it found.

Usage:
    python rag_agent.py ingest docs/     # index everything in ./docs
    python rag_agent.py chat             # talk to the agent
"""

import json
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()

# ---------- Config (set in .env) ----------
API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")  # e.g. Groq / Gemini OpenAI-compatible endpoint
MODEL = os.getenv("LLM_MODEL")
DB_PATH = "chroma_db"
COLLECTION = "docs"
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # shared characters between neighbouring chunks
MAX_STEPS = 5         # safety limit on agent loop iterations

# Chroma uses a small local embedding model by default (no API key needed).
chroma = chromadb.PersistentClient(path=DB_PATH)
collection = chroma.get_or_create_collection(COLLECTION)


# ---------- 1. Ingestion ----------
def chunk_text(text: str) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE].strip()
        if piece:
            chunks.append(piece)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def load_file(path: Path) -> list[tuple[str, str]]:
    """Return a list of (location_label, text) for a file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [(f"page {i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if path.suffix.lower() in {".txt", ".md"}:
        return [("full text", path.read_text(encoding="utf-8", errors="ignore"))]
    return []


def ingest(folder: str) -> None:
    files = [p for p in Path(folder).rglob("*") if p.is_file()]
    total = 0
    for path in files:
        for label, text in load_file(path):
            for i, chunk in enumerate(chunk_text(text)):
                collection.upsert(
                    ids=[f"{path.name}|{label}|{i}"],
                    documents=[chunk],
                    metadatas=[{"source": path.name, "location": label}],
                )
                total += 1
        print(f"Indexed {path.name}")
    print(f"Done. {total} chunks stored in '{DB_PATH}'.")


# ---------- 2. Tools the agent can call ----------
def search_docs(query: str, k: int = 4) -> str:
    if collection.count() == 0:
        return "The knowledge base is empty. Ask the user to run the ingest command first."
    res = collection.query(query_texts=[query], n_results=k)
    parts = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        parts.append(f"[{meta['source']} - {meta['location']}]\n{doc}")
    return "\n\n---\n\n".join(parts)


def list_sources() -> str:
    metas = collection.get(include=["metadatas"])["metadatas"]
    names = sorted({m["source"] for m in metas})
    return "\n".join(names) if names else "No documents indexed yet."


TOOL_FUNCTIONS = {"search_docs": search_docs, "list_sources": list_sources}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Semantic search over the user's indexed documents. "
                           "Use it for any question that may be answered by those documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A focused search query."},
                    "k": {"type": "integer", "description": "Number of chunks to return (default 4)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "List the names of all documents that have been indexed.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM_PROMPT = (
    "You are a helpful research assistant with access to the user's documents via tools. "
    "For questions about the documents, call search_docs first (you may search more than once "
    "with different queries). Answer ONLY from the retrieved text and cite sources like "
    "(file.pdf, page 3). If the documents don't contain the answer, say so instead of guessing. "
    "For casual chat or general questions, answer directly without tools."
    "Do not add steps, numbers or facts that are not in the retrieved text. Keep exact details (like which exam is used for which programme) faithful to the source."
)


# ---------- 3. The agent loop ----------
def run_agent(client: OpenAI, messages: list[dict]) -> str:
    for _ in range(MAX_STEPS):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto"
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:  # model is done -> final answer
            messages.append({"role": "assistant", "content": msg.content or ""})
            return msg.content or ""

        # Record the model's tool request, then run each tool and feed results back
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            print(f"  [tool] {tc.function.name}({args})")
            try:
                result = TOOL_FUNCTIONS[tc.function.name](**args)
            except Exception as e:  # return errors to the model so it can recover
                result = f"Tool error: {e}"
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Stopped: too many tool steps without a final answer."


def chat() -> None:
    if not (API_KEY and MODEL):
        sys.exit("Set LLM_API_KEY and LLM_MODEL (and LLM_BASE_URL if needed) in your .env file.")
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("RAG agent ready. Type 'exit' to quit.\n")
    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        print("Agent:", run_agent(client, messages), "\n")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "ingest":
        ingest(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "chat":
        chat()
    else:
        print(__doc__)
