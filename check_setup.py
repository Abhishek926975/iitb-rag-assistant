"""
Run this the night before the workshop:   python check_setup.py
It checks Python, packages, .env keys, disk space, internet, the embedding
model download, and a real call to your LLM provider.
"""

import importlib
import os
import shutil
import socket
import sys

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"
failures = 0


def report(status, msg):
    global failures
    if status == BAD:
        failures += 1
    print(f"{status} {msg}")


# 1. Python version
v = sys.version_info
report(OK if v >= (3, 10) else BAD, f"Python {v.major}.{v.minor}.{v.micro} (need 3.10+)")

# 2. Packages
for pkg in ["openai", "chromadb", "pypdf", "dotenv", "torch", "transformers"]:
    try:
        mod = importlib.import_module(pkg)
        report(OK, f"{pkg} {getattr(mod, '__version__', '')}".strip())
    except Exception as e:
        report(BAD, f"{pkg} not importable -> pip install {'python-dotenv' if pkg == 'dotenv' else pkg}  ({e})")

# 3. GPU (informational)
try:
    import torch
    if torch.cuda.is_available():
        report(OK, f"GPU available: {torch.cuda.get_device_name(0)}")
    else:
        report(WARN, "No CUDA GPU found. Fine for the RAG agent; use Google Colab for heavy training.")
except Exception:
    pass

# 4. Disk space
free_gb = shutil.disk_usage(os.path.abspath(os.sep)).free / 1e9
report(OK if free_gb >= 10 else BAD, f"Free disk space: {free_gb:.1f} GB (want 10+)")

# 5. Git on PATH
report(OK if shutil.which("git") else BAD, "git found" if shutil.which("git") else "git not found on PATH")

# 6. Internet
try:
    socket.create_connection(("8.8.8.8", 53), timeout=4).close()
    report(OK, "Internet reachable")
except Exception:
    report(BAD, "No internet connection")

# 7. .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass
key, model, base = os.getenv("LLM_API_KEY"), os.getenv("LLM_MODEL"), os.getenv("LLM_BASE_URL")
if not key or "your_" in key:
    report(BAD, ".env missing a real LLM_API_KEY (copy .env.example to .env and fill it)")
elif not model:
    report(BAD, ".env missing LLM_MODEL")
else:
    report(OK, f".env loaded (model: {model})")

# 8. Embedding model download + local vector store (first run downloads ~80 MB)
try:
    import chromadb
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection("check")
    col.add(ids=["1"], documents=["hello world"])
    hit = col.query(query_texts=["hi"], n_results=1)["documents"][0][0]
    report(OK, f"ChromaDB + embedding model working (retrieved: '{hit}')")
except Exception as e:
    report(BAD, f"ChromaDB test failed: {e}")

# 9. Real LLM call
if key and model and "your_" not in key:
    try:
        from openai import OpenAI
        r = OpenAI(api_key=key, base_url=base).chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Reply with the word: ready"}], max_tokens=10
        )
        report(OK, f"LLM replied: {r.choices[0].message.content.strip()!r}")
    except Exception as e:
        report(BAD, f"LLM call failed (check key, base URL, model name): {e}")

print()
print("ALL GOOD - you're set for tomorrow." if failures == 0 else f"{failures} problem(s) to fix before tomorrow.")
