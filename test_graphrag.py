"""Test the built GraphRAG with queries."""
import os
import sys
import io
import multiprocessing

multiprocessing.freeze_support()

# Fix Windows GBK encoding for stdout
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from hipporag import HippoRAG

PROXY = "http://127.0.0.1:6789"
DEEPSEEK_API_KEY = "sk-f2b050c9539e45bdae40bffdedd1ef2b"
OUTPUT_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag"

os.environ["OPENAI_API_KEY"] = DEEPSEEK_API_KEY
os.environ["HTTP_PROXY"] = PROXY
os.environ["HTTPS_PROXY"] = PROXY

save_dir = os.path.join(OUTPUT_DIR, "hipporag_data")

hipporag = HippoRAG(
    save_dir=save_dir,
    llm_model_name="deepseek-chat",
    llm_base_url="https://api.deepseek.com",
    embedding_model_name="facebook/contriever",
)

queries = [
    "What are the main research topics in these papers?",
    "What methods or algorithms are proposed?",
    "What datasets or benchmarks are used for evaluation?",
    "How does reinforcement learning appear in these works?",
]

print("Running GraphRAG queries...\n")
results = hipporag.rag_qa(queries=queries)

for q, r in zip(queries, results):
    print(f"Q: {q}")
    # Truncate long answers for readability
    answer = str(r)
    if len(answer) > 2000:
        answer = answer[:2000] + "..."
    print(f"A: {answer}\n")
    print("-" * 60)

print("\n[DONE] GraphRAG test complete!")
