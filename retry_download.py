"""Retry downloading 2606.05248v1.pdf from MinerU, then run HippoRAG indexing."""
import os
import sys
import time
import json
import zipfile
import io
import multiprocessing
import requests

multiprocessing.freeze_support()

PROXY = "http://127.0.0.1:6789"
MINERU_TOKEN = (
    "eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ"
    ".eyJqdGkiOiI5NzAwMDQ5MCIsInJvbCI6IlJPTEVfUkVHSVNURVIiLCJpc3MiOiJPcGVuWExhYiIsImlhdCI6MTc4MDczNDc4MSwiY2xpZW50SWQiOiJsa3pkeDU3bnZ5MjJqa3BxOXgydyIsInBob25lIjoiIiwib3BlbklkIjpudWxsLCJ1dWlkIjoiNTBjZDQ2ZGUtNzczNy00N2ZiLWIwMDctNTViNWI1MGIzNDIyIiwiZW1haWwiOiIiLCJleHAiOjE3ODg1MTA3ODF9"
    ".al2ShQcMgoFa6NaJcbGqIZrqZesHg0piur-F7FJXmWhQxN9wQkH98AsQ-xu0cJvDeJfODaDy2m2tE4QS4MGsZQ"
)
DEEPSEEK_API_KEY = "sk-f2b050c9539e45bdae40bffdedd1ef2b"
OUTPUT_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag"
MARKDOWN_DIR = os.path.join(OUTPUT_DIR, "markdown")
PDF_DIR = r"E:\DATA\vscode\Auto-claude-code-research-in-sleep\pdf"


def retry_missing_pdf():
    """Re-submit just the missing PDF and download its markdown."""
    missing = "2606.05248v1.pdf"
    md_path = os.path.join(MARKDOWN_DIR, "2606.05248v1.md")
    if os.path.exists(md_path) and os.path.getsize(md_path) > 1000:
        print(f"[Skip] {md_path} already exists")
        return

    # Submit single file task
    url = "https://mineru.net/api/v4/extract/task"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {MINERU_TOKEN}",
    }

    # Use batch upload for local file
    batch_url = "https://mineru.net/api/v4/file-urls/batch"
    data = {
        "files": [{"name": missing, "data_id": "2606.05248v1"}],
        "model_version": "vlm",
    }

    print(f"[MinerU] Requesting upload URL for {missing}...")
    resp = requests.post(batch_url, headers=headers, json=data, timeout=60)
    result = resp.json()

    if result.get("code") != 0:
        print(f"[MinerU] ERROR: {result.get('msg')}")
        return

    batch_id = result["data"]["batch_id"]
    upload_url = result["data"]["file_urls"][0]
    print(f"[MinerU] batch_id: {batch_id}")

    # Upload
    fpath = os.path.join(PDF_DIR, missing)
    print(f"[MinerU] Uploading {missing}...")
    with open(fpath, "rb") as f:
        up_resp = requests.put(upload_url, data=f, timeout=300)
        print(f"  -> upload: HTTP {up_resp.status_code}")

    # Poll
    poll_url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
    start = time.time()
    while time.time() - start < 600:
        resp = requests.get(poll_url, headers=headers, timeout=60)
        result = resp.json()
        items = result["data"]["extract_result"]
        state = items[0]["state"]
        elapsed = int(time.time() - start)
        print(f"[MinerU] [{elapsed}s] state: {state}")

        if state == "done":
            zip_url = items[0].get("full_zip_url")
            if zip_url:
                print(f"[Download] Downloading from {zip_url[:80]}...")
                for attempt in range(3):
                    try:
                        zip_resp = requests.get(zip_url, timeout=120)
                        zip_resp.raise_for_status()
                        zf = zipfile.ZipFile(io.BytesIO(zip_resp.content))
                        md_content = ""
                        for entry in zf.namelist():
                            if entry.endswith(".md"):
                                md_content += zf.read(entry).decode("utf-8") + "\n"
                        if md_content.strip():
                            with open(md_path, "w", encoding="utf-8") as f:
                                f.write(md_content)
                            print(f"[Download] Saved {len(md_content)} chars -> {md_path}")
                        break
                    except Exception as e:
                        print(f"  -> attempt {attempt+1} failed: {e}")
                        time.sleep(5)
            break
        elif state == "failed":
            print(f"[MinerU] Task failed: {items[0].get('err_msg')}")
            break
        time.sleep(20)


def build_graphrag():
    """Build GraphRAG from all markdown files."""
    from hipporag import HippoRAG

    os.environ["OPENAI_API_KEY"] = DEEPSEEK_API_KEY
    os.environ["HTTP_PROXY"] = PROXY
    os.environ["HTTPS_PROXY"] = PROXY

    # Load all markdown
    all_docs = {}
    for md_file in os.listdir(MARKDOWN_DIR):
        if md_file.endswith(".md"):
            with open(os.path.join(MARKDOWN_DIR, md_file), "r", encoding="utf-8") as f:
                all_docs[md_file.replace(".md", ".pdf")] = f.read()

    print(f"\nLoaded {len(all_docs)} documents")
    for fname, content in all_docs.items():
        print(f"  {fname}: {len(content)} chars")

    save_dir = os.path.join(OUTPUT_DIR, "hipporag_data")

    hipporag = HippoRAG(
        save_dir=save_dir,
        llm_model_name="deepseek-chat",
        llm_base_url="https://api.deepseek.com",
        embedding_model_name="facebook/contriever",
    )

    # Chunk by paragraphs, skip short ones
    docs = []
    for fname, content in all_docs.items():
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        for para in paragraphs:
            if len(para) > 100:
                docs.append(para)

    print(f"Total chunks to index: {len(docs)}")
    print("[HippoRAG] Starting indexing...")
    hipporag.index(docs=docs)
    print("[HippoRAG] Indexing complete!")

    # Test queries
    queries = [
        "What are the main topics covered in these papers?",
        "What methods or algorithms are proposed?",
    ]
    print("\n[Test] Running test queries...")
    results = hipporag.rag_qa(queries=queries)
    for q, r in zip(queries, results):
        print(f"\nQ: {q}")
        print(f"A: {r}")

    print("\n[DONE] GraphRAG build complete!")


def main():
    retry_missing_pdf()
    build_graphrag()


if __name__ == "__main__":
    main()
