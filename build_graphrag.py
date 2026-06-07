"""
Build GraphRAG from PDF files using MinerU API + HippoRAG.

Step 1: Upload PDFs to MinerU batch API for conversion
Step 2: Poll until all conversions complete, download markdown
Step 3: Feed extracted text into HippoRAG to build knowledge graph
"""

import os
import sys
import time
import json
import zipfile
import io
import multiprocessing

multiprocessing.freeze_support()

import requests

# ── Configuration ──────────────────────────────────────────────────────────
MINERU_TOKEN = (
    "eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ"
    ".eyJqdGkiOiI5NzAwMDQ5MCIsInJvbCI6IlJPTEVfUkVHSVNURVIiLCJpc3MiOiJPcGVuWExhYiIsImlhdCI6MTc4MDczNDc4MSwiY2xpZW50SWQiOiJsa3pkeDU3bnZ5MjJqa3BxOXgydyIsInBob25lIjoiIiwib3BlbklkIjpudWxsLCJ1dWlkIjoiNTBjZDQ2ZGUtNzczNy00N2ZiLWIwMDctNTViNWI1MGIzNDIyIiwiZW1haWwiOiIiLCJleHAiOjE3ODg1MTA3ODF9"
    ".al2ShQcMgoFa6NaJcbGqIZrqZesHg0piur-F7FJXmWhQxN9wQkH98AsQ-xu0cJvDeJfODaDy2m2tE4QS4MGsZQ"
)

PROXY = "http://127.0.0.1:6789"
PROXIES = {"http": PROXY, "https": PROXY}

PDF_DIR = r"E:\DATA\vscode\Auto-claude-code-research-in-sleep\pdf"
OUTPUT_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag"
MARKDOWN_DIR = os.path.join(OUTPUT_DIR, "markdown")

DEEPSEEK_API_KEY = "sk-f2b050c9539e45bdae40bffdedd1ef2b"


def get_pdf_files():
    """List all PDF files in the target directory."""
    pdfs = sorted([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
    print(f"Found {len(pdfs)} PDF files:")
    for f in pdfs:
        size_mb = os.path.getsize(os.path.join(PDF_DIR, f)) / (1024 * 1024)
        print(f"  {f} ({size_mb:.1f} MB)")
    return pdfs


# ── Step 1: MinerU Batch Upload ────────────────────────────────────────────

def mineru_batch_upload(pdf_files):
    """Upload PDFs to MinerU batch API and return batch_id."""
    url = "https://mineru.net/api/v4/file-urls/batch"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {MINERU_TOKEN}",
    }

    files_payload = [{"name": f, "data_id": f.replace(".pdf", "")} for f in pdf_files]
    data = {"files": files_payload, "model_version": "vlm"}

    print(f"\n[MinerU] Requesting upload URLs for {len(pdf_files)} files...")
    resp = requests.post(url, headers=headers, json=data, timeout=60)
    result = resp.json()

    if result.get("code") != 0:
        print(f"[MinerU] ERROR: {result.get('msg')}")
        sys.exit(1)

    batch_id = result["data"]["batch_id"]
    file_urls = result["data"]["file_urls"]
    print(f"[MinerU] batch_id: {batch_id}")

    # Upload each file to its presigned URL
    for i, (fname, upload_url) in enumerate(zip(pdf_files, file_urls)):
        fpath = os.path.join(PDF_DIR, fname)
        print(f"[MinerU] Uploading {fname} ({i+1}/{len(pdf_files)})...")
        with open(fpath, "rb") as f:
            # OSS upload URL is direct Alibaba Cloud — no proxy needed
            up_resp = requests.put(upload_url, data=f, timeout=300)
            if up_resp.status_code == 200:
                print(f"  -> uploaded OK")
            else:
                print(f"  -> upload FAILED: HTTP {up_resp.status_code}")

    print("[MinerU] All files uploaded. System will auto-start extraction.\n")
    return batch_id


# ── Step 2: Poll MinerU Batch Results ──────────────────────────────────────

def mineru_poll_results(batch_id, timeout=1800, interval=30):
    """Poll MinerU batch results until all done. Returns list of {file_name, zip_url}."""
    url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {MINERU_TOKEN}",
    }

    start = time.time()
    while time.time() - start < timeout:
        resp = requests.get(url, headers=headers, timeout=60)
        result = resp.json()

        if result.get("code") != 0:
            print(f"[MinerU] Poll error: {result.get('msg')}")
            time.sleep(interval)
            continue

        extract_results = result["data"]["extract_result"]
        done_count = sum(1 for r in extract_results if r["state"] == "done")
        fail_count = sum(1 for r in extract_results if r["state"] == "failed")
        elapsed = int(time.time() - start)

        states = [f"{r['file_name']}: {r['state']}" for r in extract_results]
        print(f"[MinerU] [{elapsed}s] Progress: {done_count}/{len(extract_results)} done, {fail_count} failed")

        if done_count + fail_count == len(extract_results):
            print("[MinerU] All tasks completed.\n")
            return extract_results

        time.sleep(interval)

    print(f"[MinerU] TIMEOUT after {timeout}s")
    return None


# ── Step 3: Download & Extract Markdown ────────────────────────────────────

def download_markdown(extract_results):
    """Download zip files and extract markdown content."""
    os.makedirs(MARKDOWN_DIR, exist_ok=True)

    all_docs = {}  # file_name -> markdown text

    for item in extract_results:
        fname = item["file_name"]
        state = item["state"]

        if state == "failed":
            print(f"[Download] SKIP {fname}: {item.get('err_msg', 'failed')}")
            continue

        zip_url = item.get("full_zip_url")
        if not zip_url:
            print(f"[Download] SKIP {fname}: no zip_url")
            continue

        print(f"[Download] Downloading {fname}...")
        try:
            zip_resp = requests.get(zip_url, timeout=120)
            zip_resp.raise_for_status()

            zf = zipfile.ZipFile(io.BytesIO(zip_resp.content))
            md_content = ""

            for entry in zf.namelist():
                if entry.endswith(".md"):
                    md_content += zf.read(entry).decode("utf-8") + "\n"

            if md_content.strip():
                all_docs[fname] = md_content
                # Save to disk
                md_path = os.path.join(MARKDOWN_DIR, fname.replace(".pdf", ".md"))
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(md_content)
                print(f"  -> extracted {len(md_content)} chars -> {md_path}")
            else:
                print(f"  -> WARNING: no markdown content found in zip")

        except Exception as e:
            print(f"  -> ERROR downloading {fname}: {e}")

    return all_docs


# ── Step 4: Build GraphRAG with HippoRAG ───────────────────────────────────

def build_graphrag(all_docs):
    """Index documents into HippoRAG to build knowledge graph."""
    from hipporag import HippoRAG

    os.environ["OPENAI_API_KEY"] = DEEPSEEK_API_KEY
    os.environ["HTTP_PROXY"] = PROXY
    os.environ["HTTPS_PROXY"] = PROXY

    save_dir = os.path.join(OUTPUT_DIR, "hipporag_data")

    print(f"\n[HippoRAG] Initializing with DeepSeek + Contriever...")
    print(f"[HippoRAG] save_dir: {save_dir}")
    print(f"[HippoRAG] Number of documents: {len(all_docs)}")

    hipporag = HippoRAG(
        save_dir=save_dir,
        llm_model_name="deepseek-chat",
        llm_base_url="https://api.deepseek.com",
        embedding_model_name="facebook/contriever",
    )

    # Split long documents into chunks (~2000 chars each, by paragraphs)
    docs = []
    for fname, content in all_docs.items():
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        for para in paragraphs:
            if len(para) > 100:  # skip very short fragments
                docs.append(para)

    print(f"[HippoRAG] Total chunks to index: {len(docs)}")

    print("[HippoRAG] Starting indexing (this may take a while)...")
    hipporag.index(docs=docs)
    print("[HippoRAG] Indexing complete!")

    # Save docs for reference
    docs_path = os.path.join(OUTPUT_DIR, "indexed_docs.json")
    with open(docs_path, "w", encoding="utf-8") as f:
        json.dump({"total_chunks": len(docs), "chunks": docs}, f, ensure_ascii=False, indent=2)
    print(f"[HippoRAG] Indexed documents saved to {docs_path}")

    return hipporag


def test_rag(hipporag):
    """Run a test query on the built knowledge graph."""
    queries = [
        "What are the main topics covered in these papers?",
        "What methods or algorithms are proposed?",
    ]

    print("\n[Test] Running test queries...")
    results = hipporag.rag_qa(queries=queries)
    for q, r in zip(queries, results):
        print(f"\nQ: {q}")
        print(f"A: {r}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 0: Check for cached markdown
    existing_mds = [f for f in os.listdir(MARKDOWN_DIR) if f.endswith(".md")] if os.path.exists(MARKDOWN_DIR) else []
    all_docs = {}

    if len(existing_mds) >= 8:
        print(f"[Cache] Found {len(existing_mds)} cached markdown files. Skipping MinerU.")
        for md_file in existing_mds:
            md_path = os.path.join(MARKDOWN_DIR, md_file)
            with open(md_path, "r", encoding="utf-8") as f:
                content = f.read()
            all_docs[md_file.replace(".md", ".pdf")] = content
    else:
        # Step 1: Upload PDFs
        pdf_files = get_pdf_files()
        batch_id = mineru_batch_upload(pdf_files)

        # Step 2: Poll results
        extract_results = mineru_poll_results(batch_id)
        if not extract_results:
            print("FATAL: Could not get extraction results")
            sys.exit(1)

        # Step 3: Download markdown
        all_docs = download_markdown(extract_results)

    if not all_docs:
        print("FATAL: No documents extracted from PDFs")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Total documents extracted: {len(all_docs)}")
    for fname, content in all_docs.items():
        print(f"  {fname}: {len(content)} chars")
    print(f"{'='*60}\n")

    # Step 4: Build GraphRAG
    hipporag = build_graphrag(all_docs)

    # Step 5: Test
    test_rag(hipporag)

    print("\n[DONE] GraphRAG build complete!")


if __name__ == "__main__":
    main()
