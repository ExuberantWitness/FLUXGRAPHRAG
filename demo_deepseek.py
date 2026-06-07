import os
import multiprocessing
multiprocessing.freeze_support()

from hipporag import HippoRAG

def main():
    # Set DeepSeek API key (must be set before creating HippoRAG)
    os.environ['OPENAI_API_KEY'] = 'sk-f2b050c9539e45bdae40bffdedd1ef2b'
    os.environ['HTTP_PROXY'] = 'http://127.0.0.1:6789'
    os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:6789'

    # Prepare documents
    docs = [
        "Oliver Badman is a politician.",
        "George Rankin is a politician.",
        "Thomas Marwick is a politician.",
        "Cinderella attended the royal ball.",
        "The prince used the lost glass slipper to search the kingdom.",
        "When the slipper fit perfectly, Cinderella was reunited with the prince.",
        "Erik Hort's birthplace is Montebello.",
        "Marina is bom in Minsk.",
        "Montebello is a part of Rockland County."
    ]

    save_dir = 'outputs/deepseek'
    llm_model_name = 'deepseek-chat'
    llm_base_url = 'https://api.deepseek.com'

    # Use Contriever as local embedding model (no API needed, runs locally)
    # First download will cache the model; alternatives: "facebook/contriever-msmarco"
    embedding_model_name = 'facebook/contriever'

    # Startup a HippoRAG instance
    hipporag = HippoRAG(
        save_dir=save_dir,
        llm_model_name=llm_model_name,
        llm_base_url=llm_base_url,
        embedding_model_name=embedding_model_name,
    )

    # Run indexing
    hipporag.index(docs=docs)

    # Run QA
    queries = [
        "What is George Rankin's occupation?",
        "How did Cinderella reach her happy ending?",
        "What county is Erik Hort's birthplace a part of?"
    ]

    rag_results = hipporag.rag_qa(queries=queries)

    for q, r in zip(queries, rag_results):
        print(f"\nQ: {q}")
        print(f"A: {r}")

if __name__ == '__main__':
    main()
