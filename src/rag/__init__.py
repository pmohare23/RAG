import sys

import ollama

from .chunking import split_docs, semantic_split_docs
from .embeddings import EmbeddingManager
from .evaluation import eval_set, evaluate
from .generation import rag_answer, check_ollama, LLM_MODEL
from .ingestion import load_documents
from .retrieval import Retriever, BM25Retriever, HybridRetriever, rerank
from .vectorstore import VectorStore


def build_pipeline(data_dir: str = "data"):
    documents = load_documents(data_dir)
    chunks = split_docs(documents)
    embedding_manager = EmbeddingManager()
    embeddings = embedding_manager.generate_embeddings([doc.page_content for doc in chunks])
    vectorstore = VectorStore(persist_directory=f"{data_dir}/vector_store")
    vectorstore.add_documents(chunks, embeddings)
    return HybridRetriever(Retriever(vectorstore, embedding_manager), BM25Retriever(chunks))


def main() -> None:
    query = " ".join(sys.argv[1:]) or "What is regularization and what is the difference between L1 and L2?"
    retriever = build_pipeline()
    llm_client = ollama.Client(host="http://localhost:11434")
    check_ollama(llm_client)
    result = rag_answer(query, retriever, llm_client)
    for s in result['sources']:
        print(f"  [{s['rank']}] {s['source']}" + (f" (page {s['page'] + 1})" if s['page'] is not None else ""))
