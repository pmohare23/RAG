import os

import gradio as gr
import ollama
from sentence_transformers import CrossEncoder

from rag import EmbeddingManager, VectorStore, Retriever, rerank, rag_answer

vectorstore = VectorStore(collection_name="documents_semantic")
if vectorstore.collection.count() == 0:
    raise SystemExit("documents_semantic is empty: run the notebook's semantic chunking cells first.")
retriever = Retriever(vectorstore, EmbeddingManager())
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
llm_client = ollama.Client(host="http://localhost:11434")


class RerankedRetriever:
    def retrieve(self, query, top_k=5):
        return rerank(reranker, query, retriever.retrieve(query, top_k=20, score_threshold=-1.0), top_k)


def answer(query):
    result = rag_answer(query, RerankedRetriever(), llm_client, stream=False)
    sources = []
    for i, s in enumerate(result['sources'], 1):
        label = os.path.basename(s['source'] or 'unknown') + (f", page {s['page'] + 1}" if s['page'] is not None else "")
        sources.append(f"**[{i}] {label}**\n\n{s['preview']}...")
    return result['answer'], "\n\n".join(sources)


demo = gr.Interface(
    fn=answer,
    inputs=gr.Textbox(label="Question"),
    outputs=[gr.Markdown(label="Answer"), gr.Markdown(label="Sources")],
    title="Local RAG",
    description="Semantic chunks, dense retrieval, cross-encoder reranking, Qwen3 8B via Ollama.",
    examples=["What is the difference between L1 and L2 regularization?",
              "How do Python decorators work?",
              "Who won the 2018 FIFA World Cup?"],
)

if __name__ == "__main__":
    demo.launch()
