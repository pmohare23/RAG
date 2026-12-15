# RAG

Local hybrid RAG: Chroma dense search + BM25 fused with RRF, cross-encoder reranking, and answers from a local Qwen3 via Ollama. Compares recursive vs semantic chunking with recall@k/MRR, latency, refusal and LLM-as-judge faithfulness evals. Everything runs locally: no API keys.

It loads some text files and a PDF from `data/`, chunks them, embeds them with `all-MiniLM-L6-v2`, and stores them in Chroma. Answers come with numbered source citations.

```mermaid
flowchart LR
    A[txt / pdf] --> R[Recursive chunking]
    A --> S[Semantic chunking]

    R --> RE[Embeddings<br/>all-MiniLM-L6-v2]
    RE --> RD[(Chroma<br/>documents)]
    R --> BM[BM25]
    RD --> HY[Hybrid retrieval<br/>RRF fusion]
    BM --> HY

    S --> SE[Embeddings<br/>all-MiniLM-L6-v2]
    SE --> SD[(Chroma<br/>documents_semantic)]
    SD --> DE[Dense retrieval]

    HY --> RR[Cross-encoder<br/>reranker]
    DE --> RR
    RR --> LLM[Qwen3 8B<br/>via Ollama]
    LLM --> ANS[Answer + citations]
```

## Results

Retrieval was evaluated on 22 hand-written questions over the three source files. Each question is paired with a phrase from the passage that answers it; a retrieved chunk counts as a hit if it contains that phrase. Questions are deliberately paraphrased so they don't share keywords with the answer.

| Setup | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
|---|---|---|---|---|
| Recursive chunks, hybrid | 0.27 | 0.50 | 0.64 | 0.42 |
| Semantic chunks, dense | 0.36 | 0.64 | 0.73 | 0.50 |
| Recursive chunks, hybrid + reranker | **0.50** | **0.73** | 0.77 | **0.62** |
| Semantic chunks, dense + reranker | 0.41 | **0.73** | **0.82** | 0.57 |

The reranker retrieves 20 candidates and keeps the top k.

**Findings**

- **The reranker is the biggest win.** Recall@1 for the hybrid pipeline goes from 0.27 to 0.50, and MRR from 0.42 to 0.62. The answer chunk is often already among the candidates; the reranker moves it to the top.
- **Semantic chunking gives smaller, more focused chunks.** 574 chunks with a median of 414 characters, against 364 chunks with a median of 944 for the recursive splitter. On six sample queries it sent about 34% less context to the LLM with similar or better recall.
- **BM25 hurts on paraphrased questions until the reranker cleans up.** Without reranking, hybrid scores below dense-only on this set because the questions avoid the source's wording. With reranking, hybrid has the best MRR.
- **The set is small.** One question is worth 0.045, so differences of one or two questions are within noise.

**Latency** (hybrid + reranker pipeline)

| Stage | Mean | Median | Runs |
|---|---|---|---|
| Hybrid retrieval (20 candidates) | 22 ms | 17 ms | 22 |
| Reranking (20 → 5) | 633 ms | 627 ms | 22 |
| Answer generation (Qwen3 8B) | 2.0 s | 2.3 s | 5 |

Measured on a laptop with an RTX 4090 Laptop GPU (16 GB). Qwen runs fully on the GPU through Ollama (5.6 GB). The embedding model and the reranker were limited to CPU use. Reranking is where the retrieval time goes: it adds about 0.6 s per query in exchange for the jump in recall@1 from 0.27 to 0.50, and would be much faster on the GPU.

**Answer quality** (hybrid pipeline, strict prompt)

- **Refusals:** 5 of 5 questions the documents can't answer (Django, PostgreSQL, the World Cup...) got "I don't know based on the provided documents." With the original prompt it answered some out-of-scope questions from its own knowledge, such as the capital of Australia.
- **Faithfulness:** an LLM judge splits each answer into claims and checks each one against the retrieved context. 19 of 21 answers were fully supported, and 71 of 76 claims (93%). One question was refused because its answer chunk wasn't retrieved.
- **Where it fails:** for the lambda question the right chunk wasn't retrieved, and Qwen answered from its own knowledge anyway (0 of 4 claims supported). The judge is the same Qwen model that writes the answers, so these numbers are a rough signal rather than an independent score.

## Setup

Python 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./setup_ollama.sh   # installs Ollama and pulls qwen3:8b
```

Then either open `notebook/main.ipynb` and run the cells top to bottom, or ask a question from the command line:

```bash
PYTHONPATH=src python -m rag "How do Python decorators work?"
```

## Demo

A small web UI on semantic chunks + dense retrieval + reranker + Qwen, the setup with the best recall@5, showing the answer and its sources. It reads the `documents_semantic` collection, so run the notebook once first:

```bash
./run_demo.sh
```

Then open the URL it prints (normally http://127.0.0.1:7860). The script starts Ollama if it isn't already running.

## Layout

- `notebook/main.ipynb`: the full walkthrough and all experiments (chunking comparison, retrieval eval, reranking, latency, refusals, faithfulness).
- `src/rag/`: the same code as importable modules.
  - `ingestion.py`: loads `.txt` and `.pdf` files.
  - `chunking.py`: recursive and semantic chunking.
  - `embeddings.py`, `vectorstore.py`: embedding model and Chroma store.
  - `retrieval.py`: dense, BM25 and hybrid retrievers, and reranking.
  - `generation.py`: prompt, context building and the Ollama call.
  - `evaluation.py`: the eval set, recall@k and MRR.
  - `app.py`: the Gradio demo.

## Notes

- The sample data in `data/` was generated by AI, so don't take it as gospel.
- `qwen3:8b` fits in 16 GB of VRAM. Change `MODEL` in `setup_ollama.sh` if you want something else.
- The vector store is saved to `data/vector_store/`. Chunk IDs are content hashes, so re-running upserts instead of duplicating.
- Semantic chunking uses `SemanticChunker` from `langchain-experimental`, which LangChain is no longer maintaining.
