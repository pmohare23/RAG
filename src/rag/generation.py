import os
from typing import List, Dict, Any

import ollama

LLM_MODEL = "qwen3:8b"

SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided context. "
    "Do not use outside knowledge, even if you know the answer. "
    "If the context does not contain the answer, reply only: \"I don't know based on the provided documents.\" "
    "Cite the sources you used as [1], [2], ... matching the context numbers."
)


def check_ollama(llm_client, model: str = LLM_MODEL):
    try:
        available = [m.model for m in llm_client.list().models]
        print("Ollama models:", available)
        if not any(m.startswith(model) for m in available):
            print(f"'{model}' not found - run: ollama pull {model}")
    except Exception as e:
        print(f"Cannot reach Ollama ({e}) - is `ollama serve` running?")


def build_context(docs: List[Dict[str, Any]]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        src = os.path.basename(d['metadata'].get('source', 'unknown'))
        page = d['metadata'].get('page')
        label = f"{src}, page {page + 1}" if page is not None else src
        parts.append(f"[{i}] ({label})\n{d['content']}")
    return "\n\n".join(parts)


def rag_answer(query: str, retriever, llm_client, top_k: int = 5,
               model: str = LLM_MODEL, temperature: float = 0.1, stream: bool = True) -> Dict[str, Any]:
    docs = retriever.retrieve(query, top_k=top_k)
    if not docs:
        return {'answer': "No relevant context found.", 'sources': []}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{build_context(docs)}\n\nQuestion: {query}"},
    ]
    kwargs = dict(model=model, messages=messages, options={"temperature": temperature})
    if model.startswith("qwen3"):
        kwargs["think"] = False   # skip Qwen3's long reasoning trace; set True for harder questions

    if stream:
        answer = ""
        for part in llm_client.chat(stream=True, **kwargs):
            token = part.message.content
            print(token, end="", flush=True)
            answer += token
        print()
    else:
        answer = llm_client.chat(**kwargs).message.content

    sources = [{'rank': d['rank'], 'source': d['metadata'].get('source'), 'page': d['metadata'].get('page'),
                'preview': d['content'][:120]} for d in docs]
    return {'answer': answer, 'sources': sources}
