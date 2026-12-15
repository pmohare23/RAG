from typing import List

from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_docs(documents,chunk_size=1000,chunk_overlap=150):
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n","\n"," ",""]
    )
    split_docs=text_splitter.split_documents(documents)
    print(f"Split {len(documents)} to {len(split_docs)} chunks")
    return split_docs


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model):
        self.model = model
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, show_progress_bar=False).tolist()
    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def semantic_split_docs(documents, embedding_manager, buffer_size=1, threshold_type="percentile", threshold_amount=80, min_chunk_size=200, max_chunk_size=1000):
    chunker = SemanticChunker(
        SentenceTransformerEmbeddings(embedding_manager.model),
        buffer_size=buffer_size,
        breakpoint_threshold_type=threshold_type,
        breakpoint_threshold_amount=threshold_amount,
        min_chunk_size=min_chunk_size,
    )
    capper = RecursiveCharacterTextSplitter(chunk_size=max_chunk_size, chunk_overlap=150, separators=["\n\n", "\n", " ", ""])

    out = []
    for doc in chunker.split_documents(documents):
        pieces = capper.split_documents([doc]) if len(doc.page_content) > max_chunk_size else [doc]
        for p in pieces:
            if len(p.page_content.strip()) < 50:
                continue
            p.metadata['chunker'] = 'semantic'
            out.append(p)
    print(f"Split {len(documents)} to {len(out)} semantic chunks")
    return out
