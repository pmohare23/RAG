import re
from typing import List, Dict, Any

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import EmbeddingManager
from .vectorstore import VectorStore


class Retriever:
    def __init__(self, vectorstore: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vectorstore
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.3) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            ret_docs = []

            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i, (d_id, doc, meta, dist) in enumerate(zip(ids, documents, metadatas, distances)):
                    similarity_score = 1 - dist
                    if similarity_score >= score_threshold:
                        ret_docs.append({
                            'id': d_id,
                            'content': doc,
                            'metadata': meta,
                            'similarity_score': similarity_score,
                            'distance': dist,
                            'rank': i + 1
                        })
                print(f"Total Documents Retrieved: {len(ret_docs)}")
            else:
                print("No matches")
            return  ret_docs

        except Exception as e:
            print(f"Retrieval Error: {e}")
            raise


class BM25Retriever:
    def __init__(self, documents: List[Any]):
        self.documents = documents
        self.bm25 = BM25Okapi([self._tokenize(doc.page_content) for doc in documents])
        print(f"BM25 index built over {len(documents)} chunks")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        scores = self.bm25.get_scores(self._tokenize(query))
        top_idx = np.argsort(scores)[::-1][:top_k]

        ret_docs = []
        for rank, idx in enumerate(top_idx):
            if scores[idx] <= 0:      # no query term in this chunk
                break
            doc = self.documents[idx]
            ret_docs.append({
                'id': f"chunk_{idx}",
                'content': doc.page_content,
                'metadata': {**doc.metadata, 'doc_index': int(idx)},
                'bm25_score': float(scores[idx]),
                'rank': rank + 1
            })
        return ret_docs


class HybridRetriever:
    def __init__(self, dense: Retriever, sparse: BM25Retriever, dense_weight: float = 0.5, sparse_weight: float = 0.5, rrf_k: int = 60):
        self.dense = dense
        self.sparse = sparse
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5, candidates: int = 10) -> List[Dict[str, Any]]:

        dense_hits = self.dense.retrieve(query, top_k=candidates, score_threshold=-1.0)
        sparse_hits = self.sparse.retrieve(query, top_k=candidates)

        fused = {}
        for weight, hits, source in [(self.dense_weight, dense_hits, 'dense'),(self.sparse_weight, sparse_hits, 'bm25')]:
            seen = set()
            for rank, hit in enumerate(hits):
                key = hit['metadata']['doc_index']
                if key in seen:
                    continue
                seen.add(key)
                entry = fused.setdefault(key, {'content': hit['content'], 'metadata': hit['metadata'],
                                               'rrf_score': 0.0, 'dense_rank': None, 'bm25_rank': None})
                entry['rrf_score'] += weight / (self.rrf_k + rank + 1)
                entry[f'{source}_rank'] = len(seen)

        results = sorted(fused.values(), key=lambda d: d['rrf_score'], reverse=True)[:top_k]
        for i, r in enumerate(results):
            r['rank'] = i + 1
        print(f"Hybrid: {len(dense_hits)} dense + {len(sparse_hits)} BM25 candidates -> top {len(results)}")
        return results


def rerank(reranker, query, docs, k=5):
    scores = reranker.predict([(query, d['content']) for d in docs])
    return [docs[i] for i in np.argsort(scores)[::-1][:k]]
