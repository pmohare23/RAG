import hashlib, os
from typing import List, Any

import chromadb
import numpy as np


class VectorStore:
    def __init__(self, collection_name: str = "documents", persist_directory: str = "data/vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document embeddings for RAG", "hnsw:space": "cosine"}
                )
            print(f"Vector store initialized, Collection: {self.collection_name}")
            print(f"Documents already in collection: {self.collection.count()}")
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = hashlib.md5(doc.page_content.encode()).hexdigest()[:16]
            if doc_id in ids:
                continue
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)

            embeddings_list.append(embedding.tolist())

        try:
            stale = set(self.collection.get(include=[])['ids']) - set(ids)
            if stale:
                self.collection.delete(ids=list(stale))
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text
            )
            print(f"Upserted {len(ids)} to vector store")
            print(f"Total documents: {self.collection.count()}")
        except Exception as e:
            print(f"Error adding to vector store: {e}")
            raise
