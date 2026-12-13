import numpy as np
from google import genai

class KnowledgeIndex:
    """Stores document chunks and Gemini embeddings for cosine similarity retrieval."""

    def __init__(self, client: genai.Client, embedding_model: str = "gemini-embedding-001"):
        self.client = client
        self.embedding_model = embedding_model
        self.records: list[dict] = []

    def add_chunks(self, chunks: list[dict]) -> None:
        """Generates embeddings and stores each chunk in memory."""
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        for chunk, emb_obj in zip(chunks, response.embeddings):
            record = {
                **chunk,
                "embedding": np.array(emb_obj.values, dtype=np.float32),
            }
            self.records.append(record)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Returns the top_k most relevant chunks ranked by cosine similarity."""
        if not self.records:
            return []

        q_resp = self.client.models.embed_content(
            model=self.embedding_model,
            contents=[query],
        )
        q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)

        scored = []
        for rec in self.records:
            doc_vec = rec["embedding"]
            denom = (np.linalg.norm(q_vec) * np.linalg.norm(doc_vec)) + 1e-10
            score = float(np.dot(q_vec, doc_vec) / denom)
            scored.append((score, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "source": item[1]["source"],
                "chunk_id": item[1]["chunk_id"],
                "text": item[1]["text"],
                "score": round(item[0], 3),
            }
            for item in scored[:top_k]
        ]

    def clear(self) -> None:
        """Clears all indexed records."""
        self.records = []
