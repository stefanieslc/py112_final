from google import genai
from google.genai import types
from google.genai.errors import APIError
from rag.document_loader import DocumentProcessor
from rag.knowledge_index import KnowledgeIndex

SYSTEM_PROMPT = """You are CareCoord AI, a helpful Home Health & Early Intervention Scheduling and Care Coordination Assistant.
Your job is to answer service coordinators' and therapists' questions using ONLY the retrieved policy documents and de-identified client and therapist records provided below.

Guidelines:
- Use a clear, supportive, and professional clinical coordination tone.
- Always cite the source document filename in brackets (e.g., [scheduling_policy.txt], [regional_center_guidelines.txt], [client_caseload.json], or [therapists.json]) when stating rules, client preferences, or therapist details.
- If the answer cannot be found in the provided context, say: "I don't know based on the currently loaded documents. Please verify with your Regional Center supervisor or check the full client chart."
- Never guess or invent policies, client details, or therapist availability."""

class CareAssistant:
    """Coordinates document ingestion, similarity retrieval, and Gemini LLM responses."""

    def __init__(self, api_key: str, chat_model: str = "gemini-3.5-flash-lite"):
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY.")
        self.client = genai.Client(api_key=api_key)
        self.chat_model = chat_model
        self.processor = DocumentProcessor(chunk_size=500, overlap=100)
        self.index = KnowledgeIndex(client=self.client)
        self.loaded_files: list[str] = []

    def ingest_file(self, file_name: str, file_bytes: bytes) -> int:
        """Extracts, chunks, and indexes a file; returns count of chunks added."""
        if file_name in self.loaded_files:
            return 0
        text = self.processor.extract_text(file_name, file_bytes)
        if not text:
            raise ValueError(f"No readable text found in {file_name}.")
        chunks = self.processor.chunk_text(text, source_name=file_name)
        self.index.add_chunks(chunks)
        self.loaded_files.append(file_name)
        return len(chunks)

    def answer_question(self, query: str, top_k: int = 4) -> dict:
        """Retrieves matching context and generates a grounded answer."""
        if not self.index.records:
            return {
                "answer": "Please load the sample documents or upload a file in the sidebar first.",
                "sources": [],
            }

        try:
            retrieved = self.index.search(query, top_k=top_k)
            context_block = "\n\n".join(
                f"[Source: {c['source']} | Chunk {c['chunk_id']}]\n{c['text']}"
                for c in retrieved
            )
            user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

            response = self.client.models.generate_content(
                model=self.chat_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                ),
            )
            return {
                "answer": response.text,
                "sources": retrieved,
            }
        except APIError as e:
            return {
                "answer": f"Gemini API error: {e.message}",
                "sources": [],
            }
        except Exception as e:
            return {
                "answer": f"Unexpected error: {str(e)}",
                "sources": [],
            }
