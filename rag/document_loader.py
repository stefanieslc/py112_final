import json
import re


class DocumentProcessor:
    """Reads, cleans, and chunks .txt and .json documents."""

    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _format_json(self, data, prefix: str = "") -> str:
        """Converts JSON structures into readable key-value lines for embedding."""
        lines = []
        if isinstance(data, dict):
            for key, value in data.items():
                label = f"{prefix}{key}"
                if isinstance(value, (dict, list)):
                    lines.append(f"{label}:")
                    lines.append(self._format_json(value, prefix="  "))
                else:
                    lines.append(f"{label}: {value}")
        elif isinstance(data, list):
            for idx, item in enumerate(data, start=1):
                lines.append(f"{prefix}--- Record {idx} ---")
                lines.append(self._format_json(item, prefix=prefix))
        else:
            lines.append(f"{prefix}{data}")
        return "\n".join(lines)

    def clean_text(self, text: str) -> str:
        """Normalizes extra whitespace while keeping text readable."""
        return re.sub(r"\s+", " ", text).strip()

    def extract_text(self, file_name: str, file_bytes: bytes) -> str:
        """Extracts text from .txt or .json files."""
        lower_name = file_name.lower()
        if lower_name.endswith(".json"):
            parsed = json.loads(file_bytes.decode("utf-8"))
            return self._format_json(parsed)
        elif lower_name.endswith(".txt"):
            raw = file_bytes.decode("utf-8", errors="ignore")
            return self.clean_text(raw)
        else:
            raise ValueError(f"Unsupported file type: {file_name}. Only .txt and .json are allowed.")

    def chunk_text(self, text: str, source_name: str) -> list[dict]:
        """Splits text into overlapping chunks with source metadata."""
        chunks = []
        start = 0
        chunk_id = 0
        step = max(1, self.chunk_size - self.overlap)

        while start < len(text):
            chunk_str = text[start : start + self.chunk_size].strip()
            if chunk_str:
                chunks.append({
                    "source": source_name,
                    "chunk_id": chunk_id,
                    "text": chunk_str,
                })
                chunk_id += 1
            start += step
        return chunks
