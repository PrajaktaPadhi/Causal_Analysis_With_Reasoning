"""Evidence retrieval: find dialogue spans and call IDs relevant to a causal query."""
import platform
from pathlib import Path
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.models import EvidenceSpan


class EvidenceRetriever:
    """Retrieve conversation spans (evidence) by semantic similarity to the query."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_type: str = "faiss",
        top_k_spans: int = 50,
        top_k_conversations: int = 20,
    ):
        self.model_name = model_name
        self.index_type = index_type
        self.top_k_spans = top_k_spans
        self.top_k_conversations = top_k_conversations
        self.model: SentenceTransformer | None = None
        self._texts: List[str] = []
        self._spans: List[EvidenceSpan] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index = None

    def load_model(self) -> None:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def build_index(self, text_span_pairs: List[tuple[str, EvidenceSpan]]) -> None:
        """Build search index from (text, EvidenceSpan) list."""
        if not text_span_pairs:
            self._texts = []
            self._spans = []
            self._embeddings = None
            self._faiss_index = None
            return

        self.load_model()
        self._texts = [t for t, _ in text_span_pairs]
        self._spans = [s for _, s in text_span_pairs]
        # Use smaller batch_size to reduce memory and avoid segfault on macOS ARM with large corpora
        batch_size = min(64, max(8, len(self._texts) // 100))
        emb = self.model.encode(
            self._texts,
            show_progress_bar=len(self._texts) > 100,
            batch_size=batch_size,
        )
        self._embeddings = np.ascontiguousarray(np.array(emb).astype(np.float32))

        # FAISS can segfault on macOS (ARM/Intel); use exact search there for stability
        use_faiss = self.index_type == "faiss" and platform.system() != "Darwin"
        if use_faiss:
            try:
                import faiss
                d = self._embeddings.shape[1]
                index = faiss.IndexFlatIP(d)
                emb_copy = np.ascontiguousarray(self._embeddings.copy())
                faiss.normalize_L2(emb_copy)
                index.add(emb_copy)
                self._faiss_index = index
            except (ImportError, Exception):
                self._faiss_index = None
                self.index_type = "exact"
        else:
            if platform.system() == "Darwin" and self.index_type == "faiss":
                self.index_type = "exact"
            self._faiss_index = None

    def search(
        self,
        query: str,
        outcome_event: str | None = None,
    ) -> List[EvidenceSpan]:
        """
        Return top-k evidence spans for the query. Optionally boost by outcome_event.
        """
        if not self._spans:
            return []

        self.load_model()
        q_emb = self.model.encode([query], normalize_embeddings=(self._faiss_index is not None))
        q_emb = np.array(q_emb).astype(np.float32)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_emb, min(self.top_k_spans, len(self._spans)))
            indices = indices[0]
            scores = scores[0]
        else:
            # Exact cosine similarity
            dots = np.dot(self._embeddings, q_emb.T).ravel()
            norms_q = np.linalg.norm(q_emb)
            if norms_q > 0:
                dots = dots / (np.linalg.norm(self._embeddings, axis=1) * norms_q + 1e-9)
            indices = np.argsort(-dots)[: self.top_k_spans]
            scores = dots[indices]

        # Deduplicate by conversation_id and limit conversations
        seen_calls: set[str] = set()
        result: List[EvidenceSpan] = []
        for idx in indices:
            if idx < 0 or idx >= len(self._spans):
                continue
            span = self._spans[idx]
            span.score = float(scores[len(result)]) if len(result) < len(scores) else 0.0
            if span.conversation_id not in seen_calls:
                seen_calls.add(span.conversation_id)
                if len(seen_calls) > self.top_k_conversations:
                    continue
            result.append(span)
            if len(result) >= self.top_k_spans:
                break

        return result

    def save(self, path: str | Path) -> None:
        """Save model and index to disk (index as numpy + span metadata)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.load_model()
        self.model.save(str(path / "encoder"))
        if self._embeddings is not None:
            np.save(path / "embeddings.npy", self._embeddings)
        # Save span metadata for reload
        import json
        meta = [
            {
                "conversation_id": s.conversation_id,
                "start_turn_id": s.start_turn_id,
                "end_turn_id": s.end_turn_id,
                "text": s.text,
                "speaker_summary": s.speaker_summary,
            }
            for s in self._spans
        ]
        with open(path / "spans.json", "w") as f:
            json.dump(meta, f, indent=0)

    def load(self, path: str | Path) -> None:
        """Load model and index from disk."""
        path = Path(path)
        self.model = SentenceTransformer(str(path / "encoder"))
        emb_path = path / "embeddings.npy"
        if emb_path.exists():
            self._embeddings = np.load(emb_path).astype(np.float32)
        import json
        with open(path / "spans.json") as f:
            meta = json.load(f)
        self._spans = [
            EvidenceSpan(
                conversation_id=m["conversation_id"],
                start_turn_id=m["start_turn_id"],
                end_turn_id=m["end_turn_id"],
                text=m["text"],
                speaker_summary=m.get("speaker_summary"),
            )
            for m in meta
        ]
        self._texts = [s.text for s in self._spans]
        # Skip FAISS on macOS to avoid segfault; use exact search
        if self._embeddings is not None and self.index_type == "faiss" and platform.system() != "Darwin":
            try:
                import faiss
                d = self._embeddings.shape[1]
                index = faiss.IndexFlatIP(d)
                faiss.normalize_L2(self._embeddings)
                index.add(self._embeddings)
                self._faiss_index = index
            except ImportError:
                pass
        else:
            self._faiss_index = None
