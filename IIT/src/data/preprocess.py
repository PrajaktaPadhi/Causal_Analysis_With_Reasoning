"""Preprocess corpus: normalize, filter, and build span-level index for retrieval."""
from pathlib import Path
import json
import re

from src.models import Conversation, EvidenceSpan


def preprocess_corpus(
    conversations: list[Conversation],
    outcome_labels: dict[str, str] | None = None,
    min_turns: int = 1,
    min_turn_chars: int = 2,
) -> list[Conversation]:
    """Normalize and filter conversations. Attach outcome labels if provided."""
    result = []
    for c in conversations:
        # Attach labels
        if outcome_labels and c.conversation_id in outcome_labels:
            c.outcome_event = outcome_labels[c.conversation_id]
            c.outcome_label = c.outcome_event

        # Filter turns
        turns = [t for t in c.turns if t.text and len(t.text.strip()) >= min_turn_chars]
        if len(turns) < min_turns:
            continue

        # Normalize turn ids
        for i, t in enumerate(turns):
            t.turn_id = i
        c.turns = turns
        result.append(c)
    return result


def build_span_index(
    conversations: list[Conversation],
    min_span_length: int = 10,
    max_span_length: int = 512,
    window_turns: int = 3,
) -> list[tuple[str, EvidenceSpan]]:
    """
    Build (text, EvidenceSpan) pairs for retrieval. Each span is a contiguous
    window of turns. Only conversations with outcome_event are included for
    causal analysis.
    """
    index: list[tuple[str, EvidenceSpan]] = []
    for c in conversations:
        if not c.outcome_event:
            continue
        turns = c.turns
        for i in range(len(turns)):
            for w in range(1, window_turns + 1):
                end = min(i + w, len(turns))
                span_turns = turns[i:end]
                text = "\n".join(t.to_span_text() for t in span_turns)
                text = _normalize_text(text)
                if len(text) < min_span_length:
                    continue
                if len(text) > max_span_length:
                    text = text[: max_span_length - 3] + "..."
                start_id = span_turns[0].turn_id
                end_id = span_turns[-1].turn_id
                speakers = " ".join(sorted({t.speaker for t in span_turns}))
                span = EvidenceSpan(
                    conversation_id=c.conversation_id,
                    start_turn_id=start_id,
                    end_turn_id=end_id,
                    text=text,
                    speaker_summary=speakers,
                )
                index.append((text, span))
    return index


def _normalize_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s)
    return s.strip()
