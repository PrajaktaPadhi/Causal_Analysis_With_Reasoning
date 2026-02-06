"""Load conversational corpus and outcome labels."""
from pathlib import Path
import json

from src.models import Conversation, Turn


def load_corpus(corpus_dir: str | Path, transcript_dataset_path: str | Path | None = None) -> list[Conversation]:
    """
    Load conversations. If transcript_dataset_path is set, load from that JSON first
    (Conversational_Transcript_Dataset.json format with 'transcripts' array).
    Then load any additional files from corpus_dir.
    """
    conversations: list[Conversation] = []

    if transcript_dataset_path:
        path = Path(transcript_dataset_path)
        if path.exists():
            conversations.extend(load_conversational_transcript_dataset(path))

    corpus_dir = Path(corpus_dir)
    if corpus_dir.exists():
        skip_path = Path(transcript_dataset_path).resolve() if transcript_dataset_path else None
        for path in sorted(corpus_dir.glob("**/*.json")):
            if skip_path and path.resolve() == skip_path:
                continue
            convs = _load_file(path)
            conversations.extend(convs)
        for path in sorted(corpus_dir.glob("**/*.jsonl")):
            convs = _load_jsonl(path)
            conversations.extend(convs)

    return conversations


def load_conversational_transcript_dataset(path: str | Path) -> list[Conversation]:
    """
    Load the Conversational_Transcript_Dataset.json format.
    Root: { "transcripts": [ { "transcript_id", "intent", "conversation": [ {"speaker", "text"} ], ... } ] }
    Maps: transcript_id -> conversation_id, intent -> outcome_event, conversation -> turns.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    transcripts = data.get("transcripts") or data.get("transcript") or []
    if isinstance(transcripts, dict):
        transcripts = list(transcripts.values()) if transcripts else []
    conversations = []
    for item in transcripts:
        cid = item.get("transcript_id") or item.get("id") or "unknown"
        intent = item.get("intent") or item.get("outcome_event") or "unknown"
        conv_list = item.get("conversation") or item.get("turns") or []
        turns = []
        for i, t in enumerate(conv_list):
            if isinstance(t, str):
                turns.append(Turn(turn_id=i, speaker="unknown", text=t))
            else:
                speaker = (t.get("speaker") or "unknown").strip().lower()
                if speaker not in ("agent", "customer"):
                    speaker = "agent" if "agent" in speaker else "customer"
                turns.append(Turn(
                    turn_id=i,
                    speaker=speaker,
                    text=(t.get("text") or "").strip(),
                    timestamp=item.get("time_of_interaction") if i == 0 else None,
                    extra={},
                ))
        conversations.append(Conversation(
            conversation_id=str(cid),
            turns=turns,
            outcome_event=intent,
            outcome_label=intent,
            metadata={
                "domain": item.get("domain"),
                "reason_for_call": item.get("reason_for_call"),
            },
        ))
    return conversations


def _load_file(path: Path) -> list[Conversation]:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return [_dict_to_conversation(c) for c in data]
    return [_dict_to_conversation(data)]


def _load_jsonl(path: Path) -> list[Conversation]:
    conversations = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            conversations.append(_dict_to_conversation(data))
    return conversations


def _dict_to_conversation(d: dict) -> Conversation:
    cid = d.get("conversation_id") or d.get("call_id") or d.get("id", "unknown")
    turns = []
    for i, t in enumerate(d.get("turns", [])):
        if isinstance(t, str):
            turns.append(Turn(turn_id=i, speaker="unknown", text=t))
        else:
            turns.append(Turn(
                turn_id=t.get("turn_id", i),
                speaker=t.get("speaker", "unknown"),
                text=t.get("text", ""),
                timestamp=t.get("timestamp"),
                extra={k: v for k, v in t.items() if k not in ("turn_id", "speaker", "text", "timestamp")},
            ))
    return Conversation(
        conversation_id=str(cid),
        turns=turns,
        outcome_event=d.get("outcome_event"),
        outcome_label=d.get("outcome_label"),
        metadata={k: v for k, v in d.items() if k not in ("conversation_id", "call_id", "id", "turns", "outcome_event", "outcome_label")},
    )


def load_outcome_labels(labels_path: str | Path) -> dict[str, str]:
    """Load outcome_event per conversation_id from CSV. Columns: conversation_id, outcome_event (or call_id, outcome)."""
    import csv
    path = Path(labels_path)
    if not path.exists():
        return {}

    labels = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("conversation_id") or row.get("call_id", "").strip()
            outcome = row.get("outcome_event") or row.get("outcome", "").strip()
            if cid:
                labels[cid] = outcome
    return labels
