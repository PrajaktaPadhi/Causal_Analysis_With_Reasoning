"""Data models for conversations, outcomes, and explanations."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    """A single dialogue turn."""
    turn_id: int
    speaker: str  # e.g. "agent", "customer"
    text: str
    timestamp: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_span_text(self) -> str:
        return f"[{self.speaker}] {self.text}"


@dataclass
class Conversation:
    """A single conversation (call) with turns and optional outcome."""
    conversation_id: str  # Call ID
    turns: list[Turn]
    outcome_event: str | None = None
    outcome_label: str | None = None  # e.g. "escalation", "refund"
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_turn(self, turn_id: int) -> Turn | None:
        for t in self.turns:
            if t.turn_id == turn_id:
                return t
        return None

    def span_text_between(self, start_turn_id: int, end_turn_id: int) -> str:
        parts = []
        for t in self.turns:
            if start_turn_id <= t.turn_id <= end_turn_id:
                parts.append(t.to_span_text())
        return "\n".join(parts)


@dataclass
class EvidenceSpan:
    """A span of dialogue used as evidence (traceable to corpus)."""
    conversation_id: str
    start_turn_id: int
    end_turn_id: int
    text: str
    speaker_summary: str | None = None  # e.g. "agent then customer"
    score: float = 0.0

    @property
    def call_id(self) -> str:
        return self.conversation_id


@dataclass
class CausalFactor:
    """A causal factor identified in the analysis."""
    name: str
    description: str
    evidence_span_ids: list[str] = field(default_factory=list)  # refs to conversation_id or span id
    direction: str = "contributes"  # contributes | mitigates


@dataclass
class CausalExplanation:
    """Structured output for Task 1: query-driven causal explanation."""
    query: str
    outcome_event: str
    summary: str
    factors: list[CausalFactor]
    evidence_spans: list[EvidenceSpan]
    call_ids: list[str]  # distinct conversation IDs used as evidence (for ID recall)
    raw_response: str = ""

    def get_call_ids_set(self) -> set[str]:
        return set(self.call_ids)


@dataclass
class TurnContext:
    """One turn in the multi-turn interaction (Task 2)."""
    query: str
    explanation: CausalExplanation | None
    role: str = "user"  # user | system


@dataclass
class SessionState:
    """State for multi-turn context-aware handling (Task 2)."""
    session_id: str
    turns: list[TurnContext] = field(default_factory=list)
    accumulated_call_ids: set[str] = field(default_factory=set)
    accumulated_factors: list[CausalFactor] = field(default_factory=list)
    last_outcome_event: str | None = None

    def add_turn(self, query: str, explanation: CausalExplanation | None) -> None:
        self.turns.append(TurnContext(query=query, explanation=explanation))
        if explanation:
            self.accumulated_call_ids.update(explanation.get_call_ids_set())
            self.accumulated_factors = list(
                {f.name: f for f in self.accumulated_factors + explanation.factors}.values()
            )
            if explanation.outcome_event:
                self.last_outcome_event = explanation.outcome_event
