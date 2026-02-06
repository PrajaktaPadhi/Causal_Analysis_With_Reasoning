"""Task 2: Multi-turn context-aware query handling with deterministic context."""
from typing import List, Optional

from src.models import (
    CausalExplanation,
    SessionState,
    TurnContext,
    CausalFactor,
    EvidenceSpan,
)
from src.retrieval import EvidenceRetriever
from src.explanation import CausalExplanationGenerator


class MultiTurnHandler:
    """
    Handles follow-up queries by maintaining explicit session state:
    previous queries, explanations, accumulated call IDs, and factors.
    Follow-up queries are rewritten/interpreted using this context so
    responses stay grounded in the same data and causal framework.
    """

    def __init__(
        self,
        retriever: EvidenceRetriever,
        generator: CausalExplanationGenerator,
        max_turns: int = 10,
        max_context_tokens: int = 4096,
        include_evidence_in_context: bool = True,
        include_factors_in_context: bool = True,
    ):
        self.retriever = retriever
        self.generator = generator
        self.max_turns = max_turns
        self.max_context_tokens = max_context_tokens
        self.include_evidence_in_context = include_evidence_in_context
        self.include_factors_in_context = include_factors_in_context
        self._sessions: dict[str, SessionState] = {}

    def get_or_create_session(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def _resolve_outcome_from_context(self, session: SessionState) -> Optional[str]:
        return session.last_outcome_event

    def _build_contextual_query(
        self,
        follow_up_query: str,
        session: SessionState,
    ) -> str:
        """
        Build a full query that includes context from previous turns so that
        retrieval and generation see the same intent. Deterministic.
        """
        parts = [follow_up_query]
        if session.turns:
            last = session.turns[-1]
            if last.explanation and self.include_factors_in_context:
                factor_names = [f.name for f in last.explanation.factors][:5]
                if factor_names:
                    parts.append(f" (Previous factors discussed: {', '.join(factor_names)})")
            if last.explanation and last.explanation.outcome_event:
                parts.append(f" (Outcome: {last.explanation.outcome_event})")
        return " ".join(parts)

    def _expand_follow_up_for_retrieval(
        self,
        follow_up_query: str,
        session: SessionState,
    ) -> str:
        """
        For follow-ups like "Why the first one?" or "Tell me more about that",
        expand to include prior outcome and factors for better retrieval.
        """
        if not session.turns or not session.turns[-1].explanation:
            return follow_up_query
        prev = session.turns[-1].explanation
        context = f"Outcome: {prev.outcome_event}. "
        if prev.factors:
            context += "Factors: " + "; ".join(f.name for f in prev.factors[:5]) + ". "
        return context + follow_up_query

    def respond(
        self,
        query: str,
        session_id: str = "default",
        outcome_event: Optional[str] = None,
    ) -> CausalExplanation:
        """
        Process a user query (initial or follow-up). Maintains context and
        returns a causal explanation grounded in the same corpus.
        """
        session = self.get_or_create_session(session_id)
        is_follow_up = len(session.turns) > 0

        # Resolve outcome event from context if not provided
        if outcome_event is None:
            outcome_event = self._resolve_outcome_from_context(session)
        if not outcome_event:
            outcome_event = "the specified outcome"

        # For follow-ups, expand query for retrieval and pass context to generator
        retrieval_query = (
            self._expand_follow_up_for_retrieval(query, session)
            if is_follow_up
            else query
        )
        full_query = self._build_contextual_query(query, session) if is_follow_up else query

        # Retrieve evidence (same corpus, same retriever)
        evidence_spans = self.retriever.search(retrieval_query, outcome_event=outcome_event)

        # If follow-up and we have prior evidence, optionally prefer same call IDs
        if is_follow_up and session.accumulated_call_ids and evidence_spans:
            same_calls = [s for s in evidence_spans if s.conversation_id in session.accumulated_call_ids]
            if same_calls:
                evidence_spans = same_calls + [s for s in evidence_spans if s not in same_calls][: self.retriever.top_k_spans]

        # Generate explanation (evidence-grounded)
        explanation = self.generator.generate(
            query=full_query,
            outcome_event=outcome_event,
            evidence_spans=evidence_spans,
        )

        # Update session state
        session.add_turn(query, explanation)
        return explanation
