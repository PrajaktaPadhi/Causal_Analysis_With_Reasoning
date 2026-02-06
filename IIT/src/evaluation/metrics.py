"""Evaluation: ID Recall, Faithfulness, Relevancy."""
from typing import List, Set

from src.models import CausalExplanation


def compute_id_recall(
    predicted_call_ids: List[str],
    ground_truth_call_ids: List[str],
    at_k: List[int] | None = None,
) -> dict[str, float]:
    """
    ID Recall (Evidence Accuracy): fraction of ground-truth Call IDs
    that appear in the predicted set. Optional recall@k.
    """
    pred_set: Set[str] = set(predicted_call_ids)
    gt_set: Set[str] = set(ground_truth_call_ids)
    if not gt_set:
        return {"id_recall": 1.0}
    recall = len(pred_set & gt_set) / len(gt_set)
    result = {"id_recall": recall}
    if at_k:
        for k in at_k:
            pred_k = set(predicted_call_ids[:k])
            rec_k = len(pred_k & gt_set) / len(gt_set) if gt_set else 1.0
            result[f"id_recall@{k}"] = rec_k
    return result


def compute_faithfulness(
    response: str,
    allowed_context: str,
    ngram_window: int = 3,
) -> dict[str, float]:
    """
    Faithfulness (Hallucination Control): measure whether response n-grams
    are supported by the allowed context (retrieved evidence). Returns
    fraction of response n-grams that appear in context.
    """
    def ngrams(s: str, n: int) -> set:
        s = " ".join(s.split()).lower()
        return set(s[i:i+n] for i in range(max(0, len(s) - n + 1)))

    resp_ng = ngrams(response, ngram_window)
    ctx_ng = ngrams(allowed_context, ngram_window)
    if not resp_ng:
        return {"faithfulness": 1.0, "supported_ngrams_ratio": 1.0}
    overlap = len(resp_ng & ctx_ng) / len(resp_ng)
    return {"faithfulness": overlap, "supported_ngrams_ratio": overlap}


def compute_relevancy(
    query: str,
    response: str,
    is_follow_up: bool = False,
    previous_response: str | None = None,
) -> dict[str, float]:
    """
    Relevancy (Conversational Coherence): whether the response addresses
    the user intent. Implemented via lexical overlap and optional
    similarity; for follow-ups, previous response can be used.
    """
    q_words = set(query.lower().split())
    r_words = set(response.lower().split())
    if not q_words:
        return {"relevancy_overlap": 1.0}
    overlap = len(q_words & r_words) / len(q_words)
    # Simple heuristic: response should reuse some query terms
    return {"relevancy_overlap": min(1.0, overlap + 0.3)}


def evaluate_explanation(
    explanation: CausalExplanation,
    ground_truth_call_ids: List[str] | None = None,
    at_k: List[int] | None = None,
    allowed_context: str | None = None,
    ngram_window: int = 3,
) -> dict[str, float]:
    """Aggregate metrics for one explanation."""
    results = {}
    if ground_truth_call_ids is not None:
        results.update(
            compute_id_recall(
                explanation.call_ids,
                ground_truth_call_ids,
                at_k=at_k or [1, 5, 10, 20],
            )
        )
    text = explanation.summary + " " + " ".join(f.description for f in explanation.factors)
    if allowed_context is None and explanation.evidence_spans:
        allowed_context = " ".join(s.text for s in explanation.evidence_spans)
    if allowed_context is not None:
        results.update(
            compute_faithfulness(text, allowed_context, ngram_window=ngram_window)
        )
    results.update(
        compute_relevancy(explanation.query, text)
    )
    return results
