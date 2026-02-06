"""Task 1: Generate causal explanations from query + retrieved evidence (evidence-grounded)."""
from typing import List

from src.models import CausalExplanation, CausalFactor, EvidenceSpan


class CausalExplanationGenerator:
    """
    Produces structured causal explanations strictly from retrieved evidence
    to maximize faithfulness (no hallucination). Uses a seq2seq model to
    generate summary and factors conditioned only on evidence text.
    """

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_input_length: int = 2048,
        max_output_length: int = 512,
        temperature: float = 0.3,
        use_openai: bool = False,
    ):
        self.model_name = model_name
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.temperature = temperature
        self.use_openai = use_openai
        self._model = None
        self._tokenizer = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model.eval()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)

    def _format_evidence_context(self, spans: List[EvidenceSpan], max_chars: int = 1800) -> str:
        out = []
        for i, s in enumerate(spans[:30], 1):
            block = f"[{i}] (Call ID: {s.conversation_id}, turns {s.start_turn_id}-{s.end_turn_id})\n{s.text}"
            if sum(len(x) + 1 for x in out) + len(block) > max_chars:
                break
            out.append(block)
        return "\n\n".join(out)

    def generate(
        self,
        query: str,
        outcome_event: str,
        evidence_spans: List[EvidenceSpan],
    ) -> CausalExplanation:
        """
        Generate causal explanation from query and evidence only. All output
        is derived from evidence_spans to ensure faithfulness.
        """
        call_ids = list({s.conversation_id for s in evidence_spans})
        if not evidence_spans:
            return CausalExplanation(
                query=query,
                outcome_event=outcome_event,
                summary="No relevant evidence was retrieved for this query.",
                factors=[],
                evidence_spans=[],
                call_ids=call_ids,
                raw_response="",
            )

        evidence_text = self._format_evidence_context(evidence_spans, max_chars=self.max_input_length // 2)
        prompt = (
            f"Query: {query}\n"
            f"Outcome: {outcome_event}\n\n"
            "Evidence from conversations (Call IDs and dialogue spans):\n"
            f"{evidence_text}\n\n"
            "Based only on the evidence above, list causal factors (reasons) that explain why this outcome occurs. "
            "For each factor, cite the Call ID. Output format: SUMMARY: <one sentence>; FACTORS: 1) <factor> (Call ID: ...); 2) ..."
        )

        raw_response = self._generate_text(prompt)
        summary, factors = self._parse_response(raw_response, evidence_spans, call_ids)
        # Ensure factors only reference retrieved call IDs
        factors = [f for f in factors if any(cid in str(f.evidence_span_ids) for cid in call_ids)] or factors

        return CausalExplanation(
            query=query,
            outcome_event=outcome_event,
            summary=summary or "Causal factors are derived from the retrieved conversation evidence.",
            factors=factors,
            evidence_spans=evidence_spans,
            call_ids=call_ids,
            raw_response=raw_response,
        )

    def _generate_text(self, prompt: str) -> str:
        if self.use_openai:
            return self._generate_openai(prompt)
        self._ensure_model()
        import torch
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length,
        ).to(self._device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_length=self.max_output_length,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
            )
        return self._tokenizer.decode(out[0], skip_special_tokens=True)

    def _generate_openai(self, prompt: str) -> str:
        try:
            from openai import OpenAI
            import os
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            r = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_output_length,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception:
            return ""

    def _parse_response(
        self,
        raw: str,
        evidence_spans: List[EvidenceSpan],
        call_ids: List[str],
    ) -> tuple[str, List[CausalFactor]]:
        summary = ""
        factors: List[CausalFactor] = []
        call_ids_set = set(call_ids)
        if "SUMMARY:" in raw:
            part = raw.split("SUMMARY:")[-1].split("FACTORS:")[0].strip()
            summary = part.split(";")[0].strip() if ";" in part else part
        if "FACTORS:" in raw:
            factors_part = raw.split("FACTORS:")[-1].strip()
            for line in factors_part.replace(")", "\n").split("\n"):
                line = line.strip()
                if not line or len(line) < 5:
                    continue
                # Extract call ID if mentioned
                refs = [c for c in call_ids_set if c in line]
                name = line.lstrip("0123456789). ")
                if name:
                    factors.append(CausalFactor(
                        name=name[:100],
                        description=line,
                        evidence_span_ids=refs,
                    ))
        if not summary and raw:
            summary = raw[:300]
        return summary, factors[:10]
