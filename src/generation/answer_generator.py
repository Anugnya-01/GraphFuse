"""Answer generation with the Groq API, restricted to retrieved evidence.

Safety layers (none of them can *guarantee* a correct legal answer):
1. The prompt forbids outside knowledge and requires [E#] citations.
2. With no evidence at all, the LLM is not called; the app says so.
3. After generation we check that every cited [E#] exists and that every
   "rule N" mentioned in the answer appears in the evidence; problems are
   returned as warnings for the UI to display.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from config.settings import settings
from src.generation.prompt_templates import INSUFFICIENT_EVIDENCE_TOKEN, build_messages
from src.ingestion.clause_parser import find_rule_numbers
from src.schemas import RetrievalResult

_CITATION_GROUP = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")


class MissingAPIKeyError(RuntimeError):
    """Raised when GROQ_API_KEY is not configured."""


@dataclass
class EvidenceAssessment:
    """A rough, rule-based indication of how strong the retrieved evidence is.

    This is NOT a probability. It only summarises simple signals so users know
    when to double-check the original text.
    """

    level: str                    # "none" | "low" | "medium" | "high"
    n_evidence: int
    n_documents: int
    n_agreed_by_both_retrievers: int
    reasons: list[str] = field(default_factory=list)


@dataclass
class GeneratedAnswer:
    answer: str
    insufficient_evidence: bool
    cited_clause_ids: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    unverified_rule_mentions: list[str] = field(default_factory=list)
    evidence_map: dict[str, str] = field(default_factory=dict)   # "E1" -> clause_id
    latency_seconds: float = 0.0
    model: str = ""
    error: str | None = None


def assess_evidence(results: list[RetrievalResult]) -> EvidenceAssessment:
    """Summarise evidence strength from simple, explainable signals."""
    if not results:
        return EvidenceAssessment("none", 0, 0, 0, ["No clauses were retrieved."])
    n_documents = len({r.clause.doc_id for r in results})
    both = sum(1 for r in results if "vector" in r.sources and "bm25" in r.sources)
    top = results[: min(5, len(results))]
    top_both = sum(1 for r in top if "vector" in r.sources and "bm25" in r.sources)

    reasons = [f"{len(results)} clauses from {n_documents} document(s) retrieved."]
    if both:
        reasons.append(f"{both} clause(s) were found by BOTH semantic and keyword search.")
    else:
        reasons.append("No clause was found by both semantic and keyword search.")
    if top_both >= 3:
        level = "high"
    elif top_both >= 1:
        level = "medium"
    else:
        level = "low"
    return EvidenceAssessment(level, len(results), n_documents, both, reasons)


def parse_citations(answer: str) -> list[str]:
    """Return evidence ids such as ['E1', 'E3'] in order of first use."""
    ids: list[str] = []
    for group in _CITATION_GROUP.findall(answer):
        for evidence_id in re.findall(r"E\d+", group):
            if evidence_id not in ids:
                ids.append(evidence_id)
    return ids


def find_unverified_rule_mentions(answer: str, results: list[RetrievalResult]) -> list[str]:
    """Rule numbers named in the answer that appear nowhere in the supplied evidence."""
    known: set[str] = set()
    for result in results:
        clause = result.clause
        if clause.rule_number:
            known.add(clause.rule_number)
        known.update(clause.amends_rules)
        known.update(find_rule_numbers(clause.text))
    return [n for n in find_rule_numbers(answer) if n not in known]


class AnswerGenerator:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 client: Any | None = None) -> None:
        self.model = model or settings.groq_model
        if client is not None:          # injected in tests
            self._client = client
            return
        key = api_key or settings.groq_api_key
        if not key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        from groq import Groq
        self._client = Groq(api_key=key)

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 1200) -> str:
        """Single chat-completion call (also used by the evaluation judge)."""
        response = self._client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.0, max_tokens=max_tokens
        )
        return response.choices[0].message.content or ""

    def generate(self, question: str, results: list[RetrievalResult]) -> GeneratedAnswer:
        if not results:
            return GeneratedAnswer(
                answer=(f"{INSUFFICIENT_EVIDENCE_TOKEN}: no relevant regulatory clauses were retrieved, "
                        "so this question cannot be answered from the loaded documents."),
                insufficient_evidence=True, model=self.model,
            )
        evidence_map = {f"E{i}": r.clause.clause_id for i, r in enumerate(results, start=1)}
        started = time.perf_counter()
        try:
            text = self.complete(build_messages(question, results)).strip()
        except Exception as exc:  # network, rate limit, invalid key, model removed ...
            return GeneratedAnswer(
                answer="", insufficient_evidence=False, evidence_map=evidence_map, model=self.model,
                latency_seconds=time.perf_counter() - started,
                error=f"The Groq API call failed: {exc}",
            )
        latency = time.perf_counter() - started

        cited = parse_citations(text)
        return GeneratedAnswer(
            answer=text,
            insufficient_evidence=text.upper().startswith(INSUFFICIENT_EVIDENCE_TOKEN),
            cited_clause_ids=[evidence_map[c] for c in cited if c in evidence_map],
            invalid_citations=[c for c in cited if c not in evidence_map],
            unverified_rule_mentions=find_unverified_rule_mentions(text, results),
            evidence_map=evidence_map, latency_seconds=latency, model=self.model,
        )
