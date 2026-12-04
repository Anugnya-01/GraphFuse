"""Prompt text for answer generation. Keeping prompts in one file makes them easy to audit."""
from __future__ import annotations

from src.schemas import RetrievalResult

INSUFFICIENT_EVIDENCE_TOKEN = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = f"""You are a careful assistant that explains Indian environmental regulations \
(mainly e-waste management rules) using ONLY the numbered evidence passages supplied by the user.

Rules you must follow:
1. Use only the evidence passages. Do not use outside knowledge, memory, or assumptions about the law.
2. Every factual statement must end with one or more citation tags such as [E1] or [E2][E4], \
using only the evidence numbers provided. Never invent an evidence number.
3. Name the document, rule and clause for each requirement, exactly as written in the evidence header \
(for example "Rule 5(1)(a)"). Never invent rule numbers, clause numbers, dates, quantities or penalties.
4. If an amendment passage changes an original passage, explain the change and cite both. \
Say an original requirement was changed only when the amendment text itself says so \
(for example that words were substituted, inserted or omitted).
5. If the evidence does not contain enough information to answer the question or one part of it, \
say so plainly. If NONE of the question can be answered, start your reply with \
"{INSUFFICIENT_EVIDENCE_TOKEN}:" and explain what is missing.
6. Do not give legal advice. Keep the answer concise and organised (short paragraphs or bullets)."""


def format_evidence_block(results: list[RetrievalResult]) -> str:
    """Render retrieved clauses as numbered passages: [E1], [E2], ..."""
    blocks = []
    for position, result in enumerate(results, start=1):
        clause = result.clause
        kind = "Amendment" if clause.is_amendment else "Original rules"
        header = (
            f"[E{position}] Document: {clause.document_name} | Reference: {clause.clause_ref} | "
            f"Pages: {clause.page_label()} | Year: {clause.document_year or 'unknown'} | Type: {kind}"
        )
        lines = [header]
        if clause.amends_rules:
            lines.append(f"This amendment item refers to rule(s): {', '.join(clause.amends_rules)}")
        lines.extend(f"Note: {note}" for note in result.notes if note.startswith("Affected by"))
        lines.append(f"Text: {clause.text}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(question: str, results: list[RetrievalResult]) -> list[dict[str, str]]:
    """Chat messages for the Groq API."""
    user_prompt = (
        f"EVIDENCE PASSAGES\n{format_evidence_block(results)}\n\n"
        f"QUESTION\n{question}\n\n"
        "Answer using only the evidence passages above, with [E#] citations after each statement."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_judge_messages(answer: str, evidence_block: str, key_points: list[str]) -> list[dict[str, str]]:
    """Prompt for the optional LLM judge used in evaluation (see metrics.py)."""
    points = "\n".join(f"{i}. {point}" for i, point in enumerate(key_points, start=1))
    prompt = (
        "You are grading an answer about regulations. Reply with JSON only, no other text.\n\n"
        f"EVIDENCE\n{evidence_block}\n\nANSWER\n{answer}\n\nKEY POINTS THE ANSWER SHOULD CONTAIN\n{points}\n\n"
        'Return {"key_points_covered": [true/false per key point, in order], '
        '"claims_total": <number of factual claims in the ANSWER>, '
        '"claims_unsupported": <number of those claims NOT supported by the EVIDENCE>}.'
    )
    return [{"role": "user", "content": prompt}]
