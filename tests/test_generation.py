"""Tests for prompt building, citation checking and the Groq wrapper (with a fake client)."""
import pytest

from src.generation.answer_generator import (
    AnswerGenerator, MissingAPIKeyError, assess_evidence, find_unverified_rule_mentions,
    parse_citations,
)
from src.generation.prompt_templates import build_messages, format_evidence_block
from src.schemas import RetrievalResult
from tests.conftest import ORIGINAL_DOC_ID


class FakeGroq:
    """Mimics client.chat.completions.create(...)."""

    def __init__(self, reply="", raises=None):
        self.reply, self.raises, self.calls = reply, raises, 0
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls += 1
                if outer.raises:
                    raise outer.raises
                message = type("M", (), {"content": outer.reply})
                return type("R", (), {"choices": [type("C", (), {"message": message})]})

        self.chat = type("Chat", (), {"completions": _Completions()})


@pytest.fixture()
def results(clauses):
    picked = [c for c in clauses if c.doc_id == ORIGINAL_DOC_ID and c.clause_ref in ("Rule 3(1)", "Rule 3(2)")]
    return [RetrievalResult(c, 1.0, i, ["vector", "bm25"]) for i, c in enumerate(picked, start=1)]


def test_evidence_block_has_numbered_headers(results):
    block = format_evidence_block(results)
    assert "[E1] Document: Test Fixture Rules, 2099 | Reference: Rule 3(1)" in block
    assert "[E2]" in block and "Text:" in block


def test_messages_forbid_outside_knowledge(results):
    messages = build_messages("What must a producer do?", results)
    assert messages[0]["role"] == "system" and "ONLY" in messages[0]["content"]
    assert "What must a producer do?" in messages[1]["content"]


def test_parse_citations_handles_groups():
    assert parse_citations("A [E1]. B [E2, E3]. C [E1][E4].") == ["E1", "E2", "E3", "E4"]


def test_generate_validates_citations_and_rules(results):
    reply = "Producers must register [E1]. Rule 9 also applies [E7]."
    answer = AnswerGenerator(client=FakeGroq(reply)).generate("q", results)
    assert answer.cited_clause_ids == [results[0].clause.clause_id]
    assert answer.invalid_citations == ["E7"]
    assert answer.unverified_rule_mentions == ["9"]
    assert not answer.insufficient_evidence and answer.error is None


def test_rule_mentions_present_in_evidence_are_accepted(results):
    assert find_unverified_rule_mentions("See rule 3 and rule 4.", results) == []


def test_insufficient_evidence_reply_is_flagged(results):
    reply = "INSUFFICIENT_EVIDENCE: the passages do not cover this."
    assert AnswerGenerator(client=FakeGroq(reply)).generate("q", results).insufficient_evidence


def test_no_results_means_no_llm_call():
    fake = FakeGroq("should not be used")
    answer = AnswerGenerator(client=fake).generate("q", [])
    assert answer.insufficient_evidence and fake.calls == 0


def test_api_failure_is_reported_not_raised(results):
    answer = AnswerGenerator(client=FakeGroq(raises=RuntimeError("rate limit"))).generate("q", results)
    assert answer.error and "rate limit" in answer.error and answer.answer == ""


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setattr("src.generation.answer_generator.settings",
                        type("S", (), {"groq_api_key": "", "groq_model": "m"})())
    with pytest.raises(MissingAPIKeyError):
        AnswerGenerator()


def test_assess_evidence_levels(results):
    assert assess_evidence([]).level == "none"
    assert assess_evidence(results).level == "medium"   # 2 clauses found by both retrievers
    weak = [RetrievalResult(r.clause, 1.0, r.rank, ["vector"]) for r in results]
    assert assess_evidence(weak).level == "low"
