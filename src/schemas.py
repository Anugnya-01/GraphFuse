"""Shared data structures used by every GraphFuse module.

Keeping them in one place avoids duplicate definitions and makes it obvious
what information travels between the ingestion, retrieval, graph and
generation stages.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, NamedTuple


@dataclass
class DocumentInfo:
    """Metadata about one source PDF."""

    doc_id: str                      # slug of the file name, e.g. "ewaste_rules_2022"
    document_name: str               # human readable title
    file_name: str
    document_date: str | None = None  # ISO date (YYYY-MM-DD) if known
    document_year: int | None = None
    is_amendment: bool = False
    amends_document_ids: list[str] = field(default_factory=list)
    num_pages: int = 0
    num_clauses: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentInfo":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


# --- Structured operations on individual schedule entries (set on amendment instruction clauses) --------
OP_INSERT = "INSERT"
OP_OMIT = "OMIT"
TARGET_SCHEDULE_ENTRY = "schedule_entry"


@dataclass(frozen=True)
class AmendmentOperation:
    """One change an amendment instruction makes to individual entries of an EXISTING schedule.

    Example: January 2023 item 2 (ii) inserts entries 36 and 37 into Schedule II, and July 2023 item 7
    omits entry 37 from Schedule II. This is different from ``Clause.introduces_schedules``, which is for
    an instruction that inserts a whole new schedule (Schedule II-A and so on).
    """

    operation: str                                   # OP_INSERT ("INSERT") or OP_OMIT ("OMIT")
    target_type: str                                 # TARGET_SCHEDULE_ENTRY ("schedule_entry")
    schedule: str                                    # the schedule that contains the entries, e.g. "Schedule II"
    entries: list[int] = field(default_factory=list)  # the affected entry (S.No.) numbers, e.g. [36, 37]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AmendmentOperation":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def describe(self) -> str:
        """Short human readable form, e.g. ``INSERT schedule_entry Schedule II: 36, 37``."""
        return f"{self.operation} {self.target_type} {self.schedule}: {', '.join(str(n) for n in self.entries)}"


@dataclass
class Clause:
    """One retrievable unit of regulation text plus all of its metadata."""

    clause_id: str
    doc_id: str
    document_name: str
    document_date: str | None
    document_year: int | None
    is_amendment: bool
    clause_ref: str                  # e.g. "Rule 5(1)(a)" or "Amendment item 2"
    text: str
    page_start: int
    page_end: int
    rule_number: str | None = None   # "5", "13A", "Schedule I", "Preamble"
    rule_heading: str | None = None
    sub_rule: str | None = None      # "1" for sub-rule (1)
    clause_label: str | None = None  # "a" for clause (a)
    amends_rules: list[str] = field(default_factory=list)          # amendments only
    amends_document_ids: list[str] = field(default_factory=list)   # amendments only
    # --- Schedules inserted by an amendment (all optional; older saved data simply lacks them) ---
    schedule: str | None = None             # e.g. "Schedule II-C": the inserted schedule this text belongs to
    amendment_item: str | None = None       # e.g. "Amendment item 8": the instruction that inserts it
    insert_after_schedule: str | None = None  # the schedule it is placed after ("Schedule II", "Schedule II-A")
    introduces_schedules: list[str] = field(default_factory=list)  # on the instruction clause: schedules it inserts
    # On the instruction clause: entries it inserts into / omits from an existing schedule (optional; older
    # saved data lacks it and loads as an empty list).
    amendment_operations: list[AmendmentOperation] = field(default_factory=list)

    def search_text(self) -> str:
        """Text used for embeddings and BM25 (heading or schedule label + body)."""
        # An inserted schedule spans several chunks; the label keeps every chunk identifiable.
        prefix = self.rule_heading or self.schedule
        if prefix:
            return f"{prefix}. {self.text}"
        return self.text

    def page_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"

    def citation(self) -> str:
        """Human readable citation: document, reference and page(s)."""
        return f"{self.document_name}, {self.clause_ref}, {self.page_label()}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Clause":
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        # Saved JSON stores the operations as plain dicts; a file written before this field existed has none.
        values["amendment_operations"] = [
            op if isinstance(op, AmendmentOperation) else AmendmentOperation.from_dict(op)
            for op in (values.get("amendment_operations") or [])
        ]
        return cls(**values)


class ScoredId(NamedTuple):
    """Output of a single retriever (vector or BM25)."""

    clause_id: str
    score: float


@dataclass
class RetrievalResult:
    """A clause in the final ranked evidence list."""

    clause: Clause
    score: float
    rank: int
    sources: list[str] = field(default_factory=list)   # vector / bm25 / graph / amendment
    component_scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)      # e.g. "Amended by ..."
