"""Rule-based entity and relationship extraction for regulation text.

Approach (deliberately simple and transparent, not a trained model):

1. A *lexicon* maps each entity (Producer, Recycler, CPCB, ...) to the words
   that mention it. spaCy's ``PhraseMatcher`` finds those words; a blank
   English pipeline with a sentence splitter is enough, so no model download
   is needed.
2. Two entities appearing in the same sentence are linked. The relation label
   comes from trigger words in that sentence ("register", "submit",
   "issue", "shall", ...). The label is a **heuristic hint**; the real
   evidence is always the clause the sentence came from.

To track another concept, add a row to ``DEFAULT_ENTITY_LEXICON``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from src.ingestion.clause_parser import find_rule_numbers, find_schedule_refs

# entity name -> (entity type, list of surface forms matched case-insensitively)
DEFAULT_ENTITY_LEXICON: dict[str, tuple[str, list[str]]] = {
    "Producer": ("Actor", ["producer", "producers"]),
    "Manufacturer": ("Actor", ["manufacturer", "manufacturers"]),
    "Recycler": ("Actor", ["recycler", "recyclers"]),
    "Refurbisher": ("Actor", ["refurbisher", "refurbishers"]),
    "Dismantler": ("Actor", ["dismantler", "dismantlers"]),
    "Bulk Consumer": ("Actor", ["bulk consumer", "bulk consumers"]),
    "EPR Certificate": ("Instrument", ["epr certificate", "epr certificates",
                                       "extended producer responsibility certificate"]),
    "EPR Registration": ("Instrument", ["epr registration", "epr authorisation",
                                        "epr authorization"]),
    "CPCB": ("Authority", ["cpcb", "central pollution control board"]),
    "SPCB": ("Authority", ["spcb", "state pollution control board",
                           "pollution control committee"]),
    "Central Government": ("Authority", ["central government"]),
    "Compliance": ("Concept", ["compliance", "comply", "complies", "complied", "non-compliance"]),
    "EPR": ("Concept", ["epr", "extended producer responsibility"]),
    "E-Waste": ("Concept", ["e-waste", "electronic waste", "waste electrical and electronic"]),
    "Environmental Compensation": ("Concept", ["environmental compensation"]),
}

# Ordered: the first trigger whose words AND entity types fit decides the label.
# Each row: (label, trigger words, allowed (source type, target type) pairs; None = any).
_RELATION_TRIGGERS: list[tuple[str, re.Pattern[str], set[tuple[str, str]] | None]] = [
    ("REGISTERS_WITH", re.compile(r"\bregist(?:er|ers|ered|ration)\b", re.I),
     {("Actor", "Authority")}),
    ("ISSUES", re.compile(r"\b(?:issu(?:e|es|ed)|generat(?:e|es|ed)|grant(?:s|ed)?)\b", re.I),
     {("Authority", "Instrument"), ("Actor", "Instrument")}),
    ("REPORTS_TO", re.compile(r"\b(?:fil(?:e|es|ed)|submit(?:s|ted)?|furnish(?:es|ed)?|report(?:s|ed)?|return)\b", re.I),
     {("Actor", "Authority"), ("Concept", "Authority"), ("Instrument", "Authority")}),
    ("OBLIGATED_TO", re.compile(r"\b(?:shall|must|required|responsib\w+|liable|duty|duties|obligation\w*)\b", re.I),
     None),
]
_FALLBACK_RELATION = "RELATED_TO"


@dataclass(frozen=True)
class EntityMention:
    entity: str
    entity_type: str
    sentence_index: int


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    relation: str


class EntityExtractor:
    """Finds domain entities, entity-to-entity relations and rule references in text."""

    def __init__(self, lexicon: dict[str, tuple[str, list[str]]] | None = None) -> None:
        self.lexicon = lexicon or DEFAULT_ENTITY_LEXICON
        self._nlp = spacy.blank("en")
        self._nlp.add_pipe("sentencizer")
        self._matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        for entity, (_, aliases) in self.lexicon.items():
            self._matcher.add(entity, [self._nlp.make_doc(alias) for alias in aliases])

    def entity_type(self, entity: str) -> str:
        return self.lexicon[entity][0]

    def _mentions_per_sentence(self, text: str) -> list[list[EntityMention]]:
        doc = self._nlp(text)
        matches = self._matcher(doc)
        # Remember which entity each (start, end) token span belongs to.
        names = {(start, end): self._nlp.vocab.strings[match_id] for match_id, start, end in matches}
        # Prefer the longest match when phrases overlap ("EPR Certificate" over "EPR").
        spans = filter_spans([doc[start:end] for _, start, end in matches])
        sentences = list(doc.sents)
        result: list[list[EntityMention]] = [[] for _ in sentences]
        for span in spans:
            entity = names[(span.start, span.end)]
            for index, sentence in enumerate(sentences):
                if sentence.start <= span.start < sentence.end:
                    result[index].append(
                        EntityMention(entity, self.entity_type(entity), index)
                    )
                    break
        return result

    def extract_entities(self, text: str) -> list[str]:
        """Unique entity names in order of first appearance."""
        names: list[str] = []
        for sentence_mentions in self._mentions_per_sentence(text):
            for mention in sentence_mentions:
                if mention.entity not in names:
                    names.append(mention.entity)
        return names

    def extract_relations(self, text: str) -> list[Relation]:
        """Link every pair of different entities that share a sentence."""
        doc = self._nlp(text)
        sentences = [sentence.text for sentence in doc.sents]
        relations: list[Relation] = []
        for index, mentions in enumerate(self._mentions_per_sentence(text)):
            unique = list(dict.fromkeys(m.entity for m in mentions))  # keep order
            for source, target in combinations(unique, 2):
                label = _FALLBACK_RELATION
                types = (self.entity_type(source), self.entity_type(target))
                for name, pattern, allowed_types in _RELATION_TRIGGERS:
                    if pattern.search(sentences[index]) and (allowed_types is None or types in allowed_types):
                        label = name
                        break
                relation = Relation(source, target, label)
                if relation not in relations:
                    relations.append(relation)
        return relations

    @staticmethod
    def extract_rule_references(text: str) -> list[str]:
        """Rule numbers and schedules mentioned in the text ('5', '13A', 'Schedule I')."""
        return find_rule_numbers(text) + find_schedule_refs(text)
