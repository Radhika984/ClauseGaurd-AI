"""Transparent rule engine for screening flags.

A rule fires only when, inside ONE sentence, (a) every pattern group has at least one hit and
(b) no suppressor pattern is present. A keyword hit is therefore only a prompt for human review,
never proof of legal risk. Each rule fires at most once per clause (first matching sentence).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Pattern, Sequence, Tuple

from backend.schemas.artifacts import RiskLevel

_SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(\d])")


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    category: str
    title: str
    severity_hint: RiskLevel
    explanation: str
    all_of: Tuple[Tuple[Pattern[str], ...], ...]   # each group needs >= 1 hit in the same sentence
    suppress_if: Tuple[Pattern[str], ...] = ()     # any hit cancels the match (mitigating / mutual / carve-out)


@dataclass(frozen=True)
class RuleMatch:
    spec: RuleSpec
    matched_text: str
    sentence: str


def compile_patterns(*patterns: str) -> Tuple[Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def evaluate_rules(text: str, rules: Sequence[RuleSpec]) -> List[RuleMatch]:
    sentences = split_sentences(text)
    out: List[RuleMatch] = []
    for rule in rules:
        for sent in sentences:
            hits = []
            for group in rule.all_of:
                m = next((m for pat in group if (m := pat.search(sent))), None)
                if m is None:
                    break
                hits.append(m.group(0))
            else:  # every group matched
                if any(p.search(sent) for p in rule.suppress_if):
                    continue
                out.append(RuleMatch(rule, " … ".join(hits), sent))
                break  # first matching sentence only
    return out
