"""The MVP ruleset: a deliberately small set of screening rules.

Every rule documents what it looks for, what suppresses it, and why. Suppressors trade recall for
fewer false alarms (e.g. fraud carve-outs, mutual wording), so a NON-match is not evidence that a
clause is safe either. Rules run on every clause regardless of the (fallible) clause classifier label.
"""
from __future__ import annotations

from backend.rules.engine import RuleSpec, compile_patterns as P
from backend.schemas.artifacts import RiskLevel

RULESET_VERSION = "0.1.0"

_TERMINATE_RIGHT = (r"\b(?:may|can|shall\s+have\s+the\s+right\s+to|reserves?\s+the\s+right\s+to|has\s+the\s+right\s+to|"
                    r"is\s+entitled\s+to)\s+(?:\w+\s+){0,2}?terminate\b",)
_CONFIDENTIAL = (r"\bconfidential(?:ity)?\b", r"\bnon-?disclosure\b", r"\bproprietary\s+information\b")

RULES = (
    RuleSpec(
        "LIAB-UNCAPPED-01", "Liability", "Possibly uncapped liability", RiskLevel.HIGH,
        "The sentence pairs liability/damages wording with 'unlimited', 'uncapped' or 'no limit'. If the clause "
        "really leaves liability uncapped, exposure could be open-ended. Check whether a cap exists elsewhere in "
        "the contract and which party's liability this refers to.",
        (P(r"\bunlimited\b", r"\buncapped\b", r"\bno\s+(?:limit|cap|limitation|ceiling|maximum)\b",
           # 'without limitation' counts only when it qualifies liability/damages directly; the list idiom
           # 'including (,) without limitation' is ignored (it caused every CUAD hit of this rule).
           r"\b(?:liab(?:le|ility|ilities)|damages|losses)\s+(?:(?!including\b)\w+\s+){0,3}?"
           r"without\s+(?:any\s+)?(?:limit|limitation|cap)\b"),
         P(r"\bliabilit(?:y|ies)\b", r"\bdamages\b", r"\blosses\b")),
        P(r"\bfraud\w*\b", r"\bdeath\b", r"\bpersonal\s+injury\b", r"\bwil+ful\b", r"\bgross\s+negligence\b",
          r"\bnot\s+(?:be\s+)?(?:unlimited|uncapped)\b"),
    ),
    
RuleSpec(
    "INDEM-BROAD-01", "Indemnification", "Possibly broad indemnity", RiskLevel.HIGH,
    "The sentence contains indemnity wording together with broad-scope language such as 'any and all' or "
    "'regardless of fault'. Check who indemnifies whom, whether it is mutual, whether it covers the "
    "indemnified party's own negligence, and whether a cap applies.",
    (
        P(
            r"\bindemnif(?:y|ies|ied|ication)\b",
            r"\bhold\s+harmless\b",
        ),
        P(
            r"\bany\s+and\s+all\b",
            r"\ball\s+(?:claims|losses|liabilit(?:y|ies)|damages|costs|expenses)\b",
            r"\bregardless\s+of\s+(?:fault|cause|negligence)\b",
            r"\bwithout\s+(?:limit|limitation)\b",
            r"\b(?:including|even\s+if\s+caused\s+by)\s+(?:the\s+)?(?:indemnitee'?s?\s+)?(?:own\s+|sole\s+)?negligence\b",
            r"\ball\s+such\s+(?:damage|damages|losses|claims|costs|expenses)\b",
            r"\bdamage\s+and\s+compensation\b",
        ),
    ),
    P(
        r"\bto\s+the\s+extent\b",
        r"\bsolely\b",
        r"\bsubject\s+to\b[^.;]{0,60}\b(?:limit|cap|limitation)",
        r"\bnot\s+exceed\b",
        r"\bcapped\b",
    ),
),
    RuleSpec(
        "TERM-UNILATERAL-01", "Termination", "Termination for convenience / at discretion", RiskLevel.MEDIUM,
        "The sentence gives a right to terminate for convenience, without cause, at any time or at discretion, and "
        "no mutual wording ('either party', 'each party') appears in the same sentence. Check who holds the right, "
        "the notice period, and any fees or refunds on exit. Whether this is unfavourable depends on which party you are.",
        (P(*_TERMINATE_RIGHT),
         P(r"\bfor\s+convenience\b", r"\bwithout\s+cause\b", r"\bfor\s+any\s+(?:reason|or\s+no\s+reason)\b",
           r"\bfor\s+no\s+reason\b", r"\bsole\s+(?:and\s+absolute\s+)?discretion\b", r"\bat\s+any\s+time\b")),
        P(r"\b(?:either|each|any)\s+party\b", r"\bthe\s+parties\b", r"\bmutual(?:ly)?\b", r"\bboth\s+parties\b",
          r"\bneither\b"),
    ),
    RuleSpec(
        "TERM-IMMEDIATE-01", "Termination", "Termination without notice / immediate effect", RiskLevel.MEDIUM,
        "The sentence allows termination immediately or without notice and does not mention breach, insolvency "
        "or non-payment in the same sentence. Check whether a notice or cure period is provided elsewhere.",
        (P(*_TERMINATE_RIGHT),
         P(r"\bwithout\s+(?:any\s+)?(?:prior\s+|advance\s+|written\s+)*notice\b", r"\bwith\s+immediate\s+effect\b",
           r"\beffective\s+immediately\b", r"\bimmediately\b")),
        P(r"\b(?:material\s+)?breach\b", r"\binsolven\w*\b", r"\bbankrupt\w*\b", r"\bfraud\b",
          r"\bfailure\s+to\s+pay\b", r"\bnon-?payment\b", r"\bcure\b"),
    ),

RuleSpec(
    "ASSIGN-RESTRICT-01", "Assignment", "Assignment / transfer restriction", RiskLevel.LOW,
    "The sentence restricts assigning or transferring the agreement or rights under it. This is common; "
    "check whether consent can be unreasonably withheld, and whether mergers or affiliates are carved out.",
    (
        P(
            r"\b(?:may|shall|will|can|must)\s+not\s+(?:\w+\s+){0,4}?(?:assign|transfer|delegate|subcontract|appoint)\w*",
            r"\bneither\s+party\s+(?:may|shall|will)\s+(?:\w+\s+){0,3}?(?:assign|transfer|delegate)\w*",
            r"\bnot\s+(?:be\s+)?(?:assignable|transferable)\b",
            r"\bnon-?(?:assignable|transferable)\b",
        ),
        P(
            r"\b(?:this\s+agreement|agreement|contract|rights?|obligations?|interests?|"
            r"sub-?service\s+providers?|subcontractors?|providers?)\b"
        ),
    ),
    P(r"\bnot\s+be\s+unreasonably\s+(?:withheld|delayed|conditioned)\b"),
),

    RuleSpec(
        "ASSIGN-FREE-01", "Assignment", "Free assignment right", RiskLevel.LOW,
        "The sentence lets a party assign or transfer without consent or notice. Check whether the other side "
        "can do the same and what protections you have if the counterparty changes.",
        (P(r"\b(?:may|can|shall\s+have\s+the\s+right\s+to|reserves?\s+the\s+right\s+to)\s+(?:freely\s+)?(?:assign|transfer)\b"),
         P(r"\bwithout\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?(?:consent|notice|approval)\b", r"\bfreely\b",
           r"\bat\s+any\s+time\b", r"\bin\s+its\s+sole\s+discretion\b")),
        P(r"\b(?:neither|no)\s+party\b", r"\bnot\b", r"\bunless\b", r"\bexcept\b",
          r"\bwithout\s+the\s+(?:prior\s+)?(?:written\s+)?consent\s+of\s+(?:the\s+)?(?:other|non|counter)",
          r"(?:\bwith\b|\bupon\b|\bsubject\s+to\b)\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?(?:consent|approval)"),
    ),
    RuleSpec(
        "CONF-OBLIG-01", "Confidentiality", "Confidentiality obligation", RiskLevel.LOW,
        "The sentence imposes a duty to keep information confidential or not disclose it. Check the definition "
        "of confidential information, standard exclusions (public, independently developed), permitted "
        "disclosures, duration, and whether the duty is mutual.",
        (P(*_CONFIDENTIAL),
         P(r"\b(?:shall|must|will|agrees?\s+to|undertakes?\s+to)\s+(?:\w+\s+){0,3}?(?:keep|hold|maintain|treat|protect|"
           r"not\s+disclose|not\s+use|safeguard|preserve|restrict)\b",
           r"\bshall\s+not\s+(?:disclose|divulge|reveal)\b")),
    ),
    RuleSpec(
        "CONF-PERPETUAL-01", "Confidentiality", "Open-ended confidentiality duration", RiskLevel.MEDIUM,
        "The sentence ties confidentiality to a perpetual or indefinite period. Indefinite protection is normal for "
        "trade secrets (such sentences are excluded) but can be burdensome for other information. Check whether a "
        "fixed term applies to non-trade-secret information.",
        (P(*_CONFIDENTIAL),
         P(r"\bperpetual(?:ly)?\b", r"\bin\s+perpetuity\b", r"\bindefinite(?:ly)?\b", r"\bforever\b",
           r"\bno\s+(?:expiration|expiry|end\s+date)\b"),
         P(r"\b(?:shall|must|will|obligations?|surviv\w+|remain|continue)\b")),
        P(r"\btrade\s+secrets?\b"),
    ),
)
