from __future__ import annotations

import re
from typing import Any

from research_post.workflow.state import WorkflowState

URL_RE = re.compile(r"https?://[^\s)\],}\"'>]+")
STAT_RE = re.compile(
    r"(?<!\w)(?:\d+(?:[.,]\d+)?%|\d+(?:[.,]\d+)?\s*(?:percent|million|billion|thousand|k\b|x\b|users?|companies|people|studies|posts?|articles?|hours?|days?|weeks?|months?|years?))(?!\w)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}(?:\s+|$)")
_FIRST_PERSON_RE = re.compile(r"\b(?:I|I'm|I've|I'd|I'll|my|me|mine)\b", re.IGNORECASE)
_ROLE_PREFIX_RE = re.compile(r"^\s*(?:as\s+an?|in\s+my\s+role\s+as)\b", re.IGNORECASE)
_STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "being",
    "but",
    "can",
    "could",
    "does",
    "each",
    "from",
    "have",
    "into",
    "more",
    "most",
    "not",
    "only",
    "other",
    "our",
    "over",
    "should",
    "some",
    "such",
    "than",
    "that",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "under",
    "very",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "will",
    "with",
    "would",
    "your",
}


def draft_sources(state: WorkflowState) -> list[dict[str, Any]]:
    research = state.get("research") or {}
    raw_sources = research.get("sources")
    source_list = (
        [s for s in raw_sources if isinstance(s, dict)]
        if isinstance(raw_sources, list)
        else []
    )
    outline = state.get("accepted_outline")
    if not outline:
        return source_list
    allowed = set(outline.get("source_urls") or [])
    return [s for s in source_list if str(s.get("url")) in allowed]


def meaningful_tokens(text: str) -> set[str]:
    return {
        token.lower()
        for token in _WORD_RE.findall(text)
        if len(token) >= 4 and token.lower() not in _STOPWORDS
    }


def _tokens(text: str) -> set[str]:
    return meaningful_tokens(text)


def _is_bare_role(experience: str) -> bool:
    text = (experience or "").strip()
    if not text or _FIRST_PERSON_RE.search(text):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z0-9'/-]*", text)
    return 0 < len(words) <= 4


def experience_claim_issues(draft: str, user_experience: str | None) -> list[str]:
    experience = (user_experience or "").strip()
    if not experience:
        return []
    issues: list[str] = []
    experience_tokens = meaningful_tokens(experience)
    draft_tokens = meaningful_tokens(draft or "")
    if experience_tokens and not (experience_tokens & draft_tokens):
        issues.append("provided user experience is missing from draft")
    if _is_bare_role(experience) and _FIRST_PERSON_RE.search(draft or ""):
        issues.append("invented experience activity or opinion beyond bare role")
    return issues


def _matching_sources(claim: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    claim_urls = set(URL_RE.findall(claim))
    claim_stats = {m.group(0).strip().lower() for m in STAT_RE.finditer(claim)}
    claim_tokens = _tokens(claim)
    scored: list[tuple[int, dict[str, Any]]] = []
    for source in sources:
        url = str(source.get("url") or "")
        text = f"{source.get('title') or ''} {source.get('text') or ''}"
        lower_text = text.lower()
        score = 0
        if url and url in claim_urls:
            score += 100
        if any(stat and stat in lower_text for stat in claim_stats):
            score += 50
        score += len(claim_tokens & _tokens(text))
        if score > 0:
            scored.append((score, source))
    if not scored:
        return []
    scored.sort(key=lambda item: item[0], reverse=True)
    best = scored[0][0]
    return [source for score, source in scored if score == best][:2]


def _is_own_experience(claim: str, user_experience: str) -> bool:
    if not (user_experience or "").strip():
        return False
    claim_lower = claim.lower()
    if "my experience" in claim_lower or "own experience" in claim_lower:
        return True
    experience_tokens = _tokens(user_experience)
    claim_tokens = _tokens(claim)
    if not experience_tokens or not (experience_tokens & claim_tokens):
        return False
    if experience_tokens <= claim_tokens:
        return True
    if _FIRST_PERSON_RE.search(claim):
        return True
    return bool(_ROLE_PREFIX_RE.match(claim))


def build_claims(
    draft: str,
    sources: list[dict[str, Any]],
    user_experience: str = "",
) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for part in _SENTENCE_SPLIT_RE.split(draft or ""):
        if _HEADING_RE.match(part):
            continue
        claim = _BULLET_RE.sub("", part).strip()
        if not claim or _is_own_experience(claim, user_experience):
            continue
        matched = _matching_sources(claim, sources)
        claims.append(
            {
                "claim": claim,
                "sources": [
                    {
                        "url": str(source.get("url") or ""),
                        "title": str(source.get("title") or ""),
                        "text": str(source.get("text") or ""),
                    }
                    for source in matched
                ],
            }
        )
    return claims


def approval_evidence(state: WorkflowState) -> dict[str, Any]:
    sources = draft_sources(state)
    return {
        "sources": [
            {
                "url": str(source.get("url") or ""),
                "title": str(source.get("title") or ""),
                "text": str(source.get("text") or ""),
            }
            for source in sources
        ],
        "claims": build_claims(
            str(state.get("draft") or ""),
            sources,
            str(state.get("user_experience") or ""),
        ),
        "review": state.get("review"),
    }
