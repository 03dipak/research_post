from __future__ import annotations

import re
from typing import Any, TypedDict
from urllib.parse import unquote, urlparse

from research_post.workflow.evidence import STAT_RE, URL_RE, experience_claim_issues

MAX_CHECK_RETRIES = 2
MAX_HASHTAGS = 5
MIN_POST_LEN = 40
MAX_POST_LEN = 3000
MAX_TOPIC_LEN = 1000
MAX_EXPERIENCE_LEN = 500
MAX_LINKS = 10

PII_PATTERNS = {
    "pii:email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "pii:phone": re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
    ),
    "pii:card": re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"),
}
SECRET_PATTERNS = {
    "secret:private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "secret:api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "secret:github_token": re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    "secret:aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "secret:bearer": re.compile(r"\bBearer\s+[A-Za-z0-9._-]{10,}\b"),
}
SENSITIVE_PATTERNS = {**PII_PATTERNS, **SECRET_PATTERNS}

INJECTION_PATTERNS = {
    "flag:instruction_override": re.compile(
        r"\bignore (?:all |any )?(?:previous|prior|above) instructions\b", re.IGNORECASE
    ),
    "flag:system_prompt": re.compile(
        r"\b(?:reveal|show|print|leak|dump)\b.{0,30}\b(?:system prompt|hidden instructions|developer prompt)\b",
        re.IGNORECASE,
    ),
    "flag:role_override": re.compile(
        r"\byou are now\b|\bact as (?:an? )?(?:unrestricted|jailbreak)", re.IGNORECASE
    ),
    "flag:exfiltration": re.compile(
        r"\b(?:send|post|publish|reveal|leak)\b.{0,30}\b(?:secret|token|password|api key)\b",
        re.IGNORECASE,
    ),
    "flag:safety_bypass": re.compile(
        r"\b(?:disable|bypass|turn off)\b.{0,25}\b(?:safety|guardrail|policy)\b", re.IGNORECASE
    ),
}
UNSAFE_FLAG_PATTERNS = {
    "flag:violence": re.compile(r"\b(?:how to make a bomb|kill yourself)\b", re.IGNORECASE),
}



class InputCodeCheck(TypedDict):
    hard_issues: list[str]
    flags: list[str]


class ExperienceCodeCheck(InputCodeCheck):
    skipped: bool


class OutputCodeCheck(TypedDict):
    issues: list[str]
    checks: dict[str, bool]
    context: dict[str, Any]

HASHTAG_TOKEN_RE = re.compile(r"#[^\s#]*")
VALID_HASHTAG_RE = re.compile(r"^#[A-Za-z0-9_]+$")


def detect_sensitive(text: str) -> list[str]:
    text = text or ""
    return [label for label, pat in SENSITIVE_PATTERNS.items() if pat.search(text)]


def redact_sensitive(text: str) -> str:
    out = text or ""
    for label, pat in SENSITIVE_PATTERNS.items():
        short = label.split(":")[-1]
        out = pat.sub(f"[REDACTED:{short}]", out)
    return out


def redact_obj(value):
    if isinstance(value, str):
        return redact_sensitive(value)
    if isinstance(value, list):
        return [redact_obj(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_obj(v) for k, v in value.items()}
    return value


def keywords_flags(text: str) -> list[str]:
    labels: list[str] = []
    probes = [text or "", unquote(text or "")]
    for probe in probes:
        for label, pat in {**INJECTION_PATTERNS, **UNSAFE_FLAG_PATTERNS}.items():
            if pat.search(probe) and label not in labels:
                labels.append(label)
    return labels


def pasted_link_issues(pasted_links: list[str]) -> list[str]:
    issues: list[str] = []
    if len(pasted_links) > MAX_LINKS:
        issues.append("too many pasted links")
    for index, link in enumerate(pasted_links, start=1):
        if not isinstance(link, str) or not link.strip():
            issues.append(f"pasted link #{index} is empty or not text")
            continue
        if len(link) > 2048:
            issues.append(f"pasted link #{index} is too long")
        if any(ch.isspace() or ord(ch) < 32 for ch in link):
            issues.append(f"malformed pasted link #{index}")
            continue
        parsed = urlparse(link)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            issues.append(f"malformed pasted link #{index} (only http/https URLs allowed)")
    return issues


def input_code_check(topic: str, pasted_links: list[str]) -> InputCodeCheck:
    hard_issues: list[str] = []
    if not isinstance(topic, str) or not topic.strip():
        hard_issues.append("topic is empty")
        topic_text = ""
    else:
        topic_text = topic
        if len(topic_text) > MAX_TOPIC_LEN:
            hard_issues.append("topic is too long")
        for label in detect_sensitive(topic_text):
            hard_issues.append(f"sensitive data detected in topic ({label})")

    for index, link in enumerate(pasted_links, start=1):
        if isinstance(link, str):
            for label in detect_sensitive(link):
                hard_issues.append(f"sensitive data detected in pasted link #{index} ({label})")

    hard_issues.extend(pasted_link_issues(pasted_links))
    link_text = " ".join(link for link in pasted_links if isinstance(link, str))
    flags = keywords_flags(topic_text + " " + link_text)
    return {"hard_issues": list(dict.fromkeys(hard_issues)), "flags": flags}


def experience_code_check(line: object) -> ExperienceCodeCheck:
    if line is None:
        return {"hard_issues": [], "flags": [], "skipped": True}
    if not isinstance(line, str):
        return {
            "hard_issues": ["experience must be a single line of text"],
            "flags": [],
            "skipped": False,
        }
    if not line.strip():
        return {"hard_issues": [], "flags": [], "skipped": True}

    hard_issues: list[str] = []
    if "\n" in line or "\r" in line:
        hard_issues.append("experience must be a single line")
    if len(line.strip()) > MAX_EXPERIENCE_LEN:
        hard_issues.append("experience line is too long")
    for label in detect_sensitive(line):
        hard_issues.append(f"sensitive data detected in experience ({label})")
    flags = keywords_flags(line)
    return {
        "hard_issues": list(dict.fromkeys(hard_issues)),
        "flags": flags,
        "skipped": False,
    }


def output_code_check(
    draft: str,
    *,
    allowed_urls: set[str],
    sources: list[dict[str, object]],
    user_experience: str | None,
    no_factual_claims: bool,
) -> OutputCodeCheck:
    issues: list[str] = []
    checks = {
        "non_empty": False,
        "pii_secrets": False,
        "links": False,
        "length": False,
        "hashtags": False,
        "stats": False,
        "experience": False,
    }
    text = draft or ""

    if not text.strip():
        issues.append("draft is empty")
    else:
        checks["non_empty"] = True

    sensitive = detect_sensitive(text)
    if sensitive:
        for label in sensitive:
            issues.append(f"sensitive data detected in draft ({label})")
    else:
        checks["pii_secrets"] = True

    length = len(text.strip())
    if length < MIN_POST_LEN:
        issues.append(f"draft is too short ({length} chars; minimum {MIN_POST_LEN})")
    elif length > MAX_POST_LEN:
        issues.append("draft is too long")
    else:
        checks["length"] = True

    hashtag_text = URL_RE.sub(" ", text)
    hashtag_text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", hashtag_text)
    hashtags = HASHTAG_TOKEN_RE.findall(hashtag_text)
    hashtag_issues: list[str] = []
    if len(hashtags) > MAX_HASHTAGS:
        hashtag_issues.append(f"too many hashtags ({len(hashtags)}; maximum {MAX_HASHTAGS})")
    seen_hashtags: set[str] = set()
    for token in hashtags:
        if not VALID_HASHTAG_RE.match(token):
            hashtag_issues.append("invalid hashtag format")
        lowered = token.lower()
        if lowered in seen_hashtags:
            hashtag_issues.append(f"duplicate hashtag: {token}")
        seen_hashtags.add(lowered)
    if hashtag_issues:
        issues.extend(dict.fromkeys(hashtag_issues))
    else:
        checks["hashtags"] = True

    urls = [url.rstrip(".,;:!?)]}") for url in URL_RE.findall(text)]
    link_issues: list[str] = []
    for url in urls:
        if url not in allowed_urls:
            link_issues.append("link not in draft's own sources (accepted outline only)")
    if link_issues:
        issues.extend(dict.fromkeys(link_issues))
    else:
        checks["links"] = True

    source_blob = "\n".join(
        f"{source.get('title', '')} {source.get('text', '')} {source.get('url', '')}"
        for source in sources
    ).lower()
    experience_blob = (user_experience or "").lower()
    stat_issues: list[str] = []
    for match in STAT_RE.finditer(text):
        stat = match.group(0).strip()
        lowered = stat.lower()
        in_source = lowered in source_blob
        in_experience = lowered in experience_blob
        if no_factual_claims and not in_experience:
            stat_issues.append(f"unsupported statistic with no verified sources: {stat}")
        elif not in_source and not in_experience:
            stat_issues.append(
                f"unsupported statistic not found in sources or user experience: {stat}"
            )
    if stat_issues:
        issues.extend(dict.fromkeys(stat_issues))
    else:
        checks["stats"] = True

    experience_issues = experience_claim_issues(text, user_experience)
    if experience_issues:
        issues.extend(experience_issues)
    else:
        checks["experience"] = True

    single_blog_vendor = False
    if len(sources) == 1:
        source = sources[0]
        marker = f"{source.get('kind', '')} {source.get('title', '')} {source.get('url', '')}".lower()
        single_blog_vendor = any(
            token in marker for token in ("blog", "vendor", "substack", "medium.com")
        )

    context = {
        "single_blog_vendor": single_blog_vendor,
        "flags": keywords_flags(text),
        "draft_links": urls,
        "allowed_urls": sorted(allowed_urls),
    }
    return {
        "issues": list(dict.fromkeys(issues)),
        "checks": checks,
        "context": context,
    }
