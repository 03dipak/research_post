import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
SETTINGS = SRC / "research_post" / "config" / "settings.py"
FORBIDDEN = re.compile(
    r"https?://|localhost|127\.0\.0\.1|0\.0\.0\.0",
    re.IGNORECASE,
)


def test_no_hardcoded_urls_or_hosts_outside_settings():
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path == SETTINGS:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{lineno}: {line.strip()}")
    assert not offenders, "hardcoded URL/host in src/ outside settings.py:\n" + "\n".join(offenders)
