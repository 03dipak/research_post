from __future__ import annotations

from typing import Any


def mermaid_with_dark_nodes(graph: Any) -> str:
    mermaid = graph.get_graph().draw_mermaid()
    if mermaid.startswith("---"):
        parts = mermaid.split("---", 2)
        if len(parts) == 3:
            mermaid = parts[2].lstrip("\n")
    lines = mermaid.splitlines()
    if lines and lines[0].startswith("graph "):
        lines.insert(1, "")
    out: list[str] = []
    seen: set[str] = set()
    replacements = {
        "default": "classDef default fill:#f2f0ff,color:#111,stroke:#555,line-height:1.4",
        "first": "classDef first fill:#ffffff,color:#111,stroke:#555",
        "last": "classDef last fill:#bfb6fc,color:#111,stroke:#555",
    }
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("classDef "):
            name = stripped.split(None, 2)[1] if len(stripped.split()) > 1 else ""
            if name in replacements:
                if name not in seen:
                    out.append(replacements[name])
                    seen.add(name)
                continue
            if "color:" not in stripped:
                stripped = stripped + ",color:#111,stroke:#555"
            out.append(stripped)
            continue
        out.append(line)
    for name, default in replacements.items():
        if name not in seen:
            out.append(default)
    return "\n".join(
        [
            "%%{init: {'flowchart': {'nodeSpacing': 70, 'rankSpacing': 70, 'padding': 20}, 'themeVariables': {'primaryTextColor':'#111','lineColor':'#333','textColor':'#111'}}}%%",
            *out,
        ]
    )
