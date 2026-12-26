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
    for line in lines:
        if line.startswith("classDef default"):
            out.append("classDef default fill:#f2f0ff,color:#111,stroke:#555,line-height:1.4")
            seen.add("default")
            continue
        if line.startswith("classDef first"):
            out.append("classDef first fill:#ffffff,color:#111,stroke:#555")
            seen.add("first")
            continue
        if line.startswith("classDef last"):
            out.append("classDef last fill:#bfb6fc,color:#111,stroke:#555")
            seen.add("last")
            continue
        if line.startswith("classDef ") and "color:" not in line:
            line = line + ",color:#111,stroke:#555"
        out.append(line)
    for name, default in [
        ("default", "classDef default fill:#f2f0ff,color:#111,stroke:#555,line-height:1.4"),
        ("first", "classDef first fill:#ffffff,color:#111,stroke:#555"),
        ("last", "classDef last fill:#bfb6fc,color:#111,stroke:#555"),
    ]:
        if name not in seen:
            out.append(default)
    return "\n".join(
        [
            "%%{init: {'flowchart': {'nodeSpacing': 70, 'rankSpacing': 70, 'padding': 20}, 'themeVariables': {'primaryTextColor':'#111','lineColor':'#333','textColor':'#111'}}}%%",
            *out,
        ]
    )
