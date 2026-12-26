from langgraph.graph import END, START, StateGraph

from research_post.workflow.mermaid import mermaid_with_dark_nodes


def test_mermaid_replaces_default_classdefs_with_dark_visible_nodes():
    g = StateGraph(dict)
    g.add_node("a", lambda s: s)
    g.add_edge(START, "a")
    g.add_edge("a", END)
    mermaid = mermaid_with_dark_nodes(g.compile())

    assert "fill-opacity:0" not in mermaid
    assert mermaid.count("classDef default ") == 1
    assert mermaid.count("classDef first ") == 1
    assert mermaid.count("classDef last ") == 1
    assert "classDef default fill:#f2f0ff,color:#111,stroke:#555,line-height:1.4" in mermaid
    assert "classDef first fill:#ffffff,color:#111,stroke:#555" in mermaid
    assert "classDef last fill:#bfb6fc,color:#111,stroke:#555" in mermaid
