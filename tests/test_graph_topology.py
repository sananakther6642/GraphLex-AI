"""Topology checks through the compiled graph's public API, not LangGraph internals."""

from src.engine import graphlex_agent


def _edges():
    g = graphlex_agent.get_graph()
    return {(e.source, e.target) for e in g.edges}


def test_nodes_registered():
    nodes = set(graphlex_agent.get_graph().nodes)
    assert {"retrieve", "summary", "reasoning", "generate", "rewrite"} <= nodes


def test_reasoning_can_reach_generate_rewrite_and_end():
    edges = _edges()
    assert ("reasoning", "generate") in edges
    assert ("reasoning", "rewrite") in edges
    assert ("reasoning", "__end__") in edges


def test_generate_and_summary_terminate():
    edges = _edges()
    assert ("generate", "__end__") in edges
    assert ("summary", "__end__") in edges


def test_rewrite_loops_back_to_retrieve():
    assert ("rewrite", "retrieve") in _edges()
