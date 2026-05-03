"""Research assistant agent — a simple agent for evaluation demo purposes.

The agent processes a research question by reasoning, searching, summarizing,
and citing sources. It uses the agent_eval tracing decorators to capture
structured traces at every step.
"""

from __future__ import annotations

from typing import Any

from agent_eval.tracing.context import TraceContext
from agent_eval.tracing.decorators import tool, trace
from agent_eval.tracing.span import span_context
from agent_eval.models import SpanType

from .tools import cite, search, summarize


@trace(span_type=SpanType.REASONING)
def reason_about_question(question: str) -> str:
    """Analyze the research question and plan the approach."""
    return (
        f"I need to research: '{question}'. "
        f"I will identify key concepts, search for relevant information, "
        f"summarize findings, and provide a structured answer with citations."
    )


@tool
def search_tool(query: str) -> dict[str, Any]:
    """Search for information on a topic."""
    return search(query)


@tool
def summarize_tool(text: str) -> dict[str, Any]:
    """Summarize a text passage."""
    return summarize(text)


@tool
def cite_tool(source: str) -> dict[str, Any]:
    """Generate a citation for a source."""
    return cite(source)


@trace(span_type=SpanType.REASONING)
def synthesize_findings(search_results: list[dict], question: str) -> str:
    """Synthesize search results into a coherent analysis."""
    topics = []
    for result in search_results:
        for r in result.get("results", []):
            topics.append(f"- {r['title']}: {r['snippet']}")

    return (
        f"Synthesis for '{question}':\n"
        + "\n".join(topics[:10])
        + "\n\nI will now produce a final answer."
    )


@trace(span_type=SpanType.FINAL_OUTPUT)
def produce_final_answer(question: str, synthesis: str, results: list[dict]) -> dict[str, Any]:
    """Produce the final research answer."""
    sources = []
    for result_batch in results:
        for r in result_batch.get("results", []):
            sources.append(r["source"])

    unique_sources = list(dict.fromkeys(sources))

    answer = f"Research on: {question}\n\nFindings:\n"
    for result_batch in results:
        for r in result_batch.get("results", []):
            answer += f"\n- {r['snippet']} [Source: {r['source']}]"

    answer += f"\n\nReferences: {', '.join(unique_sources)}"

    return {
        "question": question,
        "answer": answer,
        "sources": unique_sources,
        "num_sources": len(unique_sources),
    }


def run_research_agent(
    question: str, agent_version: str = "v1", storage=None
) -> tuple[dict[str, Any], "Trace"]:
    """Run the full research agent pipeline. Returns (result, trace).
    If storage is provided, the trace is automatically persisted.
    """
    from agent_eval.models import Trace

    ctx = TraceContext(agent_version=agent_version)
    trace = ctx.__enter__()
    trace.task_input = {"question": question}

    try:
        # Step 1: Reason about the question
        with span_context("reasoning_phase", SpanType.REASONING):
            reasoning = reason_about_question(question)

        # Step 2: Search for information
        search_queries = _generate_queries(question, agent_version)
        all_results = []
        with span_context("search_phase", SpanType.TOOL_CALL):
            for query in search_queries:
                result = search_tool(query)
                all_results.append(result)

                # V2 does result inspection
                if agent_version == "v2" and result.get("total_found", 0) < 2:
                    alt_query = f"{query} alternative sources"
                    alt_result = search_tool(alt_query)
                    all_results.append(alt_result)

        # Step 3: Synthesize findings
        with span_context("synthesis_phase", SpanType.REASONING):
            synthesis = synthesize_findings(all_results, question)

        # Step 4: Cite sources
        with span_context("citation_phase", SpanType.TOOL_CALL):
            for result_batch in all_results:
                for r in result_batch.get("results", []):
                    cite_tool(r["source"])

        # Step 5: Produce final answer
        final = produce_final_answer(question, synthesis, all_results)
        trace.final_output = final
        return final, trace
    finally:
        ctx.__exit__(None, None, None)
        if storage is not None:
            storage.save_trace(trace)


def _generate_queries(question: str, agent_version: str) -> list[str]:
    """Generate search queries from the question. V2 generates more queries."""
    keywords = question.lower().replace("?", "").split()
    stopwords = {
        "what", "is", "are", "the", "a", "an", "how", "does", "do", "explain",
        "compare", "and", "or", "for", "in", "of", "to", "why", "can", "you",
        "between", "differences", "key", "main",
    }
    meaningful = [w for w in keywords if w not in stopwords and len(w) > 2]

    if agent_version == "v1":
        return [" ".join(meaningful[:3]) if meaningful else question[:80]]
    else:
        queries = [" ".join(meaningful[:3]) if len(meaningful) >= 3 else question[:80]]
        if len(meaningful) >= 4:
            queries.append(" ".join(meaningful[2:5]))
        if len(meaningful) >= 6:
            queries.append(" ".join(meaningful[3:6]))
        return queries


def run_agent_direct(task_input: dict[str, Any]) -> dict[str, Any]:
    """Direct function for middleware/AgentRunner compatibility."""
    return run_research_agent(
        question=task_input.get("question", ""),
        agent_version=task_input.get("agent_version", "v1"),
    )
