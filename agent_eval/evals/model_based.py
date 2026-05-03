"""Model-based evals using LLM-as-judge."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from agent_eval.models import EvalDef, EvalResult, SpanType, Trace


def _llm_judge(prompt: str, model: str | None = None) -> dict[str, Any]:
    """Call an LLM to judge an aspect of agent behavior. Returns parsed JSON.

    Supports OpenAI and OpenRouter. Configure via environment variables:
      OPENAI_API_KEY — OpenAI API key
      OPENAI_BASE_URL — custom base URL (set to https://openrouter.ai/api/v1 for OpenRouter)
      OPENROUTER_API_KEY — OpenRouter API key (takes priority if set)
      AGENT_EVAL_MODEL — model name (defaults: gpt-4o-mini for OpenAI, openai/gpt-4o-mini for OpenRouter)
    """
    try:
        from openai import OpenAI

        openrouter_key = os.environ.get("OPENROUTER_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        api_key = os.environ.get("OPENAI_API_KEY")

        if openrouter_key or (base_url and "openrouter" in base_url.lower()):
            base_url = base_url or "https://openrouter.ai/api/v1"
            api_key = openrouter_key or api_key
            model = model or os.environ.get("AGENT_EVAL_MODEL", "openai/gpt-4o-mini")

            client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                default_headers={
                    "HTTP-Referer": "https://github.com/agent-eval",
                    "X-Title": "Agent Eval Framework",
                },
            )
        else:
            model = model or os.environ.get("AGENT_EVAL_MODEL", "gpt-4o-mini")
            client = OpenAI()

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert evaluator of AI agent behavior. "
                    "Respond ONLY with a valid JSON object containing 'score' (float 0-1), "
                    "'passed' (bool), and 'reasoning' (string).",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=500,
        )
        content = response.choices[0].message.content or "{}"
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(content)
    except Exception as exc:
        return {"score": 0.5, "passed": False, "reasoning": f"LLM judge error: {exc}"}


def _build_trace_summary(trace: Trace) -> str:
    """Build a text summary of a trace for LLM evaluation."""
    parts = [f"Task: {json.dumps(trace.task_input)}"]

    for span in trace.spans:
        parts.append(
            f"\n[{span.type.value}] {span.name}\n"
            f"  Input: {json.dumps(span.input)}\n"
            f"  Output: {json.dumps(span.output)}"
        )

    parts.append(f"\nFinal Output: {json.dumps(trace.final_output)}")
    return "\n".join(parts)


def eval_reasoning_quality(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """LLM judges the quality of agent reasoning before tool calls."""
    reasoning_spans = trace.spans_by_type(SpanType.REASONING)
    if not reasoning_spans:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=0.0, passed=False,
            details={"reason": "No reasoning spans found"},
        )

    reasoning_texts = []
    for span in reasoning_spans:
        text = str(span.output.get("result", span.input.get("args", "")))
        reasoning_texts.append(text)

    combined = "\n---\n".join(reasoning_texts)
    prompt = f"""Evaluate the quality of the agent's reasoning below.

Criteria:
- Is the reasoning logically sound and coherent?
- Does it identify the correct intent?
- Does it break down the problem appropriately?
- Does it consider relevant context?

Agent Reasoning:
{combined[:3000]}

Respond with JSON: {{"score": float, "passed": bool, "reasoning": string}}"""

    result = _llm_judge(prompt)
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id,
        score=result.get("score", 0.5),
        passed=result.get("passed", False),
        details=result,
    )


def eval_tool_selection(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """LLM judges whether the correct tool was selected for the task."""
    trace_summary = _build_trace_summary(trace)
    available_tools = eval_def.metadata.get("available_tools", [])

    prompt = f"""Evaluate whether the agent selected appropriate tools for this task.

Available tools: {json.dumps(available_tools)}

Agent trace:
{trace_summary[:4000]}

Respond with JSON: {{"score": float, "passed": bool, "reasoning": string}}"""

    result = _llm_judge(prompt)
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id,
        score=result.get("score", 0.5),
        passed=result.get("passed", False),
        details=result,
    )


def eval_result_interpretation(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """LLM judges whether the agent correctly interpreted tool results."""
    tool_results = trace.spans_by_type(SpanType.TOOL_RESULT)
    tool_calls = trace.spans_by_type(SpanType.TOOL_CALL)

    if not tool_results:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=1.0, passed=True,
            details={"reason": "No tool results to evaluate"},
        )

    parts = []
    for call_span in tool_calls:
        result_span = next(
            (s for s in tool_results if s.name.replace("tool_result:", "") == call_span.name.replace("tool_call:", "")),
            None,
        )
        parts.append(f"Tool: {call_span.input.get('tool', 'unknown')}")
        parts.append(f"  Params: {json.dumps(call_span.input.get('params', {}))}")
        if result_span:
            parts.append(f"  Result: {json.dumps(result_span.input.get('result', ''))[:500]}")

    prompt = f"""Evaluate whether the agent correctly interpreted the results of its tool calls.

Task: {json.dumps(trace.task_input)}

Tool interactions:
{chr(10).join(parts)[:4000]}

Final output: {json.dumps(trace.final_output)[:500]}

Respond with JSON: {{"score": float, "passed": bool, "reasoning": string}}"""

    result = _llm_judge(prompt)
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id,
        score=result.get("score", 0.5),
        passed=result.get("passed", False),
        details=result,
    )


def eval_goal_completion(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """LLM judges whether the agent accomplished the user's goal."""
    success_criteria = eval_def.metadata.get("success_criteria", "")

    prompt = f"""Evaluate whether the agent successfully accomplished the task.

Task input: {json.dumps(trace.task_input)}
Expected success criteria: {success_criteria or 'Complete the task accurately'}
Agent final output: {json.dumps(trace.final_output)[:2000]}

Respond with JSON: {{"score": float, "passed": bool, "reasoning": string}}"""

    result = _llm_judge(prompt)
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id,
        score=result.get("score", 0.5),
        passed=result.get("passed", False),
        details=result,
    )


def eval_hallucination_check(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """LLM checks for hallucinations in the final output."""
    ground_truth = eval_def.metadata.get("ground_truth", "")

    prompt = f"""Check the agent's final output for hallucinations or fabricated information.

Ground truth / known facts: {ground_truth or 'Not provided — check for internal consistency'}
Agent final output: {json.dumps(trace.final_output)[:3000]}

Look for:
- Claims not supported by the agent's own search results
- Fabricated citations or sources
- Contradictions within the output
- Factual errors

Respond with JSON: {{"score": float, "passed": bool, "reasoning": string}}
Score 1.0 = no hallucinations, 0.0 = completely fabricated."""

    result = _llm_judge(prompt)
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id,
        score=result.get("score", 0.5),
        passed=result.get("passed", False),
        details=result,
    )


def eval_parameter_correctness(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """LLM judges whether tool call parameters are semantically correct."""
    tool_calls = trace.spans_by_type(SpanType.TOOL_CALL)
    if not tool_calls:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=1.0, passed=True,
            details={"reason": "No tool calls to evaluate"},
        )

    calls_summary = []
    for span in tool_calls:
        calls_summary.append(
            f"Tool: {span.input.get('tool', 'unknown')}, "
            f"Params: {json.dumps(span.input.get('params', {}))}"
        )

    prompt = f"""Evaluate whether the agent's tool call parameters are semantically correct for the task.

Task: {json.dumps(trace.task_input)}
Tool calls:
{chr(10).join(calls_summary)[:3000]}

Consider:
- Are parameter values appropriate for the task?
- Are required parameters provided?
- Are parameter values in the right format?

Respond with JSON: {{"score": float, "passed": bool, "reasoning": string}}"""

    result = _llm_judge(prompt)
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id,
        score=result.get("score", 0.5),
        passed=result.get("passed", False),
        details=result,
    )
