"""Simulated tools for the research assistant agent."""

from __future__ import annotations

import random
import time
from typing import Any

# Simulated knowledge base for search
_KNOWLEDGE_BASE: dict[str, list[dict[str, str]]] = {
    "rust": [
        {"title": "Rust Programming Language", "snippet": "Rust is a systems programming language focused on safety, speed, and concurrency. It prevents segfaults and guarantees thread safety.", "source": "rust-lang.org"},
        {"title": "Rust vs Go Comparison", "snippet": "Rust offers zero-cost abstractions and memory safety without garbage collection. Go prioritizes simplicity and fast compilation.", "source": "stackoverflow.com"},
        {"title": "Why Rust for Systems Programming", "snippet": "Rust's ownership model eliminates data races at compile time. It's used in Firefox, Dropbox, and Cloudflare.", "source": "infoq.com"},
    ],
    "go": [
        {"title": "Go Programming Language", "snippet": "Go is a statically typed, compiled language designed at Google. Known for simplicity, fast compilation, and built-in concurrency.", "source": "go.dev"},
        {"title": "Golang Performance", "snippet": "Go compiles to native code with fast startup times. Its goroutines are lightweight compared to OS threads.", "source": "benchmarksgame-team.debian.org"},
        {"title": "Go vs Rust for Web Services", "snippet": "Go excels at network services and CLI tools. Rust is better for performance-critical systems.", "source": "medium.com"},
    ],
    "python": [
        {"title": "Python Overview", "snippet": "Python is a high-level, interpreted language with dynamic typing. It emphasizes code readability.", "source": "python.org"},
        {"title": "Python Performance Tips", "snippet": "Use list comprehensions, built-in functions, and consider PyPy for JIT compilation.", "source": "realpython.com"},
    ],
    "machine learning": [
        {"title": "Introduction to Machine Learning", "snippet": "ML is a subset of AI that enables systems to learn from data without explicit programming.", "source": "coursera.org"},
        {"title": "PyTorch vs TensorFlow", "snippet": "PyTorch offers dynamic computation graphs and is preferred for research. TensorFlow has stronger production deployment.", "source": "kdnuggets.com"},
        {"title": "ML Best Practices 2024", "snippet": "Focus on data quality, model interpretability, and MLOps for production ML systems.", "source": "ml-ops.org"},
    ],
    "systems programming": [
        {"title": "What is Systems Programming", "snippet": "Systems programming involves writing software that provides services to other software, like OS kernels, drivers, and compilers.", "source": "wikipedia.org"},
        {"title": "Rust for Systems Programming", "snippet": "Rust's zero-cost abstractions make it ideal for systems programming without sacrificing safety.", "source": "rust-lang.org"},
    ],
    "default": [
        {"title": "General Search Result", "snippet": "Found relevant information about the query topic.", "source": "example.com"},
        {"title": "Additional Context", "snippet": "More information and related topics are available.", "source": "reference.com"},
    ],
}


def search(query: str, max_results: int = 3) -> dict[str, Any]:
    """Simulated web search. Returns snippets from the knowledge base."""
    time.sleep(random.uniform(0.1, 0.3))

    query_lower = query.lower()
    results = []

    for key, entries in _KNOWLEDGE_BASE.items():
        if key in query_lower:
            results.extend(entries)

    if not results:
        results = _KNOWLEDGE_BASE["default"]

    results = results[:max_results]
    return {
        "query": query,
        "results": results,
        "total_found": len(results),
    }


def summarize(text: str, max_length: int = 200) -> dict[str, Any]:
    """Simulated text summarization."""
    time.sleep(random.uniform(0.05, 0.15))

    if len(text) <= max_length:
        summary = text
    else:
        summary = text[:max_length].rsplit(" ", 1)[0] + "..."

    return {
        "original_length": len(text),
        "summary": summary,
        "max_length": max_length,
    }


def cite(source: str) -> dict[str, Any]:
    """Format a citation for a source."""
    return {
        "source": source,
        "citation": f"[Source: {source}]",
        "accessed": "2025-01-01",
    }
