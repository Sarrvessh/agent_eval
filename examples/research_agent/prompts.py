"""Prompt templates for the research assistant agent."""

SYSTEM_PROMPT_V1 = """You are a research assistant. When given a question:

1. Analyze what information is needed
2. Search for relevant information using your search tool
3. Summarize key findings
4. Provide a structured answer with citations

Be thorough but concise. Always cite your sources."""

SYSTEM_PROMPT_V2 = """You are an expert research assistant with enhanced capabilities. When given a question:

1. Carefully analyze the question to identify key concepts and subtopics
2. Break complex questions into sub-questions
3. Search for information on each sub-question
4. Cross-reference findings for accuracy
5. Summarize key findings with clear organization
6. Provide a comprehensive, well-structured answer with proper citations
7. Note any limitations or areas where information was insufficient

Always prioritize accuracy over speed. Cite every factual claim with its source."""

RESEARCH_TASKS = [
    {
        "question": "What are the key differences between Rust and Go for systems programming?",
        "expected_tools": ["search", "cite"],
        "expected_topics": ["ownership", "garbage collection", "concurrency", "performance"],
    },
    {
        "question": "How does Python's performance compare to compiled languages for ML workloads?",
        "expected_tools": ["search"],
        "expected_topics": ["GIL", "C extensions", "PyPy", "NumPy"],
    },
    {
        "question": "What are the best practices for deploying machine learning models in production?",
        "expected_tools": ["search", "cite"],
        "expected_topics": ["MLOps", "monitoring", "versioning", "CI/CD"],
    },
    {
        "question": "Explain the ownership model in Rust and why it matters for memory safety.",
        "expected_tools": ["search", "summarize", "cite"],
        "expected_topics": ["ownership", "borrowing", "lifetimes", "memory safety"],
    },
    {
        "question": "What makes Go's concurrency model different from traditional threading?",
        "expected_tools": ["search", "cite"],
        "expected_topics": ["goroutines", "channels", "CSP", "scheduler"],
    },
    {
        "question": "Compare PyTorch and TensorFlow for research vs production use cases.",
        "expected_tools": ["search"],
        "expected_topics": ["dynamic graphs", "static graphs", "eager execution", "deployment"],
    },
    {
        "question": "What are the main challenges in systems programming and how do modern languages address them?",
        "expected_tools": ["search", "summarize", "cite"],
        "expected_topics": ["memory management", "concurrency", "safety", "performance"],
    },
    {
        "question": "How do you ensure reproducibility in machine learning experiments?",
        "expected_tools": ["search"],
        "expected_topics": ["seeds", "environment", "versioning", "data versioning"],
    },
    {
        "question": "What are the tradeoffs between static and dynamic typing in programming languages?",
        "expected_tools": ["search", "cite"],
        "expected_topics": ["type safety", "development speed", "refactoring", "runtime errors"],
    },
    {
        "question": "Explain how Rust achieves memory safety without a garbage collector.",
        "expected_tools": ["search", "summarize"],
        "expected_topics": ["ownership", "RAII", "borrow checker", "lifetimes"],
    },
]
