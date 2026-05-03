"""Streamlit dashboard for Agent Evaluation Framework.

Run with: streamlit run dashboards/streamlit_app.py
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_eval.storage.sqlite import SQLiteStorage

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="Agent Eval Dashboard",
    page_icon="📊",
    layout="wide",
)

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "demo_data.db")


def get_storage():
    if not os.path.exists(DB_PATH):
        return None
    return SQLiteStorage(DB_PATH)


# ── Sidebar ────────────────────────────────────────────────
st.sidebar.title("Agent Eval Dashboard")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Trace Explorer", "Eval Results", "Dataset Manager", "Compare Versions"],
)

storage = get_storage()
if storage is None:
    st.warning(f"No database found at {DB_PATH}. Run `examples/demo.py` first.")
    st.stop()

versions = storage.get_all_agent_versions()

# ── Overview ───────────────────────────────────────────────
if page == "Overview":
    st.title("Agent Evaluation Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Traces", storage.trace_count())
    col2.metric("Agent Versions", len(versions))
    col3.metric("Eval Definitions", len(storage.list_eval_defs()))
    col4.metric("Datasets", len(storage.list_datasets()))

    st.subheader("Score Trends by Version")

    all_scores = storage.get_score_history()
    if all_scores:
        df = pd.DataFrame([s.model_dump() for s in all_scores])
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        fig = px.line(
            df,
            x="timestamp",
            y="avg_score",
            color="agent_version",
            facet_col="eval_id",
            facet_col_wrap=4,
            title="Eval Scores Over Time",
            height=400,
        )
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig, use_container_width=True, key="overview_score_trends")
    else:
        st.info("No score history yet. Run the demo pipeline first.")

    st.subheader("Aggregate Scores by Version")
    version_choice = st.selectbox("Select version", versions)
    agg = storage.get_aggregate_scores(agent_version=version_choice)
    if agg:
        df_agg = pd.DataFrame(agg)
        st.dataframe(
            df_agg,
            column_config={
                "name": "Eval Name",
                "layer": "Layer",
                "avg_score": st.column_config.ProgressColumn(
                    "Avg Score", format="%.2f", min_value=0, max_value=1
                ),
                "pass_rate": st.column_config.ProgressColumn(
                    "Pass Rate", format="%.0f%%", min_value=0, max_value=1
                ),
                "count": "Traces",
            },
            use_container_width=True,
            hide_index=True,
        )

# ── Trace Explorer ─────────────────────────────────────────
elif page == "Trace Explorer":
    st.title("Trace Explorer")

    col1, col2 = st.columns(2)
    with col1:
        version_filter = st.selectbox("Agent Version", ["All"] + versions)
    with col2:
        search = st.text_input("Search task input")

    agent_v = version_filter if version_filter != "All" else None
    traces = storage.list_traces(agent_version=agent_v, limit=50)

    if search:
        traces = [
            t for t in traces
            if search.lower() in str(t.task_input).lower()
        ]

    st.write(f"Showing {len(traces)} traces")

    for trace in traces:
        with st.expander(
            f"[{trace.agent_version}] {str(trace.task_input.get('question', ''))[:80]}..."
        ):
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.json(trace.task_input)
                st.caption(f"Trace ID: {trace.id}")
                st.caption(f"Spans: {len(trace.spans)} | Duration: {trace.total_duration_ms:.0f}ms")

                for span in trace.spans:
                    icon = {"reasoning": "🧠", "tool_call": "🔧", "tool_result": "📋", "final_output": "✅"}
                    st.write(
                        f"{icon.get(span.type.value, '•')} **{span.name}** "
                        f"({span.type.value}) — {span.duration_ms:.0f}ms"
                    )
                    if span.error:
                        st.error(f"Error: {span.error}")

            with col_b:
                results = storage.get_results_for_trace(trace.id)
                if results:
                    for r in results:
                        score_color = "green" if r.passed else "red"
                        st.markdown(f":{score_color}[{r.eval_id}: {r.score:.2f}]")
                else:
                    st.caption("No eval results")

    st.download_button(
        "Export Traces JSONL",
        data="\n".join(
            str(t.model_dump_json()) for t in traces
        ),
        file_name="traces.jsonl",
    )

# ── Eval Results ───────────────────────────────────────────
elif page == "Eval Results":
    st.title("Evaluation Results")

    eval_defs = storage.list_eval_defs()

    tabs = st.tabs(["Score Distribution"] + [ed.name for ed in eval_defs])

    with tabs[0]:
        st.subheader("Score Distribution")

        # Gather all results
        all_evals_data = []
        for ed in eval_defs:
            results = storage.get_results_for_eval(ed.id)
            for r in results:
                all_evals_data.append({
                    "Eval": ed.name,
                    "Layer": ed.layer,
                    "Score": r.score,
                    "Passed": r.passed,
                })

        if all_evals_data:
            df_all = pd.DataFrame(all_evals_data)
            fig = px.box(
                df_all,
                x="Eval",
                y="Score",
                color="Layer",
                title="Score Distribution by Eval",
                height=400,
            )
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(fig, use_container_width=True, key="eval_results_box")

            fig2 = px.histogram(
                df_all,
                x="Score",
                color="Passed",
                facet_col="Eval",
                facet_col_wrap=4,
                title="Pass/Fail Distribution",
                height=400,
            )
            st.plotly_chart(fig2, use_container_width=True, key="eval_results_hist")

    for i, ed in enumerate(eval_defs):
        with tabs[i + 1]:
            st.subheader(f"{ed.name} ({ed.layer})")
            st.caption(ed.description)

            results = storage.get_results_for_eval(ed.id)
            if results:
                scores = [r.score for r in results]
                pass_count = sum(1 for r in results if r.passed)

                col1, col2, col3 = st.columns(3)
                col1.metric("Avg Score", f"{sum(scores)/len(scores):.2f}")
                col2.metric("Pass Rate", f"{pass_count/len(results):.0%}")
                col3.metric("Total Runs", len(results))

                df_r = pd.DataFrame([r.model_dump() for r in results])
                fig = px.histogram(df_r, x="score", nbins=10, title="Score Distribution")
                st.plotly_chart(fig, use_container_width=True, key=f"per_eval_hist_{ed.id}")

                st.dataframe(
                    df_r[["trace_id", "score", "passed", "timestamp"]].sort_values("score"),
                    use_container_width=True,
                    hide_index=True,
                )

# ── Dataset Manager ────────────────────────────────────────
elif page == "Dataset Manager":
    st.title("Dataset Manager")

    datasets = storage.list_datasets()

    if datasets:
        for ds in datasets:
            with st.expander(f"{ds.name} (v{ds.version}) — {len(ds.trace_ids)} traces"):
                st.json(ds.metadata)
                st.write(f"Created: {ds.created_at}")

                # Show traces in dataset
                for tid in ds.trace_ids[:5]:
                    trace = storage.get_trace(tid)
                    if trace:
                        st.caption(f"Trace: {str(trace.task_input.get('question', ''))[:60]}...")

                # Labels
                if ds.labels:
                    st.subheader("Labels")
                    st.json(ds.labels)

        st.divider()

    st.subheader("Create New Dataset")
    ds_name = st.text_input("Dataset name")
    version_select = st.selectbox("Sample from version", versions)
    n_samples = st.slider("Number of traces", 5, 50, 10)

    if st.button("Create Dataset"):
        from agent_eval.datasets import DatasetManager
        dm = DatasetManager(storage)
        trace_ids = dm.sample_traces_for_dataset(n_samples, version_select)
        ds = dm.create_from_traces(
            name=ds_name,
            trace_ids=trace_ids,
            metadata={"source_version": version_select},
        )
        st.success(f"Created dataset '{ds.name}' (v{ds.version}) with {len(ds.trace_ids)} traces")
        st.rerun()

# ── Compare Versions ───────────────────────────────────────
elif page == "Compare Versions":
    st.title("Version Comparison")

    if len(versions) < 2:
        st.warning("Need at least 2 agent versions to compare. Run V2 in the demo first.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        ver_a = st.selectbox("Version A", versions, index=0)
    with col2:
        ver_b = st.selectbox("Version B", versions, index=len(versions) - 1)

    from agent_eval.scoring import ScoreTracker
    tracker = ScoreTracker(storage)
    comparison = tracker.compare_versions(ver_a, ver_b)

    if comparison:
        comp_data = []
        for eval_id, data in comparison.items():
            delta = data.get("delta")
            comp_data.append({
                "Eval": eval_id,
                f"{ver_a} Score": data["version_a"],
                f"{ver_b} Score": data["version_b"],
                "Delta": delta,
                "Change": "Improved" if (delta and delta > 0.05) else (
                    "Regressed" if (delta and delta < -0.05) else "Stable"
                ),
            })

        df_comp = pd.DataFrame(comp_data)

        st.dataframe(
            df_comp,
            column_config={
                f"{ver_a} Score": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0, max_value=1
                ),
                f"{ver_b} Score": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0, max_value=1
                ),
            },
            use_container_width=True,
            hide_index=True,
        )

        # Bar chart comparison
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name=ver_a,
            x=[d["Eval"] for d in comp_data],
            y=[d[f"{ver_a} Score"] for d in comp_data],
        ))
        fig.add_trace(go.Bar(
            name=ver_b,
            x=[d["Eval"] for d in comp_data],
            y=[d[f"{ver_b} Score"] for d in comp_data],
        ))
        fig.update_layout(
            barmode="group",
            yaxis_range=[0, 1],
            title=f"Score Comparison: {ver_a} vs {ver_b}",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True, key="compare_bar")

        # Delta waterfall
        deltas = [(d["Eval"], d["Delta"]) for d in comp_data if d["Delta"] is not None]
        if deltas:
            fig2 = px.bar(
                x=[d[0] for d in deltas],
                y=[d[1] for d in deltas],
                title="Score Delta",
                labels={"x": "Eval", "y": "Delta"},
                height=300,
            )
            fig2.update_traces(
                marker_color=[
                    "green" if d > 0 else "red" for d in [d[1] for d in deltas]
                ]
            )
            st.plotly_chart(fig2, use_container_width=True, key="compare_delta")

st.sidebar.divider()
st.sidebar.caption(f"Database: {os.path.abspath(DB_PATH)}")
st.sidebar.caption(f"Versions: {', '.join(versions) if versions else 'none'}")
