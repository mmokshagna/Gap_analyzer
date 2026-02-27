"""SOC 2 Policy Gap Analyzer — Streamlit entry point."""

import os
from typing import List, Optional

import json
import streamlit as st
from dotenv import load_dotenv

from controls.soc2_controls import SOC2_CONTROLS
from modules.chunker import chunk_text
from modules.evaluator import ControlResult, evaluate_control
from modules.pdf_extractor import extract_text
from modules.retriever import TFIDFRetriever
from services.llm.base import LLMClient
from services.llm.factory import (
    ANTHROPIC_MODELS,
    OPENAI_MODELS,
    PROVIDERS,
    get_llm_client,
)
from utils.scoring import ScoreData, compute_score, generate_summary

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SOC 2 Gap Analyzer",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────

_STATUS_ICON = {"MET": "🟢", "PARTIAL": "🟡", "MISSING": "🔴", "EVALUATION_ERROR": "⚠️"}
_STATUS_ORDER = {"EVALUATION_ERROR": 0, "MISSING": 1, "PARTIAL": 2, "MET": 3}


# ── Helpers ───────────────────────────────────────────────────────────────────


def _get_api_key(provider: str) -> Optional[str]:
    """Return API key for *provider* from session state or environment."""
    env_var = "ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENAI_API_KEY"
    return st.session_state.get(f"api_key_{provider}") or os.getenv(env_var)


def _render_control_card(result: ControlResult, title: str) -> None:
    icon = _STATUS_ICON.get(result["status"], "⚪")
    label = f"{icon} **{result['control_id']}** — {title}"

    with st.expander(label, expanded=(result["status"] != "MET")):
        col_left, col_right = st.columns([1, 3])

        with col_left:
            st.metric("Status", result["status"])
            st.metric("Confidence", f"{result['confidence']:.0%}")

        with col_right:
            if result["status"] == "EVALUATION_ERROR":
                st.error(
                    f"**LLM evaluation failed:** {result.get('error_message', 'Unknown error')}. "
                    "This control was not scored."
                )
            else:
                if result["evidence"]:
                    st.markdown("**Evidence found in policy:**")
                    st.caption(f'"{result["evidence"]}"')

                if result["gap_description"]:
                    st.warning(f"**Gap:** {result['gap_description']}")

                if result["recommendation"]:
                    st.info(f"**Recommendation:** {result['recommendation']}")


def _run_analysis(
    file_bytes: bytes,
    llm_client: LLMClient,
) -> List[ControlResult]:
    """
    Full pipeline: extract → chunk → index → evaluate.

    All progress is reported via ``st.status`` / ``st.write`` so the user
    sees live updates without any extra threading.
    """
    results: List[ControlResult] = []

    with st.status("Running gap analysis…", expanded=True) as status_box:

        # 1. Extract ──────────────────────────────────────────────────────────
        st.write("📄 Extracting text from PDF…")
        raw_text = extract_text(file_bytes)  # raises on failure
        st.write(f"✅ Extracted **{len(raw_text):,}** characters.")

        # 2. Chunk ────────────────────────────────────────────────────────────
        st.write("✂️  Chunking document…")
        chunks = chunk_text(raw_text, chunk_size=400, overlap=80)
        st.write(f"✅ Created **{len(chunks)}** chunks.")

        # 3. Index ────────────────────────────────────────────────────────────
        st.write("🔍 Building TF-IDF index…")
        retriever = TFIDFRetriever(chunks)
        st.write("✅ Index ready.")

        # 4. Evaluate each control ────────────────────────────────────────────
        st.write(f"🤖 Evaluating **{len(SOC2_CONTROLS)}** controls…")
        progress_bar = st.progress(0.0, text="Starting…")

        for i, control in enumerate(SOC2_CONTROLS):
            progress_bar.progress(
                i / len(SOC2_CONTROLS),
                text=f"Evaluating {control.id}…",
            )

            query = (
                f"{control.title} {control.description} "
                + " ".join(control.keywords)
            )
            context_chunks = retriever.retrieve(query, top_k=5)

            result = evaluate_control(control, context_chunks, llm_client)
            results.append(result)

        progress_bar.progress(1.0, text="Done!")
        status_box.update(label="✅ Analysis complete!", state="complete", expanded=False)

    return results


def _render_downloads(
    results: List[ControlResult],
    score_data: ScoreData,
    summary: str,
) -> None:
    """Render two side-by-side download buttons."""
    full_payload = json.dumps(results, indent=2)

    score_payload = json.dumps(
        {
            "score": score_data,
            "executive_summary": summary,
        },
        indent=2,
    )

    st.divider()
    col_a, col_b = st.columns(2)
    col_a.download_button(
        label="⬇  Full Results (JSON)",
        data=full_payload,
        file_name="soc2_full_results.json",
        mime="application/json",
        use_container_width=True,
        help="All 10 control evaluations with evidence, gaps, and recommendations.",
    )
    col_b.download_button(
        label="⬇  Score + Summary (JSON)",
        data=score_payload,
        file_name="soc2_score_summary.json",
        mime="application/json",
        use_container_width=True,
        help="Compliance score, status counts, and executive summary text.",
    )


def _render_score_banner(score_data: ScoreData) -> None:
    score = score_data["score"]

    if score is None:
        st.markdown("<h2 style='color:gray;'>Compliance Score: N/A</h2>", unsafe_allow_html=True)
    else:
        color = "green" if score >= 80 else "orange" if score >= 50 else "red"
        st.markdown(
            f"<h2 style='color:{color};'>Compliance Score: {score}%</h2>",
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Controls", score_data["total"])
    c2.metric("Met ✅", score_data["met"])
    c3.metric("Partial 🟡", score_data["partial"])
    c4.metric("Missing 🔴", score_data["missing"])
    c5.metric("Errors ⚠️", score_data["evaluation_errors_count"])


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🔒 SOC 2 Gap Analyzer")
        st.caption("CC6 · CC7 · CC8 Trust Services Criteria")
        st.divider()

        st.subheader("Configuration")
        provider = st.selectbox("Provider", options=PROVIDERS, index=0)

        key_placeholder = "sk-ant-…" if provider == "Anthropic" else "sk-…"
        env_hint = "ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENAI_API_KEY"
        key_input = st.text_input(
            f"{provider} API Key",
            type="password",
            placeholder=key_placeholder,
            help=f"Stored for this session only. Set {env_hint} in .env to skip this.",
        )
        if key_input:
            st.session_state[f"api_key_{provider}"] = key_input

        model_options = ANTHROPIC_MODELS if provider == "Anthropic" else OPENAI_MODELS
        model = st.selectbox("Model", options=model_options, index=0)

        st.divider()
        st.subheader("Controls in scope")
        for c in SOC2_CONTROLS:
            st.caption(f"**{c.id}** — {c.title}")

    # ── Main area ─────────────────────────────────────────────────────────────
    st.title("SOC 2 Policy Gap Analyzer")
    st.markdown(
        "Upload a security policy document and get an instant compliance gap report "
        "against **10 SOC 2 Trust Services Criteria** controls across CC6, CC7, and CC8."
    )

    uploaded_file = st.file_uploader(
        "Upload Policy Document (PDF)",
        type=["pdf"],
        help="Text-based PDFs only. Scanned/image PDFs are not supported.",
    )

    if not uploaded_file:
        st.info("⬆️  Upload a PDF above to begin.", icon="📋")
        return

    api_key = _get_api_key(provider)
    if not api_key:
        env_var = "ANTHROPIC_API_KEY" if provider == "Anthropic" else "OPENAI_API_KEY"
        st.warning(
            f"Enter your {provider} API key in the sidebar, "
            f"or set `{env_var}` in a `.env` file.",
            icon="🔑",
        )
        return

    if st.button("▶  Run Gap Analysis", type="primary", use_container_width=True):
        llm_client = get_llm_client(provider=provider, api_key=api_key, model=model)

        try:
            results = _run_analysis(uploaded_file.read(), llm_client)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
            return

        # Store in session so the page doesn't re-run analysis on widget interaction
        st.session_state["results"] = results
        st.session_state["model_used"] = model

    # Render results if available
    if "results" not in st.session_state:
        return

    results: List[ControlResult] = st.session_state["results"]
    score_data = compute_score(results)
    summary = generate_summary(results, score_data)
    control_title_map = {c.id: c.title for c in SOC2_CONTROLS}

    st.divider()

    # Error banner — shown when any control could not be evaluated
    if score_data["evaluation_errors_count"] > 0:
        n = score_data["evaluation_errors_count"]
        ids = ", ".join(score_data["evaluation_errors_controls"])
        st.error(
            f"**Analysis incomplete — {n} control(s) could not be evaluated** ({ids}). "
            "The compliance score is unavailable. Check your API key and credit balance, "
            "then re-run the analysis.",
            icon="🚨",
        )

    # Score banner
    _render_score_banner(score_data)

    # Executive summary
    st.divider()
    st.subheader("Executive Summary")
    st.markdown(summary)

    # Per-control cards — worst-first ordering
    st.divider()
    st.subheader("Control Detail")
    sorted_results = sorted(results, key=lambda r: _STATUS_ORDER.get(r["status"], 3))

    for result in sorted_results:
        _render_control_card(result, control_title_map.get(result["control_id"], ""))

    _render_downloads(results, score_data, summary)


if __name__ == "__main__":
    main()
