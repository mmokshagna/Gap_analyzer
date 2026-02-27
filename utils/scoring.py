"""Aggregate control results into a compliance score and executive summary."""

from typing import Dict, List, Optional, TypedDict

from modules.evaluator import ControlResult

# ── Types ────────────────────────────────────────────────────────────────────


class ScoreData(TypedDict):
    score: Optional[float]          # 0–100, or None when evaluation errors are present
    met: int
    partial: int
    missing: int
    total: int
    evaluation_errors_count: int          # controls that returned EVALUATION_ERROR
    evaluation_errors_controls: List[str] # their control_ids


# ── Constants ────────────────────────────────────────────────────────────────

_STATUS_WEIGHT: Dict[str, float] = {
    "MET": 1.0,
    "PARTIAL": 0.5,
    "MISSING": 0.0,
}


# ── Public API ───────────────────────────────────────────────────────────────


def compute_score(results: List[ControlResult]) -> ScoreData:
    """
    Compute an aggregate compliance score from a list of control results.

    Each control contributes a weight:  MET=1.0, PARTIAL=0.5, MISSING=0.0.
    The overall score is the mean weight expressed as a percentage.

    Args:
        results: Evaluated control results.

    Returns:
        A :class:`ScoreData` dict with overall score and per-status counts.
    """
    if not results:
        return ScoreData(
            score=0.0, met=0, partial=0, missing=0, total=0,
            evaluation_errors_count=0, evaluation_errors_controls=[],
        )

    # Separate evaluation errors from scoreable results.
    errors = [r for r in results if r["status"] == "EVALUATION_ERROR"]
    scoreable = [r for r in results if r["status"] != "EVALUATION_ERROR"]

    counts: Dict[str, int] = {"MET": 0, "PARTIAL": 0, "MISSING": 0}
    weighted_sum = 0.0

    for r in scoreable:
        status = r["status"]
        counts[status] = counts.get(status, 0) + 1
        weighted_sum += _STATUS_WEIGHT.get(status, 0.0)

    # Do not produce a score when any control failed evaluation — a partial
    # score would be misleading (it would look better than reality).
    score: Optional[float] = (
        None
        if errors
        else round((weighted_sum / len(scoreable)) * 100, 1) if scoreable else 0.0
    )

    return ScoreData(
        score=score,
        met=counts["MET"],
        partial=counts["PARTIAL"],
        missing=counts["MISSING"],
        total=len(results),
        evaluation_errors_count=len(errors),
        evaluation_errors_controls=[r["control_id"] for r in errors],
    )


def generate_summary(results: List[ControlResult], score_data: ScoreData) -> str:
    """
    Return a plain-English executive summary as a Markdown string.

    Args:
        results:    Full list of evaluated control results.
        score_data: Pre-computed score data from :func:`compute_score`.

    Returns:
        Multi-line Markdown string suitable for ``st.markdown()``.
    """
    score = score_data["score"]
    if score is None:
        return "> ⚠️ **Score unavailable** — one or more controls could not be evaluated due to API errors."
    risk_level = "Low" if score >= 80 else "Medium" if score >= 50 else "High"

    missing = [r for r in results if r["status"] == "MISSING"]
    partial = [r for r in results if r["status"] == "PARTIAL"]

    lines = [
        f"### Overall Compliance Score: {score}% — {risk_level} Risk",
        "",
        f"| Status | Count |",
        f"|--------|-------|",
        f"| Met | {score_data['met']} / {score_data['total']} |",
        f"| Partial | {score_data['partial']} / {score_data['total']} |",
        f"| Missing | {score_data['missing']} / {score_data['total']} |",
        "",
    ]

    if missing:
        lines.append("#### Critical Gaps — Controls Not Addressed")
        for r in missing:
            lines.append(
                f"- **{r['control_id']}**: {r['gap_description'] or 'No policy coverage found.'}"
            )
        lines.append("")

    if partial:
        lines.append("#### Partial Controls — Require Strengthening")
        for r in partial:
            lines.append(
                f"- **{r['control_id']}**: {r['gap_description'] or 'Incomplete coverage.'}"
            )
        lines.append("")

    # Overall narrative
    if score >= 80:
        lines.append(
            "> **Assessment:** The policy document demonstrates strong SOC 2 compliance "
            "coverage. Address the remaining gaps before scheduling your audit."
        )
    elif score >= 50:
        lines.append(
            "> **Assessment:** The policy document shows moderate compliance coverage. "
            "Significant gaps must be remediated prior to audit. Prioritise the MISSING controls."
        )
    else:
        lines.append(
            "> **Assessment:** The policy document has critical compliance gaps. "
            "Substantial policy development is required before pursuing SOC 2 certification."
        )

    return "\n".join(lines)
