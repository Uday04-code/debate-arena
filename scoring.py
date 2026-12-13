"""Transparent 100-point scoring rubric, validation, and winner calculation."""

from __future__ import annotations

import json
import re
from typing import Any

RUBRIC_CATEGORIES: list[tuple[str, str, int]] = [
    ("logical_reasoning", "Logical reasoning", 25),
    ("relevance_to_topic", "Relevance to topic", 25),
    ("evidence_and_examples", "Evidence and examples", 20),
    ("counterargument_quality", "Counterargument quality", 20),
    ("clarity_and_communication", "Clarity and communication", 10),
]

TOTAL_MAX_SCORE = sum(weight for _, _, weight in RUBRIC_CATEGORIES)


class JudgeOutputError(ValueError):
    """Raised when the Judge agent returns empty, malformed, or invalid JSON."""


def _strip_code_fences(raw_text: str) -> str:
    """Extract JSON content if wrapped in Markdown code fences or extra prose."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


def _parse_side_scores(side_data: Any, side_label: str) -> dict[str, Any]:
    """Validate category scores for one debater and compute the total automatically."""
    if not isinstance(side_data, dict):
        raise JudgeOutputError(f"Judge response is missing score object for {side_label}.")

    categories: dict[str, dict[str, Any]] = {}
    total_score = 0

    for key, display_name, max_points in RUBRIC_CATEGORIES:
        entry = side_data.get(key)
        if not isinstance(entry, dict):
            raise JudgeOutputError(
                f"Judge response is missing '{key}' category for {side_label}."
            )

        raw_score = entry.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise JudgeOutputError(
                f"Invalid numeric score for {side_label} -> {display_name}."
            )

        numeric_score = int(round(raw_score))
        if numeric_score < 0 or numeric_score > max_points:
            raise JudgeOutputError(
                f"Score {numeric_score} for {side_label} -> {display_name} "
                f"exceeds allowed range 0-{max_points}."
            )

        explanation = str(entry.get("explanation", "")).strip()
        if not explanation:
            raise JudgeOutputError(
                f"Judge response is missing explanation for {side_label} -> {display_name}."
            )

        categories[key] = {
            "label": display_name,
            "score": numeric_score,
            "max_score": max_points,
            "explanation": explanation,
        }
        total_score += numeric_score

    return {
        "categories": categories,
        "total": total_score,
        "max_total": TOTAL_MAX_SCORE,
    }


def _parse_string_list(value: Any, field_name: str) -> list[str]:
    """Normalize a list of feedback items and ensure at least one non-empty entry."""
    if not isinstance(value, list):
        raise JudgeOutputError(f"Judge response field '{field_name}' must be a list.")
    items = [str(item).strip() for item in value if str(item).strip()]
    if not items:
        raise JudgeOutputError(f"Judge response field '{field_name}' cannot be empty.")
    return items


def determine_winner(for_total: int, against_total: int) -> str:
    """Compare total scores and return 'FOR', 'AGAINST', or 'TIE'."""
    if for_total > against_total:
        return "FOR"
    if against_total > for_total:
        return "AGAINST"
    return "TIE"


def parse_judge_evaluation(raw_response: str) -> tuple[dict[str, Any], dict[str, Any], str]:
    """
    Parse and validate raw JSON text from the Judge agent.

    Returns:
        (scores_dict, judge_report_dict, winner)
    """
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise JudgeOutputError("Judge agent returned an empty response.")

    json_text = _strip_code_fences(raw_response)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise JudgeOutputError(
            f"Judge agent returned malformed JSON output: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise JudgeOutputError("Judge agent output must be a JSON object.")

    for_scores = _parse_side_scores(payload.get("for_evaluation"), "FOR")
    against_scores = _parse_side_scores(payload.get("against_evaluation"), "AGAINST")

    for_total = for_scores["total"]
    against_total = against_scores["total"]
    winner = determine_winner(for_total, against_total)

    overall_summary = str(payload.get("overall_summary", "")).strip()
    if not overall_summary:
        raise JudgeOutputError("Judge response is missing 'overall_summary'.")

    unsupported_claims = payload.get("unsupported_claims", [])
    if not isinstance(unsupported_claims, list):
        unsupported_claims = []
    unsupported_clean = [str(item).strip() for item in unsupported_claims if str(item).strip()]

    scores = {
        "FOR": for_scores,
        "AGAINST": against_scores,
        "max_total": TOTAL_MAX_SCORE,
    }

    judge_report = {
        "overall_summary": overall_summary,
        "winner": winner,
        "for_strengths": _parse_string_list(payload.get("for_strengths"), "for_strengths"),
        "for_weaknesses": _parse_string_list(payload.get("for_weaknesses"), "for_weaknesses"),
        "against_strengths": _parse_string_list(
            payload.get("against_strengths"), "against_strengths"
        ),
        "against_weaknesses": _parse_string_list(
            payload.get("against_weaknesses"), "against_weaknesses"
        ),
        "improvement_suggestions": _parse_string_list(
            payload.get("improvement_suggestions"), "improvement_suggestions"
        ),
        "unsupported_claims": unsupported_clean,
    }

    return scores, judge_report, winner
