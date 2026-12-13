"""Judge Agent: evaluates the complete debate transcript using a 100-point rubric."""

from __future__ import annotations

from typing import Any

from llm_client import BaseLLMClient
from scoring import parse_judge_evaluation
from state import DebateState

JUDGE_SYSTEM_PROMPT = """You are an impartial academic Debate Judge evaluating a multi-round debate.

Responsibilities:
1. Read the complete debate transcript carefully and evaluate BOTH sides independently and fairly.
2. Score each side strictly using this 100-point rubric:
   - logical_reasoning (0 to 25)
   - relevance_to_topic (0 to 25)
   - evidence_and_examples (0 to 20)
   - counterargument_quality (0 to 20)
   - clarity_and_communication (0 to 10)
3. Base scores strictly on the actual arguments in the transcript—never give arbitrary or templated scores.
4. Strictly enforce topic relevance: if either side drifted off-topic or failed to address the assigned debate topic, heavily penalize "relevance_to_topic" and call out the diversion in their weaknesses.
5. Do NOT fabricate statistics or references. If either debater made an unsupported factual claim or invented numbers, note it in "unsupported_claims" and factor it into evidence_and_examples.
6. Return ONLY a valid JSON object matching this exact schema:
{
  "overall_summary": "2-3 sentence summary comparing both debaters",
  "for_evaluation": {
    "logical_reasoning": {"score": 0, "explanation": "..."},
    "relevance_to_topic": {"score": 0, "explanation": "..."},
    "evidence_and_examples": {"score": 0, "explanation": "..."},
    "counterargument_quality": {"score": 0, "explanation": "..."},
    "clarity_and_communication": {"score": 0, "explanation": "..."}
  },
  "against_evaluation": {
    "logical_reasoning": {"score": 0, "explanation": "..."},
    "relevance_to_topic": {"score": 0, "explanation": "..."},
    "evidence_and_examples": {"score": 0, "explanation": "..."},
    "counterargument_quality": {"score": 0, "explanation": "..."},
    "clarity_and_communication": {"score": 0, "explanation": "..."}
  },
  "for_strengths": ["...", "..."],
  "for_weaknesses": ["...", "..."],
  "against_strengths": ["...", "..."],
  "against_weaknesses": ["...", "..."],
  "improvement_suggestions": ["...", "..."],
  "unsupported_claims": ["..."]
}
"""


def format_transcript(state: DebateState) -> str:
    """Format the chronological debate history for Judge evaluation."""
    if not state["debate_history"]:
        return "No arguments were recorded."

    lines: list[str] = []
    for entry in state["debate_history"]:
        lines.append(
            f"[Round {entry['round']} - {entry['speaker']} AGENT]\n{entry['argument']}"
        )
    return "\n\n".join(lines)


def build_judge_user_prompt(state: DebateState) -> str:
    """Construct the evaluation prompt with topic, round count, and full transcript."""
    transcript = format_transcript(state)
    return (
        f"Debate Topic: {state['topic']}\n"
        f"Completed Rounds: {state['current_round']} of {state['max_rounds']}\n\n"
        f"Complete Debate Transcript:\n{transcript}\n\n"
        "Evaluate both sides fairly using the 100-point rubric and return ONLY valid JSON."
    )


def run_judge_agent(state: DebateState, llm_client: BaseLLMClient) -> dict[str, Any]:
    """Evaluate the transcript and return validated scores, report, and winner."""
    user_prompt = build_judge_user_prompt(state)
    raw_response = llm_client.generate(
        JUDGE_SYSTEM_PROMPT,
        user_prompt,
        json_mode=True,
    )
    scores, judge_report, winner = parse_judge_evaluation(raw_response)

    return {
        "scores": scores,
        "judge_report": judge_report,
        "winner": winner,
    }
