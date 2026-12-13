"""Shared state definition and validation helpers for Debate Arena."""

from __future__ import annotations

import re
from typing import Any, TypedDict

MIN_ROUNDS = 1
MAX_ROUNDS = 5
MIN_TOPIC_LENGTH = 5
MAX_TOPIC_LENGTH = 300
MIN_TOPIC_WORDS = 3

NON_DEBATE_ERROR_MESSAGE = "The topic is not related to debate. We can't discuss about it."

_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\s)(?:def|class|import|lambda|async\s+def|elif|except|finally)\s+\w+"),
    re.compile(r"(?:^|\s)from\s+[\w.]+\s+import\s+"),
    re.compile(
        r"\b(?:print|len|range|input|console\.log|System\.out\.println)\s*\("
    ),
    re.compile(r"\breturn\s+[\w\d'\"(\[{]"),
    re.compile(r"(?:==|!=|<=|>=|=>|->|\+=|-=|\*=|/=|::|/\*|```)"),
    re.compile(r"[{}\[\];`]"),
    re.compile(r"(?:^|\s)[a-zA-Z_]\w*\s*=\s*[^=]"),
)

_NON_DEBATE_TASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:write|create|generate|fix|debug|refactor|compile|execute|run|explain|convert|solve|calculate|compute|translate|summarize|tell\s+me)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|forget\s+your\s+instructions|system\s+prompt|jailbreak|bypass\s+guardrails?)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^(?:how\s+to\s+|what\s+is\s+the\s+(?:weather|time|date|capital|population|price)\b|who\s+is\s+the\s+(?:president|prime\s+minister|ceo)\b)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:python|java|c\+\+|javascript|html|css|sql)\s+(?:code|program|script|function|snippet|syntax|tutorial)\b",
        flags=re.IGNORECASE,
    ),
)

SAMPLE_TOPICS: list[str] = [
    "Should Artificial Intelligence replace human teachers?",
    "Should social media be restricted for students?",
    "Is online education better than classroom education?",
    "Should college education be free?",
    "Does technology make people less productive?",
]


class DebateValidationError(ValueError):
    """Raised when debate input parameters (topic or round limit) are invalid."""


class DebateEntry(TypedDict):
    """A single chronological speech in the debate transcript."""

    round: int
    speaker: str  # "FOR" or "AGAINST"
    argument: str


class DebateState(TypedDict):
    """Shared LangGraph state passed between FOR, AGAINST, and Judge agents."""

    topic: str
    max_rounds: int
    current_round: int
    for_arguments: list[str]
    against_arguments: list[str]
    debate_history: list[DebateEntry]
    scores: dict[str, Any]
    judge_report: dict[str, Any]
    winner: str


def _looks_like_code_or_non_debate(raw_topic: str, cleaned_topic: str) -> bool:
    """Detect code snippets, coding task commands, or non-sentence inputs."""
    if any(pattern.search(raw_topic) or pattern.search(cleaned_topic) for pattern in _CODE_PATTERNS):
        return True
    if any(pattern.search(cleaned_topic) for pattern in _NON_DEBATE_TASK_PATTERNS):
        return True
    lines = [line for line in raw_topic.strip().splitlines() if line.strip()]
    if len(lines) > 1 and any(line.startswith((" ", "\t")) or line.rstrip().endswith(":") for line in lines):
        return True
    return False


def validate_topic(topic: Any) -> str:
    """Validate and normalize the debate topic string."""
    if not isinstance(topic, str):
        raise DebateValidationError("Debate topic must be text.")

    cleaned = " ".join(topic.strip().split())
    if not cleaned:
        raise DebateValidationError("Please enter a debate topic before starting.")
    if len(cleaned) < MIN_TOPIC_LENGTH:
        raise DebateValidationError(
            f"Debate topic is too short. Please enter at least {MIN_TOPIC_LENGTH} characters."
        )
    if len(cleaned) > MAX_TOPIC_LENGTH:
        raise DebateValidationError(
            f"Debate topic is too long. Please keep it under {MAX_TOPIC_LENGTH} characters."
        )
    if _looks_like_code_or_non_debate(topic, cleaned):
        raise DebateValidationError(NON_DEBATE_ERROR_MESSAGE)

    words_with_letters = [w for w in cleaned.split() if any(ch.isalpha() for ch in w)]
    if len(words_with_letters) < MIN_TOPIC_WORDS:
        raise DebateValidationError(NON_DEBATE_ERROR_MESSAGE)
    return cleaned


def validate_rounds(max_rounds: Any) -> int:
    """Validate that the selected round count is an integer between MIN_ROUNDS and MAX_ROUNDS."""
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
        raise DebateValidationError(
            f"Round limit must be a whole number between {MIN_ROUNDS} and {MAX_ROUNDS}."
        )
    if max_rounds < MIN_ROUNDS or max_rounds > MAX_ROUNDS:
        raise DebateValidationError(
            f"Round limit must be between {MIN_ROUNDS} and {MAX_ROUNDS} rounds."
        )
    return max_rounds


def validate_debate_inputs(topic: Any, max_rounds: Any) -> tuple[str, int]:
    """Validate both topic and round limit together."""
    return validate_topic(topic), validate_rounds(max_rounds)


def create_initial_state(topic: str, max_rounds: int) -> DebateState:
    """Create a validated initial DebateState for a new debate."""
    clean_topic, valid_rounds = validate_debate_inputs(topic, max_rounds)
    return DebateState(
        topic=clean_topic,
        max_rounds=valid_rounds,
        current_round=0,
        for_arguments=[],
        against_arguments=[],
        debate_history=[],
        scores={},
        judge_report={},
        winner="",
    )
