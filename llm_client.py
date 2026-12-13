"""Gemini API client, error handling, and clearly labelled Demo Mode client."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 45


class LLMClientError(RuntimeError):
    """Base user-friendly error for LLM invocation failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when GEMINI_API_KEY is missing or left as the example placeholder."""


class LLMTimeoutError(LLMClientError):
    """Raised when the LLM request exceeds the configured timeout."""


class LLMConnectionError(LLMClientError):
    """Raised when the Gemini API cannot be reached or rejects the request."""


class LLMEmptyResponseError(LLMClientError):
    """Raised when the LLM returns an empty response."""


class BaseLLMClient(Protocol):
    """Minimal interface implemented by live Gemini, Demo, and test mock clients."""

    is_demo_mode: bool

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        """Generate a text response for the given system and user prompts."""


def load_environment() -> None:
    """Load environment variables from debate-arena/.env if present."""
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=True)


def get_configured_api_key() -> str:
    """Return GEMINI_API_KEY after loading .env, without logging or exposing it."""
    load_environment()
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_configured_model() -> str:
    """Return the configured Gemini model name from .env or default."""
    load_environment()
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def has_valid_api_key() -> bool:
    """Check whether a non-placeholder GEMINI_API_KEY appears configured."""
    api_key = get_configured_api_key()
    return bool(api_key) and api_key != "your_gemini_api_key_here"


class GeminiLLMClient:
    """Live Google Gemini API client using the official google-genai SDK."""

    is_demo_mode: bool = False

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        load_environment()
        resolved_key = (api_key if api_key is not None else get_configured_api_key()).strip()
        if not resolved_key or resolved_key == "your_gemini_api_key_here":
            raise MissingAPIKeyError(
                "Missing GEMINI_API_KEY. Add your key to debate-arena/.env "
                "(see .env.example) or enable Demo Mode for offline presentation."
            )

        self.model = (model or get_configured_model()).strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = timeout_seconds

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMConnectionError(
                "google-genai package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._types = types
        self._client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=timeout_seconds * 1000),
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        """Call Gemini and return non-empty text, raising friendly errors on failure."""
        config_kwargs: dict[str, object] = {
            "system_instruction": system_prompt,
            "temperature": 0.4 if json_mode else 0.7,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        config = self._types.GenerateContentConfig(**config_kwargs)

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Gemini API timed out after {self.timeout_seconds} seconds. Please try again."
            ) from exc
        except Exception as exc:
            message = str(exc).lower()
            if "timeout" in message or "timed out" in message or "deadline" in message:
                raise LLMTimeoutError(
                    f"Gemini API request timed out after {self.timeout_seconds} seconds."
                ) from exc
            if (
                "api key" in message
                or "api_key" in message
                or "permission" in message
                or "401" in message
                or "403" in message
            ):
                raise MissingAPIKeyError(
                    "Gemini API rejected the configured API key. Please verify GEMINI_API_KEY in .env."
                ) from exc
            if "404" in message or "not_found" in message or "not found" in message or "no longer available" in message:
                raise LLMConnectionError(
                    f"Gemini model '{self.model}' was not found or is unavailable. "
                    f"Update GEMINI_MODEL in .env (for example: {DEFAULT_GEMINI_MODEL})."
                ) from exc
            if "429" in message or "quota" in message or "rate limit" in message:
                raise LLMConnectionError(
                    "Gemini API rate limit or quota reached. Wait a moment or enable Demo Mode."
                ) from exc
            raise LLMConnectionError(
                "Unable to connect to Gemini API. Check your internet connection and model configuration."
            ) from exc

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMEmptyResponseError(
                "Gemini returned an empty response. Please retry the debate."
            )
        return text.strip()


class DemoMockLLMClient:
    """
    Clearly labelled offline Demo Mode client for presentations when API access is unavailable.

    Generates structured, round-aware responses without claiming to be live Gemini output.
    """

    is_demo_mode: bool = True

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> str:
        if json_mode or "Debate Judge" in system_prompt:
            return self._build_demo_judge_json(user_prompt)

        topic = self._extract_field(user_prompt, "Topic", "the selected debate topic")
        round_num = int(self._extract_field(user_prompt, "Current Round", "1") or "1")

        if system_prompt.startswith("You are the FOR Debater"):
            return self._build_demo_for_argument(topic, round_num)
        if system_prompt.startswith("You are the AGAINST Debater"):
            return self._build_demo_against_argument(topic, round_num)
        return self._build_demo_judge_json(user_prompt)

    @staticmethod
    def _extract_field(text: str, label: str, default: str) -> str:
        match = re.search(rf"^{re.escape(label)}:\s*(.+)$", text, flags=re.MULTILINE)
        return match.group(1).strip() if match else default

    @staticmethod
    def _build_demo_for_argument(topic: str, round_num: int) -> str:
        bodies = [
            (
                f"Taking the affirmative stance on '{topic}', structured adoption creates measurable "
                f"educational consistency and broader access for learners. When institutions apply clear "
                f"standards and guided support, students from underserved regions gain opportunities they "
                f"otherwise lack, strengthening equity across classrooms."
            ),
            (
                f"Addressing the AGAINST side's concern about unintended side effects on '{topic}', "
                f"risks are best managed through transparent guardrails rather than avoiding progress. "
                f"Practical pilots in schools show that combining clear policy oversight with learner "
                f"feedback improves accountability while preserving human mentorship."
            ),
            (
                f"Moving beyond short-term friction on '{topic}', long-term adaptability prepares students "
                f"for modern analytical problem-solving. Rather than preserving outdated bottlenecks, "
                f"educators can redirect time saved toward deeper Socratic discussion and individualized coaching."
            ),
            (
                f"Even if transition costs exist around '{topic}', phased implementation mitigates disruption. "
                f"Training workshops and transparent evaluation rubrics allow students and instructors to "
                f"adopt best practices gradually without sacrificing academic integrity."
            ),
            (
                f"Furthermore, regarding '{topic}', empowering students with timely feedback loops "
                f"encourages active self-assessment rather than passive memorization, helping learners "
                f"identify misconceptions earlier in the semester."
            ),
            (
                f"Another critical advantage in favor of '{topic}' is scalability across diverse "
                f"learning paces. Students who need extra practice receive patient reinforcement while "
                f"advanced learners can explore deeper enrichment topics."
            ),
            (
                f"Opponents often overlook the baseline inequities of the status quo around '{topic}'. "
                f"Measured reform targets existing bottlenecks in student support without removing "
                f"institutional oversight."
            ),
            (
                f"When evaluated against measurable learning objectives, the supportive framework for "
                f"'{topic}' enables teachers and administrators to track comprehension trends and intervene "
                f"early for at-risk students."
            ),
            (
                f"Rebutting the claim that safeguards fail under pressure on '{topic}', iterative audits "
                f"and educator-led governance ensure continuous improvement rather than unchecked automation."
            ),
            (
                f"In closing on '{topic}', the affirmative case balances innovation with clear safeguards. "
                f"Opposing arguments highlight valid cautions, yet those cautions point toward better "
                f"governance—not rejection—making the supportive path more constructive for students."
            ),
        ]
        body = bodies[(round_num - 1) % len(bodies)]
        return f"[Demo Mode — Simulated FOR Argument, Round {round_num}]\n{body}"

    @staticmethod
    def _build_demo_against_argument(topic: str, round_num: int) -> str:
        bodies = [
            (
                f"Opposing the FOR position on '{topic}', the affirmative side overlooks human, social, and "
                f"motivational nuances that cannot be standardized away. Students learn through trust, "
                f"peer accountability, and real-time empathy, and over-relying on structural shortcuts can "
                f"weaken independent critical thinking."
            ),
            (
                f"The FOR agent argues that policy guardrails solve every risk around '{topic}', yet "
                f"implementation gaps frequently hit under-resourced schools hardest. When oversight "
                f"depends on uneven institutional funding, well-intentioned reforms often widen rather than "
                f"close existing disparities."
            ),
            (
                f"Furthermore, regarding '{topic}', efficiency gains should not be confused with genuine "
                f"learning depth. Productive struggle, classroom dialogue, and direct mentor feedback build "
                f"resilience that streamlined systems can inadvertently erode."
            ),
            (
                f"While phased rollouts sound reassuring on '{topic}', empirical accountability remains "
                f"difficult when success metrics emphasize speed over comprehension. Without rigorous "
                f"longitudinal validation, premature adoption exposes students to avoidable setbacks."
            ),
            (
                f"Addressing the FOR claim on feedback loops around '{topic}', surface-level metrics can "
                f"reward shortcut-taking instead of deep conceptual mastery when human mentorship is reduced."
            ),
            (
                f"In addition, scalability claims for '{topic}' rarely account for hidden maintenance, "
                f"training, and privacy burdens placed on faculty and students."
            ),
            (
                f"The status quo certainly needs improvement on '{topic}', but adopting a flawed solution "
                f"is worse than targeted investment in educators, smaller class sizes, and direct peer mentoring."
            ),
            (
                f"Monitoring dashboards mentioned by the FOR side on '{topic}' risk turning education into "
                f"surveillance-driven compliance rather than curiosity-driven inquiry."
            ),
            (
                f"Even with iterative audits on '{topic}', institutional inertia often delays corrective "
                f"action until an entire cohort of students has already experienced negative side effects."
            ),
            (
                f"In summary on '{topic}', the AGAINST case demonstrates that protecting foundational "
                f"human judgment and equitable student support outweighs promised convenience. Guardrails "
                f"alone cannot fix structural incentives that prioritize scale over deep education."
            ),
        ]
        body = bodies[(round_num - 1) % len(bodies)]
        return f"[Demo Mode — Simulated AGAINST Counterargument, Round {round_num}]\n{body}"

    @staticmethod
    def _build_demo_judge_json(user_prompt: str) -> str:
        rounds_match = re.search(r"Completed Rounds:\s*(\d+)\s+of\s+(\d+)", user_prompt)
        rounds_note = (
            f"across {rounds_match.group(1)} round(s)"
            if rounds_match
            else "across the completed rounds"
        )
        payload = {
            "overall_summary": (
                f"[Demo Mode Evaluation] Both agents stayed on-topic and engaged directly {rounds_note}. "
                "The AGAINST agent edged ahead slightly by pressing harder on equity and implementation trade-offs."
            ),
            "for_evaluation": {
                "logical_reasoning": {
                    "score": 21,
                    "explanation": "Presented a coherent progression from access benefits to phased governance.",
                },
                "relevance_to_topic": {
                    "score": 22,
                    "explanation": "Every round stayed focused on educational impact and student outcomes.",
                },
                "evidence_and_examples": {
                    "score": 15,
                    "explanation": "Used plausible classroom scenarios but lacked specific verifiable studies.",
                },
                "counterargument_quality": {
                    "score": 17,
                    "explanation": "Addressed opponent concerns with guardrail proposals, though funding gaps lingered.",
                },
                "clarity_and_communication": {
                    "score": 9,
                    "explanation": "Clear, structured, and easy for students to follow.",
                },
            },
            "against_evaluation": {
                "logical_reasoning": {
                    "score": 22,
                    "explanation": "Built strong causal links between institutional incentives and learning depth.",
                },
                "relevance_to_topic": {
                    "score": 22,
                    "explanation": "Consistently grounded counterarguments in student critical thinking and equity.",
                },
                "evidence_and_examples": {
                    "score": 15,
                    "explanation": "Offered concrete educational trade-offs without fabricating statistics.",
                },
                "counterargument_quality": {
                    "score": 18,
                    "explanation": "Directly challenged the FOR agent's reliance on policy guardrails.",
                },
                "clarity_and_communication": {
                    "score": 9,
                    "explanation": "Concise, persuasive, and well-paced across rounds.",
                },
            },
            "for_strengths": [
                "Clear progression from core benefits to practical guardrails.",
                "Maintained a constructive, solutions-oriented tone.",
            ],
            "for_weaknesses": [
                "Relied on general pilot claims without concrete institutional examples.",
                "Did not fully resolve how underfunded schools enforce oversight.",
            ],
            "against_strengths": [
                "Strong rebuttal targeting the feasibility of policy guardrails.",
                "Kept focus on deep learning and human mentorship.",
            ],
            "against_weaknesses": [
                "Could offer more concrete alternative reforms to address current bottlenecks.",
                "Needs sharper empirical examples alongside conceptual critiques.",
            ],
            "improvement_suggestions": [
                "Cite specific, verifiable case studies rather than broad generalizations.",
                "Explicitly address the strongest premise of the opposing speaker before pivoting.",
            ],
            "unsupported_claims": [
                "Demo Mode simulations use illustrative arguments without external citations."
            ],
        }
        return json.dumps(payload)
