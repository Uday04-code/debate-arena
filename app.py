"""Streamlit UI for Debate Arena — Premium Dark AI Competition Platform."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import streamlit as st

from debate_graph import stream_debate
from llm_client import LLMClientError, get_configured_model, has_valid_api_key
from scoring import RUBRIC_CATEGORIES, JudgeOutputError
from state import (
    MAX_ROUNDS,
    MIN_ROUNDS,
    SAMPLE_TOPICS,
    DebateState,
    DebateValidationError,
    validate_debate_inputs,
)

st.set_page_config(
    page_title="OMEGA DEBATE ARENA",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SAAS_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-main: #09090b;
        --bg-card: rgba(24, 24, 27, 0.78);
        --bg-elevated: rgba(39, 39, 42, 0.55);
        --border-subtle: rgba(255, 255, 255, 0.09);
        --text-primary: #fafafa;
        --text-secondary: #a1a1aa;
        --violet: #8b5cf6;
        --cyan: #06b6d4;
        --emerald: #10b981;
        --coral: #f43f5e;
        --gold: #f59e0b;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: var(--bg-main) !important;
        color: var(--text-primary) !important;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 10%, rgba(139, 92, 246, 0.14), transparent 36%),
            radial-gradient(circle at 88% 15%, rgba(6, 182, 212, 0.12), transparent 35%),
            #09090b !important;
    }

    /* Hide default Streamlit chrome for SaaS feel */
    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 3rem !important;
        max-width: 1240px !important;
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes vsPulse {
        0%, 100% {
            box-shadow: 0 0 22px rgba(139, 92, 246, 0.45), 0 0 44px rgba(6, 182, 212, 0.25);
            transform: scale(1);
        }
        50% {
            box-shadow: 0 0 34px rgba(139, 92, 246, 0.75), 0 0 64px rgba(6, 182, 212, 0.4);
            transform: scale(1.04);
        }
    }

    @keyframes typingDots {
        0%, 20% { opacity: 0.2; }
        50% { opacity: 1; }
        100% { opacity: 0.2; }
    }

    @keyframes barGrow {
        from { width: 0%; }
    }

    .fade-in {
        animation: fadeSlideUp 0.42s ease-out both;
    }

    /* Top Brand Bar */
    .brand-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.65rem 1.1rem;
        background: rgba(24, 24, 27, 0.72);
        backdrop-filter: blur(14px);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .brand-logo {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-weight: 800;
        font-size: 1.05rem;
        letter-spacing: 0.08em;
        color: #ffffff;
    }
    .brand-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: linear-gradient(135deg, #8b5cf6, #06b6d4);
        box-shadow: 0 0 12px #8b5cf6;
    }
    .brand-tag {
        font-size: 0.75rem;
        color: #a1a1aa;
        font-weight: 500;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        border: 1px solid var(--border-subtle);
        background: rgba(255, 255, 255, 0.03);
    }

    /* Hero Section */
    .hero-panel {
        position: relative;
        overflow: hidden;
        padding: 3rem 2.2rem;
        border-radius: 22px;
        background:
            radial-gradient(circle at 20% 20%, rgba(139, 92, 246, 0.24), transparent 45%),
            radial-gradient(circle at 80% 75%, rgba(6, 182, 212, 0.18), transparent 45%),
            rgba(24, 24, 27, 0.85);
        border: 1px solid rgba(139, 92, 246, 0.32);
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    }
    .hero-kicker {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #c4b5fd;
        background: rgba(139, 92, 246, 0.15);
        border: 1px solid rgba(139, 92, 246, 0.35);
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 1.1rem;
    }
    .hero-headline {
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.12;
        margin: 0 0 0.85rem 0;
        background: linear-gradient(135deg, #ffffff 25%, #c4b5fd 65%, #67e8f9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #a1a1aa;
        max-width: 650px;
        margin: 0 auto 2rem auto;
        line-height: 1.6;
    }

    /* Glowing VS Showcase */
    .vs-showcase {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 1.4rem;
        flex-wrap: wrap;
        margin: 1.25rem auto 0.5rem auto;
    }
    .vs-fighter {
        padding: 0.85rem 1.35rem;
        border-radius: 14px;
        min-width: 175px;
        backdrop-filter: blur(10px);
    }
    .vs-fighter-for {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6ee7b7;
    }
    .vs-fighter-against {
        background: rgba(244, 63, 94, 0.12);
        border: 1px solid rgba(244, 63, 94, 0.4);
        color: #fda4af;
    }
    .vs-orb {
        width: 64px;
        height: 64px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.2rem;
        letter-spacing: 0.08em;
        color: #ffffff;
        background: linear-gradient(135deg, #8b5cf6, #06b6d4);
        animation: vsPulse 2.6s ease-in-out infinite;
    }

    /* Glass Cards */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.45);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }
    .agent-title {
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .agent-desc {
        font-size: 0.88rem;
        color: #a1a1aa;
        line-height: 1.5;
        margin: 0;
    }

    /* Arena Top Bar */
    .arena-topbar {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1rem 1.3rem;
        margin-bottom: 1.1rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
    }
    .arena-topic {
        font-size: 1.12rem;
        font-weight: 700;
        color: #fafafa;
        margin: 0;
    }
    .arena-meta {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        flex-wrap: wrap;
    }
    .pill {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        border: 1px solid var(--border-subtle);
        background: rgba(255, 255, 255, 0.04);
        color: #e4e4e7;
    }
    .pill-live {
        border-color: rgba(6, 182, 212, 0.5);
        background: rgba(6, 182, 212, 0.14);
        color: #67e8f9;
    }
    .pill-done {
        border-color: rgba(16, 185, 129, 0.45);
        background: rgba(16, 185, 129, 0.14);
        color: #6ee7b7;
    }

    /* Opponent Panels */
    .opponent-panel {
        border-radius: 18px;
        padding: 1.3rem;
        min-height: 290px;
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .panel-for {
        border-top: 3px solid var(--emerald);
        box-shadow: 0 10px 30px rgba(16, 185, 129, 0.08);
    }
    .panel-against {
        border-top: 3px solid var(--coral);
        box-shadow: 0 10px 30px rgba(244, 63, 94, 0.08);
    }
    .panel-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.9rem;
        padding-bottom: 0.7rem;
        border-bottom: 1px solid var(--border-subtle);
    }
    .avatar-row {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .avatar-badge {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        font-weight: 700;
    }
    .avatar-for {
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34d399;
    }
    .avatar-against {
        background: rgba(244, 63, 94, 0.18);
        border: 1px solid rgba(244, 63, 94, 0.45);
        color: #fb7185;
    }
    .status-speaking {
        font-size: 0.75rem;
        font-weight: 600;
        color: #67e8f9;
    }
    .status-finished {
        font-size: 0.75rem;
        font-weight: 600;
        color: #a1a1aa;
    }
    .speech-text {
        font-size: 0.96rem;
        line-height: 1.65;
        color: #e4e4e7;
        white-space: pre-wrap;
    }
    .typing-dot {
        display: inline-block;
        animation: typingDots 1.2s infinite;
    }
    .vs-center-col {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 270px;
        gap: 0.6rem;
    }
    .vs-divider-line {
        width: 1px;
        height: 70px;
        background: linear-gradient(to bottom, transparent, rgba(139, 92, 246, 0.6), transparent);
    }

    /* Judge Results */
    .verdict-hero {
        border-radius: 20px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.25rem;
        text-align: center;
        background:
            radial-gradient(circle at 50% 0%, rgba(139, 92, 246, 0.25), transparent 65%),
            rgba(24, 24, 27, 0.9);
        border: 1px solid rgba(245, 158, 11, 0.4);
        animation: fadeSlideUp 0.5s ease-out both;
    }
    .verdict-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #fbbf24;
        margin-bottom: 0.4rem;
    }
    .verdict-title {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0 0 0.5rem 0;
        color: #ffffff;
    }
    .score-track {
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        overflow: hidden;
        margin: 0.35rem 0 0.5rem 0;
    }
    .score-fill-for {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #059669, #34d399);
        animation: barGrow 0.8s ease-out both;
    }
    .score-fill-against {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #e11d48, #fb7185);
        animation: barGrow 0.8s ease-out both;
    }

    /* Responsive stacking on tablet/mobile */
    @media (max-width: 900px) {
        .vs-center-col {
            min-height: 72px;
            flex-direction: row;
        }
        .vs-divider-line {
            width: 50px;
            height: 1px;
            background: linear-gradient(to right, transparent, rgba(139, 92, 246, 0.6), transparent);
        }
    }
</style>
"""


def init_session_state() -> None:
    """Initialize Streamlit session state keys safely."""
    api_ready = has_valid_api_key()
    defaults: dict[str, Any] = {
        "current_page": "landing",
        "topic_input": SAMPLE_TOPICS[0],
        "max_rounds": 3,
        "demo_mode": not api_ready,
        "demo_auto_selected": not api_ready,
        "is_running": False,
        "debate_state": None,
        "debate_used_demo": False,
        "selected_round_view": 1,
        "last_error": None,
        "debate_history_archive": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if api_ready and st.session_state.demo_auto_selected and st.session_state.demo_mode:
        st.session_state.demo_mode = False
        st.session_state.demo_auto_selected = False


def navigate(page: str) -> None:
    """Switch active page cleanly."""
    st.session_state.current_page = page


def reset_debate() -> None:
    """Clear active debate state while preserving setup preferences and archive."""
    st.session_state.debate_state = None
    st.session_state.last_error = None
    st.session_state.is_running = False
    st.session_state.debate_used_demo = False
    st.session_state.selected_round_view = 1


def archive_completed_debate(state: DebateState, *, used_demo: bool) -> None:
    """Save finished debate into in-memory session history (no database)."""
    scores = state.get("scores") or {}
    if not scores:
        return
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "topic": state["topic"],
        "rounds": state["max_rounds"],
        "winner": state.get("winner", ""),
        "for_score": scores["FOR"]["total"],
        "against_score": scores["AGAINST"]["total"],
        "used_demo": used_demo,
        "state": state,
    }
    archive: list[dict[str, Any]] = st.session_state.debate_history_archive
    if not archive or archive[0]["state"] is not state:
        archive.insert(0, entry)


def render_top_nav() -> None:
    """Render minimal Linear-style top navigation bar for the 4 core screens."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)
    mode_tag = "Demo Mode" if st.session_state.demo_mode else f"Live Gemini · {get_configured_model()}"
    st.markdown(
        f"""
        <div class="brand-bar">
            <div class="brand-logo"><span class="brand-dot"></span>OMEGA DEBATE ARENA</div>
            <div class="brand-tag">{html.escape(mode_tag)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pages = [
        ("landing", "🏠 HOME"),
        ("setup", "⚙️ Debate Setup"),
        ("arena", "⚔️ Live Debate"),
        ("results", "🏆 Judge Results"),
    ]
    cols = st.columns(len(pages))
    for idx, (page_key, label) in enumerate(pages):
        is_active = st.session_state.current_page == page_key
        with cols[idx]:
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                disabled=st.session_state.is_running and page_key != "arena",
            ):
                navigate(page_key)
                st.rerun()


def render_landing_page() -> None:
    """SCREEN 1 — Landing page with OMEGA DEBATE ARENA branding and glowing VS visual."""
    st.markdown(
        """
        <div class="hero-panel fade-in">
            <div class="hero-kicker">OMEGA DEBATE ARENA</div>
            <h1 class="hero-headline">Where Intelligence Meets Opposition.</h1>
            <p class="hero-sub">
                A multi-agent AI debate arena powered by LangGraph and Gemini.
            </p>
            <div class="vs-showcase">
                <div class="vs-fighter vs-fighter-for">
                    <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.1em;">Affirmative</div>
                    <div style="font-size:1.05rem;font-weight:700;"> FOR AGENT</div>
                </div>
                <div class="vs-orb">VS</div>
                <div class="vs-fighter vs-fighter-against">
                    <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.1em;">Opposition</div>
                    <div style="font-size:1.05rem;font-weight:700;"> AGAINST AGENT</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, cta_col, _ = st.columns([1.4, 1.2, 1.4])
    with cta_col:
        if st.button("⚡ Start Debate", type="primary", use_container_width=True):
            navigate("setup")
            st.rerun()

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="glass-card fade-in" style="border-top:2px solid #10b981;">
                <div class="agent-title" style="color:#34d399;">🟢 FOR Agent</div>
                <p class="agent-desc">Defends the proposition with structured logic, real-world examples, and direct rebuttals.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="glass-card fade-in" style="border-top:2px solid #f43f5e;">
                <div class="agent-title" style="color:#fb7185;">🔴 AGAINST Agent</div>
                <p class="agent-desc">Challenges assumptions, exposes trade-offs, and delivers focused counterarguments each round.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="glass-card fade-in" style="border-top:2px solid #f59e0b;">
                <div class="agent-title" style="color:#fbbf24;">⚖️ Judge Agent</div>
                <p class="agent-desc">Evaluates the full transcript on a 100-point rubric and crowns the winner or declares a tie.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_setup_page() -> None:
    """PAGE 2 — Interactive debate setup screen."""
    st.markdown("### Configure Your Debate")

    st.markdown("**Quick Topic Picks**")
    topic_cols = st.columns(len(SAMPLE_TOPICS))
    for idx, sample in enumerate(SAMPLE_TOPICS):
        with topic_cols[idx]:
            if st.button(
                sample,
                key=f"setup_sample_{idx}",
                use_container_width=True,
                disabled=st.session_state.is_running,
            ):
                st.session_state.topic_input = sample
                st.session_state.last_error = None

    col_left, col_right = st.columns([2.2, 1])
    with col_left:
        st.text_input(
            "Debate Topic",
            key="topic_input",
            placeholder="Enter a debatable question or proposition...",
            disabled=st.session_state.is_running,
        )
        st.slider(
            "Number of Rounds",
            min_value=MIN_ROUNDS,
            max_value=MAX_ROUNDS,
            key="max_rounds",
            disabled=st.session_state.is_running,
            help=f"Select between {MIN_ROUNDS} and {MAX_ROUNDS} rounds.",
        )

        api_ready = has_valid_api_key()
        demo_checked = st.checkbox(
            "Use Demo Mode (Offline Simulation — does not call Gemini API)",
            key="demo_mode",
            disabled=st.session_state.is_running,
        )
        if not demo_checked:
            st.session_state.demo_auto_selected = False
        if not api_ready and not st.session_state.demo_mode:
            st.warning("No `GEMINI_API_KEY` found in `debate-arena/.env`. Add your key or enable Demo Mode.")
        elif st.session_state.demo_mode:
            st.info("Demo Mode active: simulated responses will be clearly labelled.")
        else:
            st.success(f"Live Gemini API ready (`{get_configured_model()}`).")

    with col_right:
        topic_preview = html.escape(st.session_state.topic_input or "No topic entered")
        mode_label = "Demo Simulation" if st.session_state.demo_mode else "Live Gemini AI"
        st.markdown(
            f"""
            <div class="glass-card">
                <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.1em;color:#a1a1aa;margin-bottom:0.5rem;">
                    Match Configuration
                </div>
                <div style="font-size:0.95rem;font-weight:600;color:#fafafa;margin-bottom:0.85rem;">
                    "{topic_preview}"
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.85rem;color:#a1a1aa;margin-bottom:0.35rem;">
                    <span>Rounds</span><strong style="color:#fafafa;">{st.session_state.max_rounds}</strong>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.85rem;color:#a1a1aa;">
                    <span>Engine</span><strong style="color:#c4b5fd;">{mode_label}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🚀 Start Debate", type="primary", use_container_width=True, disabled=st.session_state.is_running):
            try:
                validate_debate_inputs(st.session_state.topic_input, st.session_state.max_rounds)
                st.session_state.last_error = None
                st.session_state.debate_state = None
                st.session_state.is_running = True
                navigate("arena")
                st.rerun()
            except DebateValidationError as exc:
                st.session_state.last_error = str(exc)

    if st.session_state.last_error:
        st.error(st.session_state.last_error)


def _group_rounds(state: DebateState) -> dict[int, dict[str, str]]:
    """Group chronological debate_history by round number."""
    grouped: dict[int, dict[str, str]] = {r: {} for r in range(1, state["max_rounds"] + 1)}
    for entry in state["debate_history"]:
        grouped.setdefault(entry["round"], {})[entry["speaker"]] = entry["argument"]
    return grouped


def _render_arena_view(
    state: DebateState,
    *,
    used_demo: bool,
    active_speaker: str | None = None,
    is_live: bool = False,
) -> None:
    """Render PAGE 3 competition VS layout for a given state."""
    max_rounds = state["max_rounds"]
    current_round = max(state["current_round"], 1) if state["debate_history"] or is_live else 1
    rounds_map = _group_rounds(state)

    if is_live:
        view_round = current_round
    else:
        view_round = min(max(st.session_state.selected_round_view, 1), max_rounds)

    round_data = rounds_map.get(view_round, {})
    for_text = round_data.get("FOR")
    against_text = round_data.get("AGAINST")

    status_pill = (
        '<span class="pill pill-live">● LIVE DEBATE</span>'
        if is_live
        else '<span class="pill pill-done">✓ COMPLETED</span>'
    )
    mode_pill = (
        '<span class="pill">Demo Mode</span>'
        if used_demo
        else '<span class="pill">Live Gemini</span>'
    )

    st.markdown(
        f"""
        <div class="arena-topbar fade-in">
            <div>
                <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;color:#a1a1aa;">Debate Topic</div>
                <p class="arena-topic">{html.escape(state['topic'])}</p>
            </div>
            <div class="arena-meta">
                {status_pill}
                {mode_pill}
                <span class="pill">Round {state['current_round']} / {max_rounds}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    progress_val = min(state["current_round"] / max_rounds, 1.0) if max_rounds else 0.0
    st.progress(progress_val, text=f"Round Progress: {state['current_round']} of {max_rounds}")

    col_for, col_vs, col_against = st.columns([5, 1.2, 5])

    with col_for:
        if active_speaker == "FOR":
            for_status = '<span class="status-speaking">Generating<span class="typing-dot">...</span></span>'
            for_body = "<em>FOR Agent is formulating an argument...</em>"
        elif for_text:
            for_status = '<span class="status-finished">✓ Finished speaking</span>'
            for_body = html.escape(for_text)
        else:
            for_status = '<span class="status-finished">Waiting</span>'
            for_body = "<em>Awaiting Round start...</em>"

        st.markdown(
            f"""
            <div class="opponent-panel panel-for fade-in">
                <div>
                    <div class="panel-head">
                        <div class="avatar-row">
                            <div class="avatar-badge avatar-for">🟢</div>
                            <div>
                                <div style="font-weight:700;color:#fafafa;">FOR AGENT</div>
                                <div style="font-size:0.75rem;color:#34d399;">Supporting Position · Round {view_round}</div>
                            </div>
                        </div>
                        {for_status}
                    </div>
                    <div class="speech-text">{for_body}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_vs:
        st.markdown(
            """
            <div class="vs-center-col">
                <div class="vs-divider-line"></div>
                <div class="vs-orb" style="width:52px;height:52px;font-size:1rem;">VS</div>
                <div class="vs-divider-line"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_against:
        if active_speaker == "AGAINST":
            ag_status = '<span class="status-speaking">Generating<span class="typing-dot">...</span></span>'
            ag_body = "<em>AGAINST Agent is formulating a counterargument...</em>"
        elif against_text:
            ag_status = '<span class="status-finished">✓ Finished speaking</span>'
            ag_body = html.escape(against_text)
        else:
            ag_status = '<span class="status-finished">Waiting</span>'
            ag_body = "<em>Awaiting FOR Agent speech...</em>"

        st.markdown(
            f"""
            <div class="opponent-panel panel-against fade-in">
                <div>
                    <div class="panel-head">
                        <div class="avatar-row">
                            <div class="avatar-badge avatar-against">🔴</div>
                            <div>
                                <div style="font-weight:700;color:#fafafa;">AGAINST AGENT</div>
                                <div style="font-size:0.75rem;color:#fb7185;">Opposing Position · Round {view_round}</div>
                            </div>
                        </div>
                        {ag_status}
                    </div>
                    <div class="speech-text">{ag_body}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _run_live_debate_in_arena() -> None:
    """Execute LangGraph debate workflow live inside Page 3."""
    topic = st.session_state.topic_input
    max_rounds = st.session_state.max_rounds
    demo_mode = st.session_state.demo_mode

    st.session_state.debate_used_demo = demo_mode
    arena_slot = st.empty()

    initial_preview: DebateState = {
        "topic": topic,
        "max_rounds": max_rounds,
        "current_round": 0,
        "for_arguments": [],
        "against_arguments": [],
        "debate_history": [],
        "scores": {},
        "judge_report": {},
        "winner": "",
    }
    with arena_slot.container():
        _render_arena_view(initial_preview, used_demo=demo_mode, active_speaker="FOR", is_live=True)

    try:
        latest_state: DebateState | None = None
        for node_name, current_state in stream_debate(
            topic=topic,
            max_rounds=max_rounds,
            demo_mode=demo_mode,
        ):
            latest_state = current_state
            st.session_state.debate_state = current_state
            st.session_state.selected_round_view = max(current_state["current_round"], 1)

            next_speaker: str | None = None
            if node_name == "for_agent":
                next_speaker = "AGAINST"
            elif node_name == "round_check" and current_state["current_round"] < max_rounds:
                next_speaker = "FOR"

            with arena_slot.container():
                _render_arena_view(
                    current_state,
                    used_demo=demo_mode,
                    active_speaker=next_speaker,
                    is_live=(node_name != "judge_agent"),
                )

        if latest_state is not None:
            st.session_state.debate_state = latest_state
            archive_completed_debate(latest_state, used_demo=demo_mode)
    except (DebateValidationError, LLMClientError, JudgeOutputError) as exc:
        st.session_state.last_error = str(exc)
    except Exception:
        st.session_state.last_error = "An unexpected error occurred while running the debate."
    finally:
        st.session_state.is_running = False
        arena_slot.empty()


def render_arena_page() -> None:
    """PAGE 3 — Live Debate Arena."""
    if st.session_state.is_running:
        _run_live_debate_in_arena()
        if st.session_state.last_error:
            st.error(st.session_state.last_error)
            if st.button("← Back to Setup"):
                navigate("setup")
                st.rerun()
            return
        st.rerun()

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    state: DebateState | None = st.session_state.debate_state
    if state is None:
        st.info("No active debate yet. Configure a topic and rounds in Setup to begin.")
        if st.button("⚙️ Go to Debate Setup", type="primary"):
            navigate("setup")
            st.rerun()
        return

    _render_arena_view(state, used_demo=st.session_state.debate_used_demo, is_live=False)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    nav_c1, nav_c2, nav_c3 = st.columns([2, 1.2, 1.2])
    with nav_c1:
        if state["max_rounds"] > 1:
            st.radio(
                "Inspect Round",
                options=list(range(1, state["max_rounds"] + 1)),
                format_func=lambda r: f"Round {r}",
                horizontal=True,
                key="selected_round_view",
            )
    with nav_c2:
        if state.get("scores") and st.button("🏆 View Judge Verdict", type="primary", use_container_width=True):
            navigate("results")
            st.rerun()
    with nav_c3:
        if st.button("🔄 New Debate", use_container_width=True):
            reset_debate()
            navigate("setup")
            st.rerun()

    with st.expander("📜 Full Chronological Debate Transcript", expanded=False):
        for entry in state["debate_history"]:
            badge = "🟢 FOR" if entry["speaker"] == "FOR" else "🔴 AGAINST"
            st.markdown(f"**Round {entry['round']} · {badge}**")
            st.write(entry["argument"])
            st.divider()


def render_results_page() -> None:
    """PAGE 4 — Dramatic Judge Results & 100-Point Rubric Breakdown."""
    state: DebateState | None = st.session_state.debate_state
    if state is None or not state.get("scores"):
        st.info("Complete a debate first to view the Judge's evaluation.")
        if st.button("⚙️ Go to Debate Setup", type="primary"):
            navigate("setup")
            st.rerun()
        return

    scores = state["scores"]
    report = state["judge_report"]
    winner = state["winner"]
    for_total = scores["FOR"]["total"]
    against_total = scores["AGAINST"]["total"]
    max_total = scores["max_total"]

    if winner == "FOR":
        winner_headline = f"🏆 FOR AGENT WINS · {for_total} vs {against_total}"
    elif winner == "AGAINST":
        winner_headline = f"🏆 AGAINST AGENT WINS · {against_total} vs {for_total}"
    else:
        winner_headline = f"🤝 DRAW / TIE · {for_total} vs {against_total}"

    st.markdown(
        f"""
        <div class="verdict-hero">
            <div class="verdict-kicker">⚖️ Official Judge Verdict · {html.escape(state['topic'])}</div>
            <h2 class="verdict-title">{winner_headline}</h2>
            <p style="color:#d4d4d8;max-width:760px;margin:0 auto;">{html.escape(report['overall_summary'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2 = st.columns(2)
    with s1:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top:3px solid #10b981;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="color:#34d399;">🟢 FOR AGENT</strong>
                    <span style="font-size:1.35rem;font-weight:800;">{for_total} / {max_total}</span>
                </div>
                <div class="score-track"><div class="score-fill-for" style="width:{(for_total / max_total) * 100:.1f}%;"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="glass-card" style="border-top:3px solid #f43f5e;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="color:#fb7185;">🔴 AGAINST AGENT</strong>
                    <span style="font-size:1.35rem;font-weight:800;">{against_total} / {max_total}</span>
                </div>
                <div class="score-track"><div class="score-fill-against" style="width:{(against_total / max_total) * 100:.1f}%;"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Category-Wise Rubric Breakdown")
    for key, label, weight in RUBRIC_CATEGORIES:
        for_cat = scores["FOR"]["categories"][key]
        ag_cat = scores["AGAINST"]["categories"][key]
        with st.container(border=True):
            st.markdown(f"**{label}** *(Max {weight} pts)*")
            c_for, c_ag = st.columns(2)
            with c_for:
                st.markdown(
                    f"🟢 **FOR: {for_cat['score']}/{weight}**"
                    f"<div class='score-track'><div class='score-fill-for' style='width:{(for_cat['score']/weight)*100:.1f}%;'></div></div>",
                    unsafe_allow_html=True,
                )
                st.caption(for_cat["explanation"])
            with c_ag:
                st.markdown(
                    f"🔴 **AGAINST: {ag_cat['score']}/{weight}**"
                    f"<div class='score-track'><div class='score-fill-against' style='width:{(ag_cat['score']/weight)*100:.1f}%;'></div></div>",
                    unsafe_allow_html=True,
                )
                st.caption(ag_cat["explanation"])

    fb1, fb2 = st.columns(2)
    with fb1:
        with st.container(border=True):
            st.markdown("#### 🟢 FOR Strengths & Weaknesses")
            for s in report["for_strengths"]:
                st.markdown(f"- ✅ {s}")
            for w in report["for_weaknesses"]:
                st.markdown(f"- ⚠️ {w}")
    with fb2:
        with st.container(border=True):
            st.markdown("#### 🔴 AGAINST Strengths & Weaknesses")
            for s in report["against_strengths"]:
                st.markdown(f"- ✅ {s}")
            for w in report["against_weaknesses"]:
                st.markdown(f"- ⚠️ {w}")

    with st.container(border=True):
        st.markdown("#### 🎓 Coaching Suggestions")
        for tip in report["improvement_suggestions"]:
            st.markdown(f"- {tip}")

    if report.get("unsupported_claims"):
        st.warning(
            "**Unsupported Claims Noted by Judge:**\n"
            + "\n".join(f"- {c}" for c in report["unsupported_claims"])
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    _, new_col, _ = st.columns([1.4, 1.2, 1.4])
    with new_col:
        if st.button("🔄 New Debate", type="primary", use_container_width=True):
            reset_debate()
            navigate("setup")
            st.rerun()


def main() -> None:
    """Main 4-screen OMEGA DEBATE ARENA application."""
    init_session_state()
    render_top_nav()

    page = st.session_state.current_page
    if page == "landing":
        render_landing_page()
    elif page == "setup":
        render_setup_page()
    elif page == "arena":
        render_arena_page()
    elif page == "results":
        render_results_page()
    else:
        render_landing_page()


if __name__ == "__main__":
    main()
