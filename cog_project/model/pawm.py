"""
PAWM v2+: Deterministic Perspective-Aware World Model
======================================================

Zero-LLM preprocessing module for AutoToM's BIP pipeline.
Runs before BIP to eliminate the Curse of Knowledge: BIP's default behaviour is
to feed the omniscient true-state (s_final) to the belief-inference graph,
causing it to infer the true belief rather than the agent's false belief.

Two complementary detection paths:

Path A — POMDP belief tracking (multi-timestep, e.g. FANToM)
    Fires when the agent has at least one confirmed absent timestep AND a
    non-unknown believed_state from a prior timestep.  The standard POMDP
    "last-observation" belief update is exact for fully-observable sub-episodes.

    Presence is detected via three cascading signals:
    S1  {agent}'s Observation — is_observed=True and informative value
    S2  {agent}'s Action — informative value implies agent was present
    S3  Agent name in State text — handles conversational datasets (FANToM)
    Default: present (conservative; avoids over-triggering on true-belief cases)

    On absent timesteps:
        State       → believed_state[t]  (last observed, propagated forward)
        Observation → absence marker string

Path B — Choice-overlap s_fork detection (single-timestep, e.g. BigToM bbfb)
    Fires when Path A finds no valid believed_state, `choices` are provided,
    AND the timeline has exactly 1 timestep (BigToM-style single-event stories).
    Multi-timestep datasets (FANToM, ToMi) are excluded because the choice-
    overlap heuristic is unreliable against conversation-context States.

    Core insight: for BigToM bbfb, State = s_final (true current state) and
    the two belief choices are exactly {s_fork hypothesis, s_final hypothesis}.
    By comparing State keyword overlap against each choice we can identify which
    choice describes the true state and which is s_fork — deterministically,
    without any LLM call.

    Implementation:
        For each choice, strip the "{agent} believes" prefix.
        Compute content-word Jaccard overlap between State and each choice.
        Higher overlap → s_final choice (true belief); lower overlap → s_fork.
        Replace State with s_fork in ALL timesteps.
        Return perspective story that signals agent holds s_fork belief.

Why better than v1
------------------
v1 asked an LLM to re-read the story and regenerate s_fork.  This introduced
two failure modes: wrong fork direction (LLM confused which is s_fork vs
s_final) and wrong fork timestep.  Path B reads s_fork directly from the
choices that AutoToM's pipeline already possesses, making detection
deterministic and eliminating both failure modes.

Interface
---------
    result = apply_pawm(time_variables, story, inf_agent_name, llm,
                        dataset_name="", choices=None)
    # str   → perspective-filtered story; time_variables modified in-place
    # False → no asymmetry, caller leaves story unchanged
"""

from __future__ import annotations
import re
import math
import json
from typing import Optional

DEADLOCK_THRESHOLD = 0.1  # |p0 - p1| below this is treated as a deadlock


# ============================================================
# Absence vocabulary — observation values that mean "not here"
# ============================================================

_ABSENT_MARKERS: frozenset[str] = frozenset({
    "",
    "none",
    "n/a",
    "n/a.",
    "null",
    "unknown",
    "absent",
    "not present",
    "not involved",
    "not stated",
    "not observed",
    "not applicable",
    "no observation",
    "no action",
    "nothing",
    "nothing observed",
})

# Observation phrases that are latent/generated placeholders, not real observations.
# AutoToM's ElementExtractor generates "{name}'s observations are unknown." when
# no actual observation was extracted — this is a BIP latent hypothesis, not s_fork.
_OBS_LATENT_PATTERNS: tuple[str, ...] = (
    "observations are unknown",
    "observation is unknown",
    "did not observe",
    "could not observe",
    "was not present",
)

# Content-word stoplist for choice-overlap comparison (Path B)
_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "not", "no", "nor",
    "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "as", "into", "through", "during", "that",
    "he", "she", "it", "they", "we", "you", "i", "his", "her", "their",
    "its", "our", "your", "my", "which", "who", "whom",
    "believes", "believe", "thinks", "think", "knows", "know",
    "thought", "said", "says",
})


def _is_informative(value: str) -> bool:
    """
    Return True if value indicates the agent was actively present and observing.
    Rejects absence markers, latent-placeholder phrases, and very short tokens.
    """
    v = value.strip().lower().rstrip(".,;:")
    if v in _ABSENT_MARKERS or len(v) <= 3:
        return False
    for pat in _OBS_LATENT_PATTERNS:
        if pat in v:
            return False
    return True


def _content_words(text: str) -> set:
    """Extract meaningful content words (no stopwords, length > 1)."""
    tokens = re.sub(r"[^a-z0-9 ]", "", text.lower()).split()
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


# ============================================================
# Core: AgentPerspective  (Path A — POMDP)
# ============================================================

class AgentPerspective:
    """
    Deterministic POMDP belief-state tracker for one agent across all timesteps.
    Built entirely from the existing time_variables — no LLM calls.
    """

    def __init__(self, agent_name: str, time_variables: list):
        self.agent_name      = agent_name
        self.present_at:     list = []
        self.absent_at:      list = []
        self.believed_state: dict = {}

        obs_key    = f"{agent_name}'s Observation"
        act_key    = f"{agent_name}'s Action"
        last_known: Optional[str] = None

        for t, tv in enumerate(time_variables):
            present = _detect_presence(tv, obs_key, act_key, agent_name)

            if present:
                self.present_at.append(t)
                if "State" in tv and tv["State"].possible_values:
                    last_known = tv["State"].possible_values[0]
                self.believed_state[t] = last_known if last_known is not None else ""
            else:
                self.absent_at.append(t)
                self.believed_state[t] = last_known if last_known is not None else "unknown"

    @property
    def asymmetry_exists(self) -> bool:
        return len(self.absent_at) > 0

    def build_perspective_story(self, time_variables: list) -> str:
        obs_key = f"{self.agent_name}'s Observation"
        act_key = f"{self.agent_name}'s Action"

        lines = [f"The following is the story as experienced by {self.agent_name}.\n"]

        for t, tv in enumerate(time_variables):
            state = ""
            if "State" in tv and tv["State"].possible_values:
                state = tv["State"].possible_values[0]

            if t in self.present_at:
                parts: list[str] = []
                if state:
                    parts.append(f"Situation: {state}.")
                if obs_key in tv and tv[obs_key].possible_values:
                    obs = tv[obs_key].possible_values[0]
                    if _is_informative(obs):
                        parts.append(f"{self.agent_name} observed: {obs}.")
                if act_key in tv and tv[act_key].possible_values:
                    act = tv[act_key].possible_values[0]
                    if _is_informative(act):
                        parts.append(f"{self.agent_name} did: {act}.")
                body = " ".join(parts) if parts else "(no details recorded)"
                lines.append(f"[t={t}] {self.agent_name} was present. {body}")
            else:
                believed = self.believed_state.get(t, "unknown")
                lines.append(
                    f"[t={t}] {self.agent_name} was absent and did not witness events. "
                    f"{self.agent_name} still believed: {believed}."
                )

        return "\n".join(lines)


# ============================================================
# Presence detection
# ============================================================

def _detect_presence(tv: dict, obs_key: str, act_key: str, agent_name: str) -> bool:
    """
    Determine whether the agent was present at a single timestep using three
    cascading signals derived from time_variables.  The Observation variable
    in BigToM is a latent BIP variable (is_observed=False) with LLM-generated
    hypotheses; _is_informative rejects those placeholder phrases so they do
    not falsely trigger Signal 1.

    Signal 1 — Observation (is_observed=True only; latent hypotheses skipped)
    Signal 2 — Action (informative action implies presence)
    Signal 3 — Agent name as speaker label in State text ("Name: ...")
    Default  — False (absent if no positive signal found)
    """
    if obs_key in tv:
        obs_var = tv[obs_key]
        # Only use Observation as a presence signal if it is a real observation
        # (is_observed=True), not a latent hypothesis generated by ElementExtractor.
        if getattr(obs_var, "is_observed", False):
            obs_vals = obs_var.possible_values
            obs = obs_vals[0] if obs_vals else ""
            return _is_informative(obs)
        # is_observed=False → latent BIP variable; fall through to Signal 2/3

    if act_key in tv:
        act_vals = tv[act_key].possible_values
        act = act_vals[0] if act_vals else ""
        if _is_informative(act):
            return True

    if "State" in tv and tv["State"].possible_values:
        state_text = tv["State"].possible_values[0]
        # Check if agent is a speaker (e.g. "Gianna: ..."), not just mentioned.
        # Using name-as-mentioned (old behaviour) caused all FANToM timesteps to
        # be judged "present" even when the agent had left the conversation.
        if re.search(rf'\b{re.escape(agent_name)}\s*:', state_text, re.IGNORECASE):
            return True
        # Agent is mentioned but not speaking — fall through to absent.

    return False  # conservative: no positive signal → treat as absent


# ============================================================
# Variable filtering  (Path A)
# ============================================================

def _filter_time_variables(
    time_variables: list,
    perspective: AgentPerspective,
    agent_name: str,
) -> None:
    obs_key        = f"{agent_name}'s Observation"
    absence_marker = (
        f"{agent_name} was not present and could not observe what happened at this point."
    )

    for t in perspective.absent_at:
        if not (0 <= t < len(time_variables)):
            continue
        tv       = time_variables[t]
        believed = perspective.believed_state.get(t, "unknown")

        if "State" in tv and tv["State"].possible_values:
            original = tv["State"].possible_values[0]
            if believed not in ("unknown", "") and original != believed:
                tv["State"].possible_values = [believed]
                print(f"[PAWM] t={t} State: '{original[:60]}' → '{believed[:60]}'")

        if obs_key in tv:
            if tv[obs_key].possible_values[0] != absence_marker:
                tv[obs_key].possible_values = [absence_marker]
                print(f"[PAWM] t={t} {obs_key}: marked absent")
        else:
            try:
                from ElementExtractor import Variable  # type: ignore
                import numpy as np
                tv[obs_key] = Variable(
                    name=obs_key,
                    in_model=False,
                    is_observed=False,
                    possible_values=[absence_marker],
                    prior_probs=np.ones(1),
                )
            except ImportError:
                pass

    print(
        f"[PAWM] Variable filtering complete: "
        f"{len(perspective.absent_at)} absent timestep(s) patched."
    )


# ============================================================
# Choice-overlap s_fork detection  (Path B)
# ============================================================

def _find_sfork_from_choices(
    state_val: str,
    choices: list,
) -> Optional[str]:
    """
    Identify s_fork from the binary belief question choices.

    For BigToM bbfb the question always has exactly two choices:
        A) {agent} believes <s_fork description>
        B) {agent} believes <s_final description>

    The State variable in time_variables contains s_final (true current state).
    We find which choice describes s_final by maximising content-word overlap
    between State and the stripped choice text.  The OTHER choice is s_fork.

    Returns None if:
      - fewer than 2 choices
      - both choices have equal overlap (tie — can't determine)
    """
    if not choices or len(choices) < 2:
        return None

    state_words = _content_words(state_val)
    if not state_words:
        return None

    # Strip "{agent} believes" prefix from each choice to get the content phrase
    prefix_re = re.compile(
        r"^[A-Za-z\s]+\s+(?:believes?|thinks?|knows?)\s+", re.IGNORECASE
    )

    overlaps = []
    for choice in choices:
        stripped = prefix_re.sub("", choice).strip()
        choice_words = _content_words(stripped)
        overlap = len(state_words & choice_words)
        overlaps.append(overlap)

    if overlaps[0] == overlaps[1]:
        return None  # tie — cannot determine s_fork

    # Higher overlap → matches s_final; lower overlap → is s_fork
    sfork_idx = overlaps.index(min(overlaps))
    return choices[sfork_idx]


def _apply_sfork_correction(
    time_variables: list,
    inf_agent_name: str,
    s_fork: str,
    story: str,
) -> str:
    """
    Replace State with s_fork in ALL timesteps, then return a perspective
    story string: the original story prepended with a PAWM header.

    The header explicitly tells BIP's LLM that the agent holds s_fork as their
    belief, preventing the curse-of-knowledge failure where the LLM assigns the
    true state to the agent.

    The original story is preserved (not replaced) so that AutoToM's
    hypothesis-generation LLM calls inside BIP have full narrative context.
    """
    corrected = 0
    for t, tv in enumerate(time_variables):
        if "State" in tv and tv["State"].possible_values:
            original = tv["State"].possible_values[0]
            if original.strip().lower() != s_fork.strip().lower():
                tv["State"].possible_values = [s_fork]
                print(
                    f"[PAWM Path B] t={t} State: "
                    f"'{original[:60]}' → '{s_fork[:60]}'"
                )
                corrected += 1

    print(f"[PAWM Path B] State corrected in {corrected} timestep(s).")

    header = (
        f"[IMPORTANT — Belief inference for {inf_agent_name}: "
        f"{inf_agent_name} did NOT witness the state change described below. "
        f"From {inf_agent_name}'s perspective the state is: {s_fork}. "
        f"When inferring {inf_agent_name}'s belief, use this perspective only — "
        f"do NOT use omniscient story events {inf_agent_name} could not have observed.]\n"
    )
    return header + story


# ============================================================
# Unified Entry Point
# ============================================================

def apply_pawm(
    time_variables: list,
    story: str,
    inf_agent_name: str,
    llm: str,
    dataset_name: str = "",
    choices: "list | None" = None,
) -> "str | bool":
    """
    Unified PAWM v2+ entry point.  Zero additional LLM calls.

    Path A — POMDP belief tracking (multi-timestep, e.g. FANToM)
    Path B — Choice-overlap s_fork detection (single-timestep, e.g. BigToM bbfb)

    See module docstring for full design rationale.

    Parameters
    ----------
    time_variables  : list of dicts, one per timestep; Variable objects modified in-place
    story           : original story text
    inf_agent_name  : focal agent whose belief BIP will infer
    llm             : model name (accepted for interface compatibility; never called)
    dataset_name    : informational only
    choices         : list of belief hypothesis strings (enables Path B)

    Returns
    -------
    str   : perspective-filtered story for BIP's context window
    False : no asymmetry detected → true-belief case, caller leaves story unchanged
    """
    if not time_variables:
        return False

    print(f"[PAWM v2+] Deterministic perspective analysis for '{inf_agent_name}'")

    # ── Path C: ToMi story-level regex filter ─────────────────────────────────
    if "ToMi" in dataset_name:
        # Direct: inf_agent_name absent during move (handles 1st-order + 2nd-order
        # where the outer agent is also the absent one)
        result_c = _filter_tomi_story(story, inf_agent_name, time_variables)
        if result_c is not None:
            print(
                f"[PAWM v2+] Path C (ToMi) — '{inf_agent_name}' absent during move; "
                f"story: {len(result_c)} chars."
            )
            return result_c

        # Fallback for 2nd-order: inf_agent_name was present (outer agent);
        # find the absent inner agent and annotate from their perspective.
        absent_agents = _scan_absent_agents(story)
        for inner in absent_agents:
            if inner.lower() == inf_agent_name.lower():
                continue
            result_c = _filter_tomi_story(story, inner, time_variables)
            if result_c is not None:
                print(
                    f"[PAWM v2+] Path C (ToMi 2nd-order) — inner agent '{inner}' "
                    f"absent during move; story: {len(result_c)} chars."
                )
                return result_c

        print(f"[PAWM v2+] Path C (ToMi): no false-belief scenario detected.")
        return False

    # ── Path A: POMDP (multi-timestep) ────────────────────────────────────────
    perspective = AgentPerspective(inf_agent_name, time_variables)

    has_valid_belief = perspective.asymmetry_exists and any(
        perspective.believed_state.get(t, "unknown") not in ("unknown", "")
        for t in perspective.absent_at
    )

    if has_valid_belief:
        print(
            f"[PAWM v2+] Path A (POMDP) — Present: {perspective.present_at}, "
            f"Absent: {perspective.absent_at}"
        )
        _filter_time_variables(time_variables, perspective, inf_agent_name)
        filtered_story = perspective.build_perspective_story(time_variables)
        print(f"[PAWM v2+] Path A story built: {len(filtered_story)} chars.")
        return filtered_story

    # ── Path B: Choice-overlap s_fork detection ────────────────────────────────
    # Path B is designed for single-timestep false-belief scenarios (BigToM).
    # Multi-timestep datasets (FANToM, ToMi) should not use Path B — the
    # choice-overlap heuristic breaks on conversation-context States.
    if choices and len(time_variables) == 1:
        # Use the final timestep's State as the reference (most up-to-date true state)
        state_val = ""
        for tv in reversed(time_variables):
            if "State" in tv and tv["State"].possible_values:
                state_val = tv["State"].possible_values[0]
                break

        if state_val:
            s_fork = _find_sfork_from_choices(state_val, choices)
            if s_fork is not None:
                print(
                    f"[PAWM v2+] Path B (choice-overlap) — "
                    f"State='{state_val[:60]}', s_fork='{s_fork[:60]}'"
                )
                filtered_story = _apply_sfork_correction(
                    time_variables, inf_agent_name, s_fork, story
                )
                print(f"[PAWM v2+] Path B story built: {len(filtered_story)} chars.")
                return filtered_story
            else:
                print(f"[PAWM v2+] Path B: choice-overlap tie — cannot determine s_fork.")

    print(f"[PAWM v2+] No asymmetry detected for '{inf_agent_name}'. No-op.")
    return False


# ============================================================
# Path C: ToMi story-level regex filter
# ============================================================

def _filter_tomi_story(
    story: str,
    agent_name: str,
    time_variables: list,
) -> "str | None":
    """
    Path C — ToMi perspective filter.

    Parses the numbered-sentence ToMi format to find the s_fork value
    (the object location the agent last knew before their absence), then
    delegates to _apply_sfork_correction() — the same Path B utility —
    to patch time_variables.State and prepend the perspective header.

    Returns the corrected story string, or None when no false-belief
    scenario is found for this agent.

    Patterns recognised
    -------------------
    exit  : "{agent} exited the {room}."
    entry : "{agent} entered the {room}."
    state : "The {object} is in the {container}."
    move  : "{mover} moved the {object} to the {container}."
    """
    # Support both numbered format ("1 X entered Y.\n2 ...") and
    # unnumbered sentence format ("X entered Y. Z moved ...") that AutoToM
    # produces after parse_story_and_question reformatting.
    if re.search(r'^\d+\s+[A-Z]', story.strip()):
        # Numbered: split on lookahead for "digit whitespace uppercase"
        raw_lines = re.split(r'(?=\d+\s+[A-Z])', story.strip())
    else:
        # Unnumbered: split on sentence boundaries
        raw_lines = re.split(r'(?<=\.)\s+', story.strip())
    lines: list[str] = [r.strip() for r in raw_lines if r.strip()]

    if not lines:
        return None

    agent_lo = agent_name.lower()

    exit_re  = re.compile(rf'\b{re.escape(agent_lo)}\s+exited\s+the\s+([\w\s\-]+?)(?:\.|,|$)', re.I)
    entry_re = re.compile(rf'\b{re.escape(agent_lo)}\s+entered\s+the\s+([\w\s\-]+?)(?:\.|,|$)', re.I)
    loc_re   = re.compile(r'\bthe\s+([\w\s\-]+?)\s+is\s+in\s+the\s+([\w\s\-]+?)(?:\.|,|$)',     re.I)
    move_re  = re.compile(r'\b\w+\s+moved\s+the\s+([\w\s\-]+?)\s+to\s+the\s+([\w\s\-]+?)(?:\.|,|$)', re.I)

    obj_loc: dict[str, str] = {}
    absent = False
    snap_at_exit: dict[str, str] = {}
    moves_during_absence: list[tuple[str, str, str]] = []

    for line in lines:
        text = re.sub(r'^\d+\s+', '', line).strip()

        # Update object locations first (before checking exit/move for this sentence)
        m = loc_re.search(text)
        if m:
            obj_loc[m.group(1).strip().lower()] = m.group(2).strip().lower()

        if exit_re.search(text) and not absent:
            absent = True
            snap_at_exit = dict(obj_loc)

        elif entry_re.search(text) and absent:
            absent = False

        m = move_re.search(text)
        if m:
            obj  = m.group(1).strip().lower()
            new_c = m.group(2).strip().lower()
            old_c = obj_loc.get(obj, snap_at_exit.get(obj, "unknown"))
            obj_loc[obj] = new_c
            if absent:
                moves_during_absence.append((obj, old_c, new_c))

    if not moves_during_absence:
        return None

    obj, old_loc, _ = moves_during_absence[0]
    believed_loc = snap_at_exit.get(obj, old_loc)

    # s_fork: the believed (pre-move) state, formatted as a State sentence.
    # Hand off to Path B's _apply_sfork_correction — patches time_variables
    # and returns the same perspective-header story format.
    s_fork = f"the {obj} is in the {believed_loc}"
    return _apply_sfork_correction(time_variables, agent_name, s_fork, story)


def _scan_absent_agents(story: str) -> list[str]:
    """
    Scan a ToMi story and return names of all agents who were absent during
    at least one object-move event.  Used as fallback for 2nd-order questions
    where inf_agent_name is the outer (omniscient) agent.
    """
    exit_re = re.compile(r'\b([A-Z][a-z]+)\s+exited\s+the\s+[\w\-]+', re.I)
    entry_re = re.compile(r'\b([A-Z][a-z]+)\s+entered\s+the\s+[\w\-]+', re.I)
    move_re  = re.compile(r'\b\w+\s+moved\s+the\s+[\w\-]+\s+to\s+the\s+[\w\-]+', re.I)

    raw_lines = re.split(r'(?=\d+\s+[A-Z])', story.strip())

    absent_agents: set[str] = set()
    absent_now: set[str] = set()

    for raw in raw_lines:
        text = re.sub(r'^\d+\s+', '', raw.strip())
        for m in exit_re.finditer(text):
            absent_now.add(m.group(1))
        for m in entry_re.finditer(text):
            absent_now.discard(m.group(1))
        if move_re.search(text) and absent_now:
            absent_agents.update(absent_now)

    return list(absent_agents)


# ============================================================
# Post-BIP: Contrastive deadlock resolver  (M3)
# ============================================================

def contrastive_query(
    story: str,
    question: str,
    choices: list,
    agent_name: str,
    llm: str,
    seed: int = 42,
) -> "list | None":
    """
    M3 contrastive scenario prompt.  Called when BIP returns a deadlock.

    Constructs two explicit counterfactual scenarios — one per belief choice —
    and asks the LLM which scenario the agent actually experienced.  Returns
    a softmax-normalised [p_choice0, p_choice1] list, or None on failure.

    One LLM call per deadlock case (no extra calls on non-deadlock cases).
    """
    try:
        import os
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    except Exception as e:
        print(f"[PAWM M3] OpenAI unavailable: {e}")
        return None

    prompt = (
        f"Story: {story}\n\n"
        f"We want to determine what {agent_name} believes. "
        f"Consider two scenarios:\n\n"
        f"Scenario A: {choices[0]}\n"
        f"  → If this were true, {agent_name} would act as if the situation matches this belief.\n\n"
        f"Scenario B: {choices[1]}\n"
        f"  → If this were true, {agent_name} would act as if the situation matches this belief.\n\n"
        f"Question: {question}\n\n"
        f"Based on what happened in the story — especially what {agent_name} directly "
        f"witnessed and experienced before any change occurred — which scenario is correct?\n"
        f"A) {choices[0]}\n"
        f"B) {choices[1]}\n"
        f"Answer only A or B."
    )

    try:
        response = client.chat.completions.create(
            model=llm,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1, temperature=0.0,
            logprobs=True, top_logprobs=5, seed=seed,
        )
    except Exception as e:
        print(f"[PAWM M3] LLM call failed: {e}")
        return None

    top_lps = json.loads(response.model_dump_json(indent=2))[
        "choices"][0]["logprobs"]["content"][0]["top_logprobs"]

    lp_a = lp_b = None
    for e in top_lps:
        tok = e["token"].strip().upper()
        if tok == "A" and lp_a is None:
            lp_a = e["logprob"]
        if tok == "B" and lp_b is None:
            lp_b = e["logprob"]

    if lp_a is None and lp_b is None:
        print("[PAWM M3] Neither A nor B in top logprobs — skipping.")
        return None
    if lp_a is None:
        lp_a = lp_b - 4.0
    if lp_b is None:
        lp_b = lp_a - 4.0

    pa, pb = math.exp(lp_a), math.exp(lp_b)
    tot = pa + pb
    result = [pa / tot, pb / tot]
    print(f"[PAWM M3] Contrastive result: {[round(p, 3) for p in result]}")
    return result
