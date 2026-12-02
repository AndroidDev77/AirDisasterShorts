"""Step 4: write the script and shot list from the case file and beats only."""

from __future__ import annotations

import math

from .. import prompts
from ..context import Context
from ..db import Scope
from ..models import Beat, CaseFile, FactCheck, ScriptDraft, Shot, ShotListDraft
from ..store import ShortDir, write_text

WORDS_PER_SECOND = 2.6
REFS_FOR = {
    "exterior": ["refs/exterior_side.png", "refs/front_three_quarter.png"],
    "ground": ["refs/exterior_side.png"],
    "cockpit": ["refs/cockpit.png"],
    "cabin": ["refs/cabin.png"],
    "investigation": [],
}


class ScriptRejected(RuntimeError):
    pass


def blocking_problems(check: FactCheck, mismatched: list[str]) -> list[str]:
    """Unsupported claims, and claims resting on a field the cross-check disputes."""
    problems = []
    for claim in check.claims:
        if not claim.supported:
            problems.append(f'Not supported by the case file: "{claim.claim}"')
        elif any(claim.field == m or claim.field.startswith(m + ".") or m.startswith(
                claim.field + ".") for m in mismatched):
            problems.append(f'Relies on the disputed field {claim.field}: "{claim.claim}"')
    return problems


def _draft_script(ctx: Context, scope: Scope, case: CaseFile, beat: Beat,
                  feedback: str) -> ScriptDraft:
    """Write, check, and rewrite until the script passes the fact check."""
    cfg = ctx.cfg.script
    mismatched = case.mismatched_fields()
    blocked = prompts.SCRIPT_BLOCKED.format(fields=", ".join(mismatched)) if mismatched else ""
    problems: list[str] = []
    for _ in range(cfg.max_rewrites + 1):
        notes = "\n".join(filter(None, [feedback, *problems]))
        draft = ctx.llm.ask(scope, "script", system=prompts.SYSTEM, schema=ScriptDraft,
                            prompt=prompts.SCRIPT.format(
                                min_words=cfg.min_words, max_words=cfg.max_words,
                                min_lines=math.ceil(cfg.min_words / 16),
                                max_lines=cfg.max_words // 12, blocked=blocked,
                                feedback=prompts.SCRIPT_FEEDBACK.format(feedback=notes)
                                if notes else "",
                                case=case.facts_json(), beat=beat.model_dump_json(indent=2)))
        lines = [line.strip() for line in draft.lines if line.strip()]
        draft = ScriptDraft(title=draft.title, lines=lines)
        count = sum(len(line.split()) for line in lines)
        if not cfg.min_words <= count <= cfg.max_words:
            problems = [f"The script is {count} words; it must be {cfg.min_words} to "
                        f"{cfg.max_words}."]
            continue
        check = ctx.llm.ask(scope, "factcheck", system=prompts.SYSTEM, schema=FactCheck,
                            prompt=prompts.FACTCHECK.format(case=case.facts_json(),
                                                            script="\n".join(lines)))
        problems = blocking_problems(check, mismatched)
        if not problems:
            return draft
        ctx.log(f"Fact check found {len(problems)} problem(s); rewriting the script.")
    raise ScriptRejected("The script still fails after rewrites:\n- " + "\n- ".join(problems))


def _plan_shots(ctx: Context, scope: Scope, case: CaseFile, lines: list[str]) -> list[Shot]:
    numbered = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
    plan = ctx.llm.ask(scope, "shots", system=prompts.SYSTEM, schema=ShotListDraft,
                       prompt=prompts.SHOTS.format(
                           case=case.facts_json(), lines=numbered,
                           style_planning=ctx.cfg.style.resolve().planning))
    by_line = {s.line: s for s in plan.shots}
    if sorted(by_line) != list(range(1, len(lines) + 1)):
        raise RuntimeError(
            f"The shot list covers lines {sorted(by_line)} but the script has {len(lines)} lines")
    shots, t = [], 0.0
    for i, line in enumerate(lines, 1):
        draft = by_line[i]
        seconds = round(len(line.split()) / WORDS_PER_SECOND, 2)  # estimate until step 7
        shots.append(Shot(
            id=f"s{i:02d}", script_line=line, start=round(t, 2), duration=seconds,
            setting=draft.setting, refs=REFS_FOR[draft.setting],
            image_prompt=draft.image_prompt, motion_prompt=draft.motion_prompt,
            # Only the opening shot carries an overlay, whatever the planner returns.
            overlay=(draft.overlay.strip() or None) if i == 1 else None))
        t += seconds
    return shots


def write_script(ctx: Context, short: ShortDir, beat_rank: int) -> None:
    """The transcript firewall: this function is given the case file and beats, nothing else."""
    case = short.episode.load_case()
    beats = short.episode.load_beats()
    beat = next((b for b in beats if b.rank == beat_rank), None)
    if beat is None:
        raise RuntimeError(f"No beat ranked {beat_rank}; beats.json has "
                           f"{[b.rank for b in beats]}")
    scope = Scope(short.episode.id, short.id)
    feedback = short.feedback.read_text().strip() if short.feedback.exists() else ""
    draft = _draft_script(ctx, scope, case, beat, feedback)
    shots = _plan_shots(ctx, scope, case, draft.lines)
    write_text(short.script, f"# {draft.title}\n\n" + "\n\n".join(draft.lines) + "\n")
    short.save_shots(shots, ctx.db)
