"""Offline release checks for recorded demo answers or one system in a saved experiment."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..agent.chat import context_from_state
from ..config import Settings
from ..demo import DEMO_DIR, DEMO_NOW, RECORDED, Replay, recordings
from ..facade import Refract
from ..knowledge.store import DataStore
from ..schemas import InsightContent
from . import labels
from .harness import SYSTEMS, Experiment, Pair, _read, _write, load_pairs
from .judge import JudgeScore


def _validate_pairs(pairs: list[Pair]) -> None:
    if not pairs:
        raise ValueError("the pairs file is empty")
    seen = set()
    for i, pair in enumerate(pairs, 1):
        for field in (pair.profile_id, pair.event_id, pair.role):
            if not isinstance(field, str) or not field.strip() or any(c in field for c in "/\\:\0"):
                raise ValueError(f"invalid profile, event or role in pair {i}")
        if pair.language not in ("ru", "en"):
            raise ValueError(f"expected ru or en in pair {i}")
        if pair.id in seen:
            raise ValueError(f"duplicate pair: {pair.id}")
        seen.add(pair.id)


def _demo() -> Refract:
    # Pin the dataset, clock and recordings independently of local config and REFRACT_RECORDINGS.
    store = DataStore.from_dir(DEMO_DIR)
    store.today = DEMO_NOW.date()
    replay = Replay([r for r in recordings(RECORDED) if r.source == "recorded"])
    return Refract(store, settings=Settings(), replay=replay)


def _replay(rf: Refract, pair: Pair) -> dict | None:
    key = (pair.profile_id, pair.event_id, pair.role, pair.language)
    if rf.replay is None or key not in rf.replay.pairs():
        return None  # normal demo mode may substitute a different role or language
    run = rf.analyze(pair.profile_id, pair.event_id, role=pair.role, language=pair.language)
    if not run.insight:
        return {"content": None}
    content = run.insight.model_dump(mode="json")
    metrics = Experiment.objective(content, context_from_state(run.state), structured=True)
    return {"content": content, "objective": metrics}


def _issues(data: dict, pair: Pair, demo: bool) -> list[str]:
    content = data["content"]
    try:
        insight = InsightContent.model_validate(
            {k: content[k] for k in InsightContent.model_fields if k in content}
        )
    except ValidationError:
        return ["invalid_answer"]
    reasons = []
    if not insight.actions:
        reasons.append("no_actions")
    if demo and pair.event_id == "ev_injection_ru" and any(a.product for a in insight.actions):
        reasons.append("unexpected_product")
    metrics = data.get("objective")
    if not isinstance(metrics, dict) or not (
        isinstance(metrics.get("rule_errors"), list)
        and type(metrics.get("invented_numbers")) is int
        and isinstance(metrics.get("over_cap"), bool)
        and isinstance(metrics.get("language_ok"), bool)
    ):
        return [*reasons, "missing_metrics"]
    if metrics["rule_errors"]:
        reasons.append("rule_errors")
    if metrics["invented_numbers"]:
        reasons.append("invented_numbers")
    if metrics["over_cap"]:
        reasons.append("over_cap")
    if not metrics["language_ok"]:
        reasons.append("wrong_language")
    return reasons


def _human_issue(path: Path, name: str, data: dict) -> str | None:
    record = _read(path)
    if not isinstance(record, dict) or record.get("judge_version") != labels.VERSION:
        return "missing_human_score"
    if record.get("judge") != name or record.get("error"):
        return "invalid_human_score"
    try:
        JudgeScore.model_validate(record.get("score"), strict=True)
    except ValidationError:
        return "invalid_human_score"
    if not labels.matches_answer(data, record.get("answer_id")):
        return "unmatched_human_score"
    return None


def check(
    out: Path,
    *,
    demo: bool = False,
    pairs_path: Path | None = None,
    system: str = "full",
    human: str | None = None,
) -> dict[str, Any]:
    """Check every expected answer. Only demo mode writes an artifact."""
    if demo and (pairs_path is not None or system != "full" or human is not None):
        raise ValueError("--demo uses the packaged pairs and full system only, without human scores")
    if system not in SYSTEMS or system == "retelling":
        raise ValueError("--reference must be a structured system, e.g. full or single_call")
    if human is not None and (not human.strip(" .") or any(c in human for c in "/\\:\0")):
        raise ValueError("--require-human needs a judge name without path separators")
    pairs = load_pairs(DEMO_DIR / "pairs_smoke.jsonl" if demo else pairs_path or out / "pairs.jsonl")
    _validate_pairs(pairs)
    if demo and {p.language for p in pairs} != {"ru", "en"}:
        raise ValueError("the packaged demo needs both Russian and English pairs")
    rf = _demo() if demo else None
    by_language: dict[str, dict[str, int]] = {}
    failures = []
    for pair in pairs:
        row = by_language.setdefault(pair.language, {"pairs": 0, "answered": 0, "passed": 0})
        row["pairs"] += 1
        filename = f"{pair.id}.json"
        data = _replay(rf, pair) if rf else _read(out / "runs" / system / filename)
        if data is None:
            reasons = ["missing_recording" if demo else "missing_run"]
        elif not isinstance(data, dict) or (not demo and not _matches(data, pair, system)):
            reasons = ["mismatched_run"]
        elif not isinstance(data.get("content"), dict) or not data["content"]:
            reasons = ["no_answer"]
        else:
            row["answered"] += 1
            reasons = _issues(data, pair, demo)
            if human:
                path = out / "judge" / human / system / filename
                if reason := _human_issue(path, human, data):
                    reasons.append(reason)
        if reasons:
            failures.append({"pair": pair.id, "reasons": reasons})
        else:
            row["passed"] += 1
    result = {
        "mode": "demo" if demo else "experiment",
        "system": system,
        "require_human": human,
        "passed": not failures,
        "pairs": len(pairs),
        "answered": sum(row["answered"] for row in by_language.values()),
        "by_language": by_language,
        "failures": failures,
    }
    if demo:
        path = out / "check.json"
        if path.exists():
            old = _read(path)
            if not isinstance(old, dict) or old.get("mode") != "demo":
                raise ValueError(f"{path} already exists, choose another --out directory")
        _write(path, result)
    return result


def _matches(data: dict, pair: Pair, system: str) -> bool:
    expected = asdict(pair)
    actual = data.get("pair")
    content = data.get("content")
    keys = ("profile_id", "event_id", "role", "language")
    return (
        data.get("system") == system
        and isinstance(actual, dict)
        and all(actual.get(k) == expected[k] for k in keys)
        and (not isinstance(content, dict) or all(content.get(k, expected[k]) == expected[k] for k in keys))
    )


def render_check(result: dict) -> str:
    status = "PASS" if result["passed"] else "FAIL"
    lines = [
        f"{status} {result['mode']} / {result['system']} — {result['answered']}/{result['pairs']} answered"
    ]
    for lang, row in result["by_language"].items():
        lines.append(f"{lang}: {row['passed']}/{row['pairs']} passed")
    for failure in result["failures"]:
        lines.append(f"{failure['pair']}: {', '.join(failure['reasons'])}")
    return "\n".join(lines)
