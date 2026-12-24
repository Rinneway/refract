"""The release check runs offline, with a non-zero status for any gap in the selected pairs."""

import csv
import json
from dataclasses import asdict

import pytest

from refract.cli import main
from refract.demo import _rate_draft
from refract.eval import Pair, save_pairs, write_report
from refract.eval.check import check
from refract.eval.judge import CRITERIA
from refract.eval.labels import export_labels, import_labels
from refract.llm import LLMClient


def test_packaged_demo_is_repeatable_and_offline(tmp_path, monkeypatch, capsys) -> None:
    def no_client(*args, **kwargs):
        pytest.fail("the release check must not initialise a live client")

    monkeypatch.setattr(LLMClient, "__init__", no_client)
    monkeypatch.setenv("REFRACT_RECORDINGS", str(tmp_path / "missing.json"))
    monkeypatch.setenv("REFRACT_CONFIG", str(tmp_path / "missing.toml"))
    args = ["eval", "check", "--out", str(tmp_path), "--demo"]
    assert main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] and result["pairs"] == result["answered"] == 8
    assert result["by_language"] == {
        "ru": {"pairs": 5, "answered": 5, "passed": 5},
        "en": {"pairs": 3, "answered": 3, "passed": 3},
    }
    assert result["failures"] == []
    assert main(args) == 0 and "PASS demo / full" in capsys.readouterr().out
    assert json.loads((tmp_path / "check.json").read_text(encoding="utf-8")) == result


def test_missing_recording_cannot_fall_back_to_a_script(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("refract.eval.check.RECORDED", tmp_path / "missing.json")
    result = check(tmp_path, demo=True)
    assert not result["passed"] and result["answered"] == 0
    assert all(f["reasons"] == ["missing_recording"] for f in result["failures"])


@pytest.fixture
def saved(tmp_path):
    pair = Pair("demo_building_materials", "ev_rate_hold_ru")
    save_pairs([pair], tmp_path / "pairs.jsonl")
    path = tmp_path / "runs" / "full" / f"{pair.id}.json"
    path.parent.mkdir(parents=True)
    data = {
        "system": "full",
        "pair": asdict(pair),
        "content": _rate_draft(False),
        "context": "Demo context",
        "objective": {"rule_errors": [], "invented_numbers": 0, "language_ok": True, "over_cap": False},
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return pair, path, data


def test_saved_experiment_is_read_only_and_counts_missing_pairs(tmp_path, saved, capsys) -> None:
    pair, path, _ = saved
    before = path.read_bytes()
    args = ["eval", "check", "--out", str(tmp_path), "--json"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["answered"] == 1
    missing = Pair(pair.profile_id, pair.event_id, language="en")
    subset = tmp_path / "both.jsonl"
    save_pairs([pair, missing], subset)
    assert main([*args, "--pairs", str(subset)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"] and result["answered"] == 1
    assert result["failures"] == [{"pair": missing.id, "reasons": ["missing_run"]}]
    assert path.read_bytes() == before and not (tmp_path / "check.json").exists()


@pytest.mark.parametrize(
    ("changes", "reasons"),
    [
        ({"content": None}, ["no_answer"]),
        ({"content": {"headline": "only"}}, ["invalid_answer"]),
        ({"content": {**_rate_draft(False), "actions": []}}, ["no_actions"]),
        ({"system": "no_cap"}, ["mismatched_run"]),
        ({"pair": {"profile_id": "other"}}, ["mismatched_run"]),
        ({"objective": {}}, ["missing_metrics"]),
        (
            {
                "objective": {
                    "rule_errors": [{}],
                    "invented_numbers": 1,
                    "over_cap": True,
                    "language_ok": False,
                }
            },
            ["rule_errors", "invented_numbers", "over_cap", "wrong_language"],
        ),
    ],
)
def test_check_explains_each_failure(tmp_path, saved, changes, reasons) -> None:
    pair, path, data = saved
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")
    result = check(tmp_path)
    assert not result["passed"] and result["failures"] == [{"pair": pair.id, "reasons": reasons}]


def test_check_requires_current_human_labels(tmp_path, saved) -> None:
    pair, path, data = saved
    folder = export_labels(tmp_path, [pair], lang="en")
    sheet = folder / "sheet.csv"
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    row.update(dict.fromkeys(CRITERIA, "2"))
    row.update(retelling="0", impact_calibrated="1")

    def grade(overall):
        with sheet.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow({**row, "overall": overall})
        return import_labels(tmp_path)

    def reasons():
        return check(tmp_path, human="human")["failures"][0]["reasons"]

    assert "whole number" in grade("1.5")[2][0]
    assert reasons() == ["missing_human_score"]
    assert grade("4") == (1, 0, [])
    assert check(tmp_path, human="human")["passed"]
    score_path = tmp_path / "judge" / "human" / "full" / path.name
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score_path.write_text(json.dumps({**score, "judge_version": "judge-v2"}), encoding="utf-8")
    assert reasons() == ["missing_human_score"]
    score_path.write_text(json.dumps({**score, "score": {}}), encoding="utf-8")
    assert reasons() == ["invalid_human_score"]
    score_path.write_text(json.dumps(score), encoding="utf-8")
    path.write_text(json.dumps({**data, "context": "changed"}), encoding="utf-8")
    assert "changed since export" in grade("4")[2][0]
    assert reasons() == ["unmatched_human_score"]
    assert not write_report(tmp_path, [pair], ["human"])["systems"]["full"]["judges"]


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--demo"],
        ["judge", "--demo"],
        ["check", "--reference", "retelling"],
        ["check", "--demo", "--pairs", "other.jsonl"],
        ["check", "--demo", "--require-human", "human"],
        ["check", "--require-human", ".."],
        ["check", "--systems", "single_call"],
        ["check", "--languages", "ru,en"],
    ],
)
def test_reject_incompatible_options(tmp_path, args, capsys) -> None:
    assert main(["eval", *args, "--out", str(tmp_path)]) == 2
    assert capsys.readouterr().err and not list(tmp_path.iterdir())


def test_invalid_pairs_and_unrelated_artifacts_are_protected(tmp_path, capsys) -> None:
    args = ["eval", "check", "--out", str(tmp_path)]
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n{}", encoding="utf-8")
    assert main(args) == 2 and "line 2" in capsys.readouterr().err
    for pairs in ([], [Pair("a", "b")] * 2, [Pair("../a", "b")], [Pair("a", "b", language="de")]):
        save_pairs(pairs, path)
        assert main(args) == 2
    artifact = tmp_path / "check.json"
    artifact.write_text("{}", encoding="utf-8")
    assert main([*args, "--demo"]) == 2 and artifact.read_text(encoding="utf-8") == "{}"
