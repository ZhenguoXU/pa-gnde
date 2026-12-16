import json
import statistics
from pathlib import Path

import pytest


def reference():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/paper.json").read_text(encoding="utf8")
    )
    assert [r["seed"] for r in data["runs"]] == data["config"]["seeds"]
    for key, row in data["summary"].items():
        values = [r["metrics"][key] for r in data["runs"]]
        assert row["mean"] == pytest.approx(statistics.mean(values))
        assert row["sd"] == pytest.approx(statistics.pstdev(values))
    return data


def test_all_models_use_identical_citations_and_candidate_windows():
    ref = reference()
    for r, c in zip(ref["runs"], ref["checks"], strict=True):
        left, right = c["results"]["pa"], c["results"]["mixer"]
        assert left["query_sha256"] == right["query_sha256"]
        assert [(w["start"], w["end"], w["queries"]) for w in left["windows"]] == [
            (w["start"], w["end"], w["queries"]) for w in right["windows"]
        ]
        for model, x in c["results"].items():
            assert r["metrics"][model + "_instant_auc"] == x["instant_auc"]
            for k in ("auc", "ndcg"):
                assert r["metrics"][model + "_window_" + k] == pytest.approx(
                    statistics.mean(w[k] for w in x["windows"])
                )
