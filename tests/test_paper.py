import gzip
import random

import torch

from pa_gnde import paper, study


def test_dated_source_join_keeps_ties_and_hashes_both_inputs(tmp_path):
    path = tmp_path / "cit-HepTh.txt.gz"
    path.write_bytes(gzip.compress(b"# comment\n1 4\n2 3\n1 4\n2 2\n3 4\n4 1\n"))
    dates = paper.dates(path)
    dates.write_bytes(gzip.compress(b"0001 2000-01-01\n2 2000-01-01\n3 2000-01-02\n"))
    digest = paper.fingerprint(path)
    ids, events = paper.citations(path, 1)
    assert ids == [1, 2, 3, 4] and len(events) == 2
    assert all(e.time == 0 for e in events)
    assert len(paper.citations(path, 0)[1]) == 3
    dates.write_bytes(gzip.compress(b"1 2001-01-01\n"))
    assert digest != paper.fingerprint(path)


def test_queries_avoid_other_true_targets_and_ranking_pool_is_balanced():
    truth = {(0, 1), (0, 2), (1, 2)}
    a, b, y = paper.questions(truth, 6, 100, random.Random(42))
    for u, v, label in zip(a.tolist(), b.tolist(), y):
        assert u != v and ((u, v) in truth) == bool(label)
    assert sum(y) == len(truth)
    a, b = paper.candidates(14, 6, 91)
    assert not (a == b).any()
    assert len(set(zip(a.tolist(), b.tolist()))) == 14 * 6
    assert (torch.bincount(a) == 6).all() and (torch.bincount(b) == 6).all()


def test_one_frozen_encoder_per_model_scores_the_same_queries():
    c = dict(paper.DEFAULTS, epochs=1, width=8)
    d = paper.prepare(None, c, 43)
    states, _ = paper.train(d, c, 43)
    before = {k: {n: w.clone() for n, w in state["encoder"].items()} for k, state in states.items()}
    out = paper.evaluate(d, states, c, 43)
    assert out["results"]["pa"]["query_sha256"] == out["results"]["mixer"]["query_sha256"]
    final = d["test"][-1][0][0].time
    for name, r in out["results"].items():
        assert all(w["end"] <= final + 1e-12 for w in r["windows"])
        for k, w in before[name].items():
            torch.testing.assert_close(w, states[name]["encoder"][k])
    start = d["test"][0][0][0].time
    assert not study.positive_pairs(d["test"], start, start)
