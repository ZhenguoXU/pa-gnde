"""Evaluate a frozen PA-GNDE and a temporal MLP-Mixer control on dated citations."""

import datetime
import gzip
import hashlib
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import ndcg_score, roc_auc_score
from torch import nn

from . import research, stream, study
from .events import Event

PROTOCOL = "dated-citations-v1"
DEFAULTS = {
    "limit": 8192,
    "width": 16,
    "chunk": 8,
    "top": 50,
    "stride": 2,
    "horizon": 0.0,
    "pool": 200,
    "epochs": 4,
}


def arguments(p):
    for k in DEFAULTS:
        if k != "epochs":
            p.add_argument("--" + k, type=float if k == "horizon" else int)


def dates(path):
    return path.with_name("cit-HepTh-dates.txt.gz")


def fingerprint(path):
    return hashlib.sha256(
        (research.digest(path) + research.digest(dates(path))).encode()
    ).hexdigest()


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                yield line.split()


def citations(path, limit):
    days = {int(u): datetime.date.fromisoformat(t).toordinal() for u, t in rows(dates(path))}
    edges = {(int(u), int(v)) for u, v in rows(path)}
    events = sorted((days[u], u, v) for u, v in edges if u in days and u != v)
    if not events:
        raise ValueError("No dated citations")
    if 0 < limit < len(events):
        boundary = events[limit - 1][0]
        events = [x for x in events if x[0] <= boundary]
    ids = sorted({v for x in events for v in x[1:]})
    index = {v: i for i, v in enumerate(ids)}
    return ids, [Event(index[u], index[v], (t - events[0][0]) / 365.25, 1.0) for t, u, v in events]


def prepare(path, c, seed):
    if c["limit"] < 0 or c["pool"] < 1 or c["width"] < 4:
        raise ValueError("Invalid limit, pool or width")
    ids, events = (
        citations(path, c["limit"]) if path else stream.read_stream(None, stream.STREAM_DEFAULTS)
    )
    return stream.grouped(ids, events, {"negative": "uniform"}, seed)


class TemporalMixer(nn.Module):
    """GraphMixer-style control. Mix recent interaction slots and channels separately."""

    def __init__(self, n, width, k=8):
        super().__init__()
        self.n = n
        self.k = k
        self.node = nn.Embedding(n + 1, width, padding_idx=0)
        self.register_buffer("freq", torch.logspace(0, 3, width))
        self.tokens = nn.Sequential(nn.Linear(k, k), nn.GELU(), nn.Linear(k, k))
        self.channels = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )
        self.decoder = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def initialize_memory(self):
        return torch.zeros(self.n, 2 * self.k + 1)

    def evolve(self, memory, edges, dt):
        result = memory.clone()
        result[:, -1] += dt
        return result

    def jump(self, memory, events):
        history = defaultdict(list)
        for e in events:
            history[e.source].append(e.target + 1)
            history[e.target].append(e.source + 1)
        out = memory.clone()
        for node, items in history.items():
            ids = sorted(items)[-self.k :]
            size = len(ids)
            for offset in (0, self.k):
                out[node, offset : offset + self.k - size] = memory[
                    node, offset + size : offset + self.k
                ]
            out[node, self.k - size : self.k] = torch.tensor(ids)
            out[node, 2 * self.k - size : 2 * self.k] = events[0].time
        return out

    def encode(self, memory, nodes):
        h = memory[nodes]
        ids = h[:, : self.k].long()
        valid = (ids > 0).unsqueeze(-1)
        ages = (h[:, -1:] - h[:, self.k : 2 * self.k]).clamp_min(0)
        x = (self.node(ids) + torch.cos(ages.unsqueeze(-1) * self.freq)) * valid
        x = x + self.tokens(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.channels(x)
        return self.node(nodes + 1) + (x * valid).sum(1) / valid.sum(1).clamp_min(1)

    def predict_edge(self, memory, u, v):
        nodes, indices = torch.unique(torch.cat((u, v)), return_inverse=True)
        a, b = self.encode(memory, nodes)[indices].chunk(2)
        return self.decoder(torch.cat((a, b), 1)).flatten()


def mixer(d, c):
    return TemporalMixer(d["n"], c["width"])


FACTORIES = {"pa": study.build, "mixer": mixer}


def train(d, c, seed):
    states = {}
    history = {}
    for name, factory in FACTORIES.items():
        research.seed_all(seed)
        states[name], history[name] = study.train(d, c, seed, factory)
    return states, history


def questions(truth, n, count, rng):
    """Draw distinct destinations per positive without including another true target."""
    banned = defaultdict(set)
    for u, v in truth:
        banned[u].update((u, v))
    src = []
    dst = []
    y = []
    for u, v in sorted(truth):
        size = min(count, n - len(banned[u]))
        if size <= 0:
            continue
        if size * 3 > n - len(banned[u]):
            noise = rng.sample([j for j in range(n) if j not in banned[u]], size)
        else:
            chosen = set()
            while len(chosen) < size:
                j = rng.randrange(n)
                if j not in banned[u]:
                    chosen.add(j)
            noise = sorted(chosen)
        src.extend([u] * (size + 1))
        dst.extend([v] + noise)
        y.extend([1] + [0] * size)
    return torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long), y


def candidates(n, pool, seed):
    """A random ring gives every node exactly k incoming and k outgoing queries."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    k = min(n - 1, pool)
    return order.repeat(k), torch.cat([order.roll(j) for j in range(1, k + 1)])


def score(state, u, v, z=None):
    model = state.model
    if z is None:
        z = state.memory
    return (
        torch.cat(
            [
                model.decoder(torch.cat((z[a], z[b]), 1)).flatten()
                for a, b in zip(u.split(16384), v.split(16384))
            ]
        )
        .sigmoid()
        .numpy()
    )


@torch.no_grad()
def evaluate_one(model, w, d, c, seed):
    model.load_state_dict(w["encoder"])
    state = study.prefix(model, d["train"])
    torch.testing.assert_close(state.memory, w["train_embedding"])
    if w["node_ids"].tolist() != d["ids"] or w["cutoff"] != state.now:
        raise ValueError("Training prefix changed")
    for group in d["val"]:
        state.predict(group)
        state.observe(group)
    times = [g[0][0].time for g in d["train"]]
    horizon = c["horizon"] or float(4 * np.median(np.diff(times)))
    end = d["test"][-1][0][0].time
    n = d["n"]
    rng = random.Random(seed + 301)
    a, b = candidates(n, c["pool"], seed + 702)
    ys = []
    instant = []
    windows = []
    digest = hashlib.sha256()

    def encoded():
        return (
            model.encode(state.memory, torch.arange(n))
            if isinstance(model, TemporalMixer)
            else state.memory
        )

    def sample(truth, count, z):
        u, v, y = questions(truth, n, count, rng)
        digest.update(u.numpy().tobytes() + v.numpy().tobytes() + bytes(y))
        return y, score(state, u, v, z) if y else []

    digest.update(a.numpy().tobytes() + b.numpy().tobytes())
    for i, group in enumerate(d["test"]):
        if i % c["stride"] == 0 and state.now + horizon <= end + 1e-12:
            truth = study.positive_pairs(d["test"][i:], state.now, state.now + horizon + 1e-12)
            z = encoded()
            y, p = sample(truth, 20, z)
            if y:
                active = np.zeros(n)
                for (u, v), amount in truth.items():
                    active[u] += amount
                    active[v] += amount
                scores = score(state, a, b, z)
                rank = np.bincount(a.numpy(), weights=scores, minlength=n) + np.bincount(
                    b.numpy(), weights=scores, minlength=n
                )
                windows.append(
                    dict(
                        start=state.now,
                        end=state.now + horizon,
                        positives=sum(y),
                        queries=len(y),
                        auc=float(roc_auc_score(y, p)),
                        ndcg=float(ndcg_score(active[None, :], rank[None, :], k=min(n, c["top"]))),
                    )
                )
        state.predict(group)
        y, p = sample({(e.source, e.target) for e, _ in group}, 100, encoded())
        ys.extend(y)
        instant.extend(p)
        state.observe(group)
    if not windows:
        raise ValueError("No complete non-empty test window")
    return dict(
        epoch=w["epoch"],
        instant_auc=float(roc_auc_score(ys, instant)),
        instant_queries=len(ys),
        windows=windows,
        query_sha256=digest.hexdigest(),
    )


@torch.no_grad()
def evaluate(d, state, c, seed):
    metrics = {}
    details = {}
    for name, factory in FACTORIES.items():
        r = evaluate_one(factory(d, c), state[name], d, c, seed)
        details[name] = r
        metrics[name + "_instant_auc"] = r["instant_auc"]
        for key in ("auc", "ndcg"):
            metrics[name + "_window_" + key] = float(np.mean([x[key] for x in r["windows"]]))
    if details["pa"]["query_sha256"] != details["mixer"]["query_sha256"]:
        raise ValueError("Unpaired candidates")
    for key in ("instant_auc", "window_auc", "window_ndcg"):
        metrics[key + "_gap"] = metrics["pa_" + key] - metrics["mixer_" + key]
    return dict(
        metrics=metrics,
        split=stream.split_info(d),
        split_sha256=d["digest"],
        nodes=d["n"],
        results=details,
    )


if __name__ == "__main__":
    research.main(protocol=sys.modules[__name__])
