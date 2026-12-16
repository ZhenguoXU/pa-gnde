"""Pretrain one event encoder and evaluate three tasks without fine-tuning."""

import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score
from torch.nn import functional as F

from .dynamic_gnde import DynamicGNDE
from .stream import STREAM_DEFAULTS, add_stream_arguments, split_info
from .stream import prepare as prepare

DEFAULTS = {**STREAM_DEFAULTS, "chunk": 8, "horizon": 0.0, "top": 50, "stride": 2}


def arguments(p):
    add_stream_arguments(p)
    p.add_argument("--chunk", type=int)
    p.add_argument("--top", type=int)
    p.add_argument("--stride", type=int)
    p.add_argument(
        "--horizon",
        type=float,
        help="Future interval in scaled units. Zero estimates it from training times.",
    )


def build(d, c):
    return DynamicGNDE(d["n"], memory_dim=c["width"], time_dim=4, edge_feature_dim=4)


class StreamState:
    """Before every timestamp, integrate using only events strictly to its left."""

    def __init__(self, model):
        self.model = model
        self.memory = model.initialize_memory()
        self.now = 0.0
        self.graph = set()
        self.count = {}

    def predict(self, group):
        t = group[0][0].time
        edges = torch.tensor(sorted(self.graph), dtype=torch.long).reshape(-1, 2).T.contiguous()
        self.memory = self.model.evolve(self.memory, edges, t - self.now)
        self.now = t
        src = torch.tensor([e.source for e, _ in group] * 2)
        dst = torch.tensor([e.target for e, _ in group] + [v for _, v in group])
        return self.model.predict_edge(self.memory, src, dst)

    def observe(self, group):
        self.memory = self.model.jump(self.memory, [e for e, _ in group])
        for e, _ in group:
            key = (e.source, e.target)
            self.graph.add(key)
            self.count[key] = self.count.get(key, 0) + 1


def labels(group):
    return [1.0] * len(group) + [0.0] * len(group)


@torch.no_grad()
def prefix(model, blocks):
    model.eval()
    state = StreamState(model)
    for group in blocks:
        state.predict(group)
        state.observe(group)
    return state


@torch.no_grad()
def validation(model, d):
    state = prefix(model, d["train"])
    y = []
    pred = []
    for group in d["val"]:
        pred += state.predict(group).tolist()
        y += labels(group)
        state.observe(group)
    return float(average_precision_score(y, pred))


def train(d, c, seed, factory=build):
    if min(c["chunk"], c["stride"], c["top"]) < 1 or c["horizon"] < 0:
        raise ValueError("Invalid window or optimizer settings")
    model = factory(d, c)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    best = -1.0
    history = []
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        state = StreamState(model)
        losses = []
        for start in range(0, len(d["train"]), c["chunk"]):
            opt.zero_grad()
            logits = []
            ys = []
            for group in d["train"][start : start + c["chunk"]]:
                logits.append(state.predict(group))
                ys.extend(labels(group))
                state.observe(group)
            loss = F.binary_cross_entropy_with_logits(torch.cat(logits), torch.tensor(ys))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            state.memory = state.memory.detach()
            losses.append(loss.item())
        val = validation(model, d)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), validation_ap=val))
        if val > best:
            best = val
            result = {"epoch": epoch, "encoder": copy.deepcopy(model.state_dict())}
    model.load_state_dict(result["encoder"])
    frozen = prefix(model, d["train"])
    result.update(
        train_embedding=frozen.memory.detach(), node_ids=torch.tensor(d["ids"]), cutoff=frozen.now
    )
    return result, history


def positive_pairs(groups, start, end):
    """Directed event counts on (start, end]."""
    counts = {}
    for group in groups:
        time = group[0][0].time
        if time <= start:
            continue
        if time > end:
            break
        for e, _ in group:
            k = (e.source, e.target)
            counts[k] = counts.get(k, 0) + 1
    return counts


@torch.no_grad()
def future_tasks(state, future, horizon, k):
    n = len(state.memory)
    # Score all ordered pairs, excluding self-edges. Chunk the decoder activations.
    node_ids = torch.arange(n)
    a = node_ids.repeat_interleave(n)
    b = node_ids.repeat(n)
    keep = a != b
    a, b = a[keep], b[keep]
    scores = torch.cat(
        [state.model.predict_edge(state.memory, u, v) for u, v in zip(a.split(4096), b.split(4096))]
    )
    pairs = list(zip(a.tolist(), b.tolist()))
    historical = np.array([state.count.get(key, 0) for key in pairs], dtype=float)
    truth = positive_pairs(future, state.now, state.now + horizon)
    y = np.array([key in truth for key in pairs], dtype=int)
    if not y.any() or y.all():
        return None
    activity = np.zeros(n)
    for (u, v), count in truth.items():
        activity[u] += count
        activity[v] += count
    metrics = {}
    for prefix_, values in (
        ("model", scores.sigmoid().numpy().astype(float)),
        ("history", historical),
    ):
        prominence = np.bincount(a.numpy(), weights=values, minlength=n) + np.bincount(
            b.numpy(), weights=values, minlength=n
        )
        metrics[prefix_ + "_window_auc"] = float(roc_auc_score(y, values))
        metrics[prefix_ + "_window_ap"] = float(average_precision_score(y, values))
        metrics[prefix_ + "_ndcg"] = float(
            ndcg_score(activity[None, :], prominence[None, :], k=min(k, n))
        )
    return dict(
        start=state.now, end=state.now + horizon, positive_pairs=int(y.sum()), metrics=metrics
    )


@torch.no_grad()
def evaluate(d, weights, c, seed):
    model = build(d, c)
    model.load_state_dict(weights["encoder"])
    state = prefix(model, d["train"])
    torch.testing.assert_close(state.memory, weights["train_embedding"])
    assert d["ids"] == weights["node_ids"].tolist() and state.now == weights["cutoff"]
    for block in d["val"]:
        state.predict(block)
        state.observe(block)
    times = [g[0][0].time for g in d["train"]]
    horizon = c["horizon"] or float(4 * np.median(np.diff(times)))
    end = d["test"][-1][0][0].time
    windows = []
    ys = []
    scores = []
    prior = []
    eligible = 0
    for ix, group in enumerate(d["test"]):
        if ix % c["stride"] == 0 and state.now + horizon <= end:
            eligible += 1
            window = future_tasks(state, d["test"][ix:], horizon, c["top"])
            if window is not None:
                windows.append(window)
        scores += state.predict(group).tolist()
        ys += labels(group)
        for real in [True, False]:
            prior.extend(state.count.get((e.source, e.target if real else v), 0) for e, v in group)
        state.observe(group)
    if not windows:
        raise ValueError(
            "No evaluable full windows. Adjust --horizon, --stride or the stream length."
        )
    metrics = {k: float(np.mean([r["metrics"][k] for r in windows])) for k in windows[0]["metrics"]}
    for name, values in [("model", scores), ("history", prior)]:
        metrics[name + "_instant_auc"] = float(roc_auc_score(ys, values))
        metrics[name + "_instant_ap"] = float(average_precision_score(ys, values))
    return dict(
        metrics=metrics,
        nodes=d["n"],
        top_k=min(c["top"], d["n"]),
        horizon=horizon,
        anchor_count=eligible,
        windows=windows,
        selected_epoch=weights["epoch"],
        split=split_info(d),
        query_sha256=d["digest"],
    )
