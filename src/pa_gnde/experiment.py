"""Score each interaction just before the corresponding memory update."""

import torch
from torch.nn import functional as F

from .events import prepare
from .model import PAGNDE


def make_model(num_nodes):
    return PAGNDE(
        num_nodes,
        memory_dim=12,
        time_dim=4,
        edge_feature_dim=4,
        heads=2,
        gat_dropout=0.0,
        decoder_dropout=0.0,
        min_ode_edges=2,
    )


def replay(model, pairs, truncate=8):
    """Return pre-event logits and post-stream embeddings for one ordered stream.

    Use only historical edges for integration. Stop gradients (not state) at
    chunk boundaries to limit the length of each backpropagation path.
    """
    memory = model.initialize_memory()
    last = 0.0
    graph = set()
    scores = []
    for i, (event, negative) in enumerate(pairs):
        u, v, t, value = event
        if t < last:
            raise ValueError("Events must be chronological")
        if i and i % truncate == 0:
            memory = memory.detach()
        edges = torch.tensor(sorted(graph), dtype=torch.long).reshape(-1, 2).T.contiguous()
        model.ode_func.set_graph_context(edges, memory.size(0))
        before = model._continuous_evolve(memory, t - last, 1e-4)
        scores.append(model.predict_edge(before, torch.tensor([u, u]), torch.tensor([v, negative])))
        # The clock has already reached t. Apply just the discrete jump.
        memory = model(
            before, t, [t], [u], [v], edges, skip_graph_context=True, event_features=[value]
        )
        graph.add((min(u, v), max(u, v)))
        last = t
    return torch.stack(scores), memory


def experiment(events, epochs=2, seed=42, snapshot="train"):
    if snapshot not in {"train", "end"}:
        raise ValueError("Unknown snapshot")
    if epochs < 1:
        raise ValueError("Use a positive epoch count")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    n, train, test = prepare(events, seed)
    model = make_model(n)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    targets = torch.tensor([1.0, 0.0]).expand(len(train), 2)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits, _ = replay(model, train)
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        all_scores, memory = replay(model, train + test)
        if snapshot == "train":
            _, memory = replay(model, train)
        pred = all_scores[len(train) :]
        diff = pred[:, 0] - pred[:, 1]
        wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    return {
        "nodes": n,
        "embedding_time": (train[-1] if snapshot == "train" else test[-1])[0].time,
        "dimensions": memory.size(1),
        "train_events": len(train),
        "test_events": len(test),
        "training_loss": loss.item(),
        "pairwise_accuracy": wins.mean().item(),
    }, memory.detach()
