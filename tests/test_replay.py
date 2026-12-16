import math

import torch

from pa_gnde.events import prepare, sample
from pa_gnde.experiment import experiment, make_model, replay
from pa_gnde.model import ODEFunc


def test_degrees_count_unique_neighbors_and_ignore_self_loops():
    edges = torch.tensor([[0, 1, 1, 1], [1, 0, 2, 1]])
    support, degree, count = ODEFunc._build_bidirectional_support(edges, 3)
    assert count == 2 and support.shape == (2, 4)
    assert degree.tolist() == [1.0, 2.0, 1.0]


def test_scores_precede_event_features_and_future_edges():
    torch.set_num_threads(1)
    torch.manual_seed(2)
    n, train, _ = prepare(sample(), 42)
    model = make_model(n).eval()
    with torch.no_grad():
        scores, _ = replay(model, train[:6])
        row, negative = train[4]
        changed = train[:4] + [(row._replace(value=100.0), negative)]
        altered, _ = replay(model, changed)
    torch.testing.assert_close(scores[:5], altered)


def test_flow_and_jump_receive_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    n, train, _ = prepare(sample(), 42)
    model = make_model(n)
    scores, _ = replay(model, train[:6])
    scores.square().sum().backward()
    for module in (model.ode_func.gnn, model.jump_gru):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_training_and_embedding_export():
    result, embedding = experiment(sample(), epochs=1)
    assert embedding.shape == (6, 12)
    assert torch.isfinite(embedding).all() and math.isfinite(result["training_loss"])
    assert 0 <= result["pairwise_accuracy"] <= 1


def test_default_snapshot_does_not_use_test_values():
    rows = sample()
    first, vectors = experiment(rows, epochs=1)
    rows[-2] = rows[-2]._replace(value=9.0)
    second, altered = experiment(rows, epochs=1)
    assert first["embedding_time"] == second["embedding_time"] == rows[13].time
    torch.testing.assert_close(vectors, altered)
