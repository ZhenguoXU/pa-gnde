import torch

from pa_gnde.events import Event
from pa_gnde.study import DEFAULTS, build, evaluate, positive_pairs, prefix, prepare, train


def test_open_left_closed_right_and_direction():
    groups = [[(Event(0, 1, 1, 1), 2)], [(Event(1, 0, 2, 1), 2)], [(Event(0, 1, 3, 1), 2)]]
    assert positive_pairs(groups, 1, 2) == {(1, 0): 1}


def test_same_encoder_frozen_for_all_tasks():
    c = dict(DEFAULTS, epochs=1)
    torch.manual_seed(5)
    d = prepare(None, c, 5)
    state, _ = train(d, c, 5)
    before = {k: v.clone() for k, v in state["encoder"].items()}
    out = evaluate(d, state, c, 5)
    assert {"model_instant_auc", "model_window_auc", "model_ndcg"} <= set(out["metrics"])
    assert all(w["end"] <= d["test"][-1][0][0].time for w in out["windows"])
    for key, weight in before.items():
        torch.testing.assert_close(weight, state["encoder"][key])
    d["test"].clear()
    other = build(d, c)
    other.load_state_dict(before)
    torch.testing.assert_close(prefix(other, d["train"]).memory, state["train_embedding"])


def test_ode_and_gru_are_differentiable():
    d = prepare(None, DEFAULTS, 4)
    model = build(d, DEFAULTS)
    state = model.initialize_memory()
    edges = torch.tensor([[i, (i + 1) % 12] for i in range(12)]).T
    model(state, edges, 0.1, [d["train"][0][0][0]])[0, 2].backward()
    assert model.ode_func.gnn.lin.weight.grad.abs().sum() > 0
    assert model.jump_gru.weight_ih.grad.abs().sum() > 0
