"""Degree-biased graph flow with discrete GRU jumps at interaction times."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from torchdiffeq import odeint


class DegreeBiasedGATLayer(MessagePassing):
    """
    Multi-head graph attention with explicit preferential-attachment bias.
    The layer assumes a directed propagation support. In PA-GNDE this support
    is built by duplicating each undirected historical edge into two directions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 2,
        dropout: float = 0.1,
        max_degree: int = 1000,
        **kwargs,
    ):
        super().__init__(node_dim=0, aggr="add", **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.max_degree = max_degree

        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_l = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_r = nn.Parameter(torch.Tensor(1, heads, out_channels))

        # Receiver / sender / pairwise degree bias.
        self.w_receiver = nn.Parameter(torch.randn(1, heads) * 0.1)
        self.w_sender = nn.Parameter(torch.randn(1, heads) * 0.1)
        self.w_pair = nn.Parameter(torch.randn(1, heads) * 0.05)
        self.degree_scale = nn.Parameter(torch.ones(1, heads))
        self.degree_bias = nn.Parameter(torch.zeros(1, heads))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_l)
        nn.init.xavier_uniform_(self.att_r)
        nn.init.zeros_(self.degree_bias)
        nn.init.ones_(self.degree_scale)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, node_degrees: torch.Tensor
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        H = self.lin(x).view(num_nodes, self.heads, self.out_channels)

        if edge_index.numel() == 0:
            return H.mean(dim=1)

        out = self.propagate(edge_index, H=H, node_degrees=node_degrees)
        return out.mean(dim=1)

    def message(self, H_i, H_j, node_degrees_i, node_degrees_j, index, ptr, size_i):
        alpha_l = (H_i * self.att_l).sum(dim=-1)
        alpha_r = (H_j * self.att_r).sum(dim=-1)
        e_base = F.leaky_relu(alpha_l + alpha_r, negative_slope=0.2)

        deg_i = torch.clamp(node_degrees_i, min=1.0, max=float(self.max_degree))
        deg_j = torch.clamp(node_degrees_j, min=1.0, max=float(self.max_degree))
        log_i = torch.log1p(deg_i).unsqueeze(-1)
        log_j = torch.log1p(deg_j).unsqueeze(-1)
        log_prod = log_i + log_j

        e_bias = self.w_receiver * log_i + self.w_sender * log_j + self.w_pair * log_prod
        e_bias = e_bias * self.degree_scale + self.degree_bias

        e_final = e_base + e_bias
        alpha = softmax(e_final, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha.unsqueeze(-1) * H_j


class ODEFunc(nn.Module):
    """
    Graph-conditioned vector field
        dM(t)/dt = GNN(M(t); G_{<t}, delta(t^-)) - lambda M(t)
    """

    def __init__(self, gnn_model: nn.Module):
        super().__init__()
        self.gnn = gnn_model
        self.edge_index = None
        self.node_degrees = None
        self.num_nodes = None
        self.num_carrier_edges = 0
        self.time_decay_raw = nn.Parameter(torch.tensor(0.1))

    @property
    def time_decay(self) -> torch.Tensor:
        return F.softplus(self.time_decay_raw)

    @staticmethod
    def _build_bidirectional_support(edge_index: torch.Tensor, num_nodes: int):
        if edge_index.numel() == 0:
            empty_ei = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
            deg = torch.zeros(num_nodes, dtype=torch.float, device=edge_index.device)
            return empty_ei, deg, 0

        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")

        src = edge_index[0].long()
        dst = edge_index[1].long()

        mask = src != dst
        src = src[mask]
        dst = dst[mask]

        if src.numel() == 0:
            empty_ei = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
            deg = torch.zeros(num_nodes, dtype=torch.float, device=edge_index.device)
            return empty_ei, deg, 0

        lo = torch.minimum(src, dst)
        hi = torch.maximum(src, dst)
        undirected_pairs = torch.stack([lo, hi], dim=0)
        undirected_pairs = torch.unique(undirected_pairs, dim=1)

        deg = torch.zeros(num_nodes, dtype=torch.float, device=edge_index.device)
        ones = torch.ones(undirected_pairs.size(1), dtype=torch.float, device=edge_index.device)
        deg.index_add_(0, undirected_pairs[0], ones)
        deg.index_add_(0, undirected_pairs[1], ones)

        support = torch.cat([undirected_pairs, undirected_pairs.flip(0)], dim=1)
        return support.contiguous(), deg, int(undirected_pairs.size(1))

    @torch.no_grad()
    def set_graph_context(self, edge_index: torch.Tensor, num_nodes: int):
        if edge_index is None:
            raise ValueError("edge_index cannot be None when setting graph context")

        device = edge_index.device
        raw_edge_index = edge_index.to(device=device, dtype=torch.long)
        self.num_nodes = int(num_nodes)
        support, deg, num_carrier_edges = self._build_bidirectional_support(
            raw_edge_index, self.num_nodes
        )

        self.edge_index = support
        self.node_degrees = deg
        self.num_carrier_edges = num_carrier_edges

        assert self.node_degrees.shape == (self.num_nodes,)
        if self.edge_index.numel() > 0:
            assert int(self.edge_index.max().item()) < self.num_nodes, (
                "edge_index contains out-of-range node ids"
            )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"x must have shape [N, D], got {tuple(x.shape)}")
        if self.edge_index is None or self.node_degrees is None or self.num_nodes is None:
            raise RuntimeError("graph context has not been set before ODE evaluation")
        if x.size(0) != self.num_nodes:
            raise ValueError(
                f"node count mismatch: context N={self.num_nodes}, state N={x.size(0)}"
            )

        gnn_out = self.gnn(x=x, edge_index=self.edge_index, node_degrees=self.node_degrees)
        return gnn_out - self.time_decay * x


class PAGNDE(nn.Module):
    """
    PA-GNDE: Preferential-Attachment Graph Neural Differential Encoder.

    The model maintains a persistent node memory bank, evolves it with a
    graph-conditioned continuous-time flow, and applies a local GRU jump update
    when new events arrive.
    """

    def __init__(
        self,
        num_nodes: int,
        memory_dim: int = 64,
        time_dim: int = 16,
        edge_feature_dim: int = 16,
        event_input_dim: int = 1,
        heads: int = 2,
        gat_dropout: float = 0.1,
        decoder_dropout: float = 0.1,
        max_degree: int = 1000,
        ode_tolerance: float = 1e-3,
        min_ode_edges: int = 10,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.memory_dim = int(memory_dim)
        self.time_dim = int(time_dim)
        self.edge_feature_dim = int(edge_feature_dim)
        self.event_input_dim = int(event_input_dim)
        self.ode_tolerance = float(ode_tolerance)
        self.min_ode_edges = int(min_ode_edges)

        self.memory_embedding = nn.Embedding(self.num_nodes, self.memory_dim)
        nn.init.xavier_uniform_(self.memory_embedding.weight)

        flow_gnn = DegreeBiasedGATLayer(
            in_channels=self.memory_dim,
            out_channels=self.memory_dim,
            heads=heads,
            dropout=gat_dropout,
            max_degree=max_degree,
        )
        self.ode_func = ODEFunc(flow_gnn)

        message_dim = 2 * self.memory_dim + self.edge_feature_dim + self.time_dim
        self.jump_gru = nn.GRUCell(message_dim, self.memory_dim)

        self.time_encoder = nn.Linear(1, self.time_dim)
        self.edge_feature_encoder = nn.Linear(self.event_input_dim, self.edge_feature_dim)
        self.default_event_token = nn.Parameter(torch.ones(1, self.event_input_dim))

        self.decoder = nn.Sequential(
            nn.Linear(2 * self.memory_dim, self.memory_dim),
            nn.ReLU(),
            nn.Dropout(decoder_dropout),
            nn.Linear(self.memory_dim, self.memory_dim // 2),
            nn.ReLU(),
            nn.Linear(self.memory_dim // 2, 1),
        )

        self.memory_norm = nn.LayerNorm(self.memory_dim)

    def initialize_memory(self, device=None, dtype=None) -> torch.Tensor:
        memory = self.memory_embedding.weight
        if device is not None or dtype is not None:
            memory = memory.to(
                device=device if device is not None else memory.device,
                dtype=dtype if dtype is not None else memory.dtype,
            )
        return self.memory_norm(memory.clone())

    def _encode_time(
        self, t_value: float, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        time_in = torch.tensor([[t_value]], device=device, dtype=dtype)
        return self.time_encoder(time_in)

    def _encode_event(
        self,
        event_features,
        event_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if event_features is None:
            raw = self.default_event_token.to(device=device, dtype=dtype)
        else:
            raw = event_features[event_idx]
            if not torch.is_tensor(raw):
                raw = torch.tensor(raw, device=device, dtype=dtype)
            else:
                raw = raw.to(device=device, dtype=dtype)
            if raw.dim() == 0:
                raw = raw.view(1, 1)
            elif raw.dim() == 1:
                raw = raw.view(1, -1)
            else:
                raw = raw.view(1, raw.size(-1))

        if raw.size(-1) != self.event_input_dim:
            raise ValueError(
                f"event feature width mismatch: expected {self.event_input_dim}, got {raw.size(-1)}"
            )
        return self.edge_feature_encoder(raw)

    def _continuous_evolve(
        self,
        memory: torch.Tensor,
        delta_t: float,
        min_time_delta: float,
    ) -> torch.Tensor:
        if delta_t <= float(min_time_delta):
            return memory

        use_simple_decay = self.ode_func.num_carrier_edges < self.min_ode_edges
        if use_simple_decay:
            decay_factor = torch.exp(-self.ode_func.time_decay * delta_t)
            return self.memory_norm(memory * decay_factor)

        time_span = torch.tensor([0.0, delta_t], device=memory.device, dtype=memory.dtype)
        evolved = odeint(
            self.ode_func,
            memory,
            time_span,
            rtol=self.ode_tolerance,
            atol=self.ode_tolerance * 0.1,
            method="dopri5",
        )[-1]
        return self.memory_norm(evolved)

    def forward(
        self,
        memory: torch.Tensor,
        last_time,
        event_times,
        event_src_nodes,
        event_dst_nodes,
        edge_index: torch.Tensor,
        node_degrees=None,
        min_time_delta: float = 1e-4,
        skip_graph_context: bool = False,
        event_features=None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        memory : [N, D]
            Current node memory bank.
        last_time : scalar
            Timestamp of the latest processed event.
        event_times, event_src_nodes, event_dst_nodes : sequence-like
            Event batch to replay in chronological order.
        edge_index : [2, E]
            Historical carrier graph used to build the continuous-flow context.
        node_degrees : unused, kept only for backward compatibility.
        skip_graph_context : bool
            If True, reuse the context already stored in ODEFunc.
        event_features : optional
            Raw event descriptors aligned with the event batch. If None, a shared
            learnable default event token is used.
        """
        num_nodes = memory.size(0)
        if not skip_graph_context:
            self.ode_func.set_graph_context(edge_index=edge_index, num_nodes=num_nodes)

        current_memory = memory
        current_time = (
            float(last_time) if isinstance(last_time, (int, float)) else float(last_time.item())
        )

        for i in range(len(event_times)):
            t_i = event_times[i]
            t_val = float(t_i) if not torch.is_tensor(t_i) else float(t_i.item())
            src = int(event_src_nodes[i])
            dst = int(event_dst_nodes[i])

            if t_val < current_time:
                raise ValueError("Events must be chronological")
            delta_t = t_val - current_time
            current_memory = self._continuous_evolve(
                memory=current_memory,
                delta_t=delta_t,
                min_time_delta=min_time_delta,
            )

            src_mem = current_memory[src].unsqueeze(0)
            dst_mem = current_memory[dst].unsqueeze(0)

            time_enc = self._encode_time(t_val, device=memory.device, dtype=memory.dtype)
            event_enc = self._encode_event(
                event_features, i, device=memory.device, dtype=memory.dtype
            )

            msg_for_src = torch.cat([dst_mem, src_mem, event_enc, time_enc], dim=1)
            msg_for_dst = torch.cat([src_mem, dst_mem, event_enc, time_enc], dim=1)

            src_new = self.jump_gru(msg_for_src, src_mem)
            dst_new = self.jump_gru(msg_for_dst, dst_mem)

            current_memory = current_memory.clone()
            current_memory[src] = src_new.squeeze(0)
            current_memory[dst] = dst_new.squeeze(0)
            current_time = t_val

        return current_memory

    def predict_edge(
        self, memory: torch.Tensor, src_nodes: torch.Tensor, dst_nodes: torch.Tensor
    ) -> torch.Tensor:
        src_embeddings = memory[src_nodes]
        dst_embeddings = memory[dst_nodes]
        edge_features = torch.cat([src_embeddings, dst_embeddings], dim=1)
        return self.decoder(edge_features).squeeze(-1)

    def get_preferential_attachment_weights(self):
        gnn = self.ode_func.gnn
        return {
            "w_receiver": gnn.w_receiver.detach(),
            "w_sender": gnn.w_sender.detach(),
            "w_pair": gnn.w_pair.detach(),
            "w_t": gnn.w_receiver.detach(),
            "w_s": gnn.w_sender.detach(),
            "w_p": gnn.w_pair.detach(),
            "degree_scale": gnn.degree_scale.detach(),
            "degree_bias": gnn.degree_bias.detach(),
        }


__all__ = ["DegreeBiasedGATLayer", "ODEFunc", "PAGNDE"]
