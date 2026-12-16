"""Directed degree-biased messages and GRU jumps from the original DynamicGNDE encoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from torchdiffeq import odeint


class DegreeBiasedGATLayer(MessagePassing):
    """
    度数偏置 GAT（加入择优连接先验），并保证输出为 [N, out_channels]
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
        self.max_degree = max_degree  # 数值稳定上限

        # 特征变换
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_l = nn.Parameter(torch.Tensor(1, heads, out_channels))
        self.att_r = nn.Parameter(torch.Tensor(1, heads, out_channels))

        # 择优连接偏置权重
        self.w_s = nn.Parameter(torch.randn(1, heads) * 0.1)  # 源度权重
        self.w_t = nn.Parameter(torch.randn(1, heads) * 0.1)  # 目标度权重
        self.w_p = nn.Parameter(torch.randn(1, heads) * 0.05)  # 度乘积权重
        self.degree_scale = nn.Parameter(torch.ones(1, heads))
        self.degree_bias = nn.Parameter(torch.zeros(1, heads))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_l)
        nn.init.xavier_uniform_(self.att_r)

    def forward(self, x, edge_index, node_degrees):
        N = x.size(0)
        H = self.lin(x).view(N, self.heads, self.out_channels)  # [N, H, C]

        if edge_index.size(1) == 0:
            # 无边时直接合并 heads
            return H.mean(dim=1)  # [N, C]

        out = self.propagate(edge_index, H=H, node_degrees=node_degrees)  # [N, H, C]
        return out.mean(dim=1)  # 合并 heads -> [N, C]

    def message(self, H_i, H_j, node_degrees_i, node_degrees_j, index, ptr, size_i):
        # 标准 GAT 注意力
        alpha_l = (H_i * self.att_l).sum(dim=-1)  # [E, H]
        alpha_r = (H_j * self.att_r).sum(dim=-1)  # [E, H]
        e_base = F.leaky_relu(alpha_l + alpha_r, 0.2)  # [E, H]

        # 度偏置（数值稳定）
        deg_i = torch.clamp(node_degrees_i, min=1.0, max=self.max_degree)
        deg_j = torch.clamp(node_degrees_j, min=1.0, max=self.max_degree)
        log_i = torch.log1p(deg_i).unsqueeze(-1)  # [E, 1]
        log_j = torch.log1p(deg_j).unsqueeze(-1)  # [E, 1]
        log_prod = log_i + log_j  # [E, 1]

        e_bias = self.w_s * log_i + self.w_t * log_j + self.w_p * log_prod
        e_bias = e_bias * self.degree_scale + self.degree_bias  # [E, H]

        e_final = e_base + e_bias  # [E, H]
        alpha = softmax(e_final, index, ptr, size_i)  # [E, H]
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return alpha.unsqueeze(-1) * H_j  # [E, H, C]


class ODEFunc(nn.Module):
    """
    f(t, x) = GNN(x; edge_index, deg) - λ x
    只把 t 当标量使用，不与 x 做逐元素运算，避免与 [N, D] 广播产生形状冲突。
    """

    def __init__(self, gnn_model):
        super().__init__()
        self.gnn = gnn_model
        self.edge_index = None  # [2, E]
        self.node_degrees = None  # [N]
        self.num_nodes = None  # N
        self.time_decay_raw = nn.Parameter(torch.tensor(0.1))  # λ_raw >= 0 via softplus

    @property
    def time_decay(self):
        return F.softplus(self.time_decay_raw)

    @torch.no_grad()
    def set_graph_context(self, edge_index: torch.Tensor, num_nodes: int):
        """
        由 edge_index 计算度向量，杜绝把 2 当成 N 的错误来源。
        """
        device = edge_index.device
        self.edge_index = edge_index.to(device=device, dtype=torch.long)
        self.num_nodes = int(num_nodes)

        E = self.edge_index.size(1)
        deg = torch.zeros(self.num_nodes, device=device, dtype=torch.float)
        if E > 0:
            deg.index_add_(0, self.edge_index[0], torch.ones(E, device=device))
            deg.index_add_(0, self.edge_index[1], torch.ones(E, device=device))
        self.node_degrees = deg

        # 调试期断言
        assert self.node_degrees.shape == (self.num_nodes,), (
            f"deg shape {self.node_degrees.shape} != (N={self.num_nodes},)"
        )
        assert (E == 0) or (self.edge_index.max().item() < self.num_nodes), (
            "edge_index 存在超界节点索引"
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, D]；t 为标量（由 odeint 传入），不要将 t 与 x 做逐元素运算
        """
        assert x.dim() == 2, f"x must be [N, D], got {x.shape}"
        N, _ = x.shape
        assert self.num_nodes == N, f"N mismatch: context N={self.num_nodes}, x N={N}"
        assert self.edge_index is not None and self.node_degrees is not None

        gnn_out = self.gnn(
            x=x,
            edge_index=self.edge_index,  # [2, E]
            node_degrees=self.node_degrees,  # [N]
        )  # -> [N, D]

        return gnn_out - self.time_decay * x  # [N, D]


class DynamicGNDE(nn.Module):
    """
    动态图神经 ODE 主干
    """

    def __init__(
        self,
        num_nodes,
        memory_dim=64,
        time_dim=16,
        edge_feature_dim=16,
        max_degree=1000,
        ode_tolerance=1e-3,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.ode_tolerance = ode_tolerance

        # 节点记忆
        self.memory_embedding = nn.Embedding(num_nodes + 1, memory_dim, padding_idx=num_nodes)
        nn.init.xavier_uniform_(self.memory_embedding.weight[:-1])  # padding 保留默认

        # 连续流动 GNN + ODE
        flow_gnn = DegreeBiasedGATLayer(
            memory_dim, memory_dim, heads=2, dropout=0.0, max_degree=max_degree
        )
        self.ode_func = ODEFunc(flow_gnn)

        # 跳变（事件更新）
        message_dim = 2 * memory_dim + edge_feature_dim + time_dim
        self.jump_gru = nn.GRUCell(message_dim, memory_dim)

        # 编码器
        self.time_encoder = nn.Linear(1, time_dim)
        self.edge_feature_encoder = nn.Linear(1, edge_feature_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(2 * memory_dim, memory_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(memory_dim, memory_dim // 2),
            nn.ReLU(),
            nn.Linear(memory_dim // 2, 1),
        )

        self.memory_norm = nn.LayerNorm(memory_dim)

    def initialize_memory(self):
        return self.memory_embedding.weight[:-1].clone()

    def evolve(self, memory, edges, dt):
        """Integrate on the historical support only. No silent solver fallbacks."""
        if dt < 0:
            raise ValueError("Time must not decrease")
        if dt == 0:
            return memory
        self.ode_func.set_graph_context(edges, len(memory))
        if edges.size(1) < 10:
            return memory * torch.exp(-self.ode_func.time_decay * dt)
        span = memory.new_tensor([0.0, dt])
        state = odeint(
            self.ode_func,
            memory,
            span,
            rtol=self.ode_tolerance,
            atol=self.ode_tolerance * 0.1,
            method="dopri5",
        )[-1]
        return self.memory_norm(state)

    def jump(self, memory, events):
        """Pool same-time endpoint updates computed from the same pre-event state."""
        u = torch.tensor([e.source for e in events], device=memory.device)
        v = torch.tensor([e.target for e in events], device=memory.device)
        index = torch.cat((u, v))
        x = memory[index]
        other = memory[torch.cat((v, u))]
        time = self.time_encoder(x.new_full((len(x), 1), events[0].time))
        feature = self.edge_feature_encoder(x.new_ones(len(x), 1))
        messages = torch.cat((other, x, feature, time), 1)
        new = self.jump_gru(messages, x)
        nodes, inv = torch.unique(index, return_inverse=True)
        pooled = x.new_zeros(len(nodes), self.memory_dim)
        pooled.index_add_(0, inv, new)
        return memory.index_copy(0, nodes, pooled / torch.bincount(inv)[:, None])

    def forward(self, memory, edges, dt, events):
        return self.jump(self.evolve(memory, edges, dt), events)

    def predict_edge(self, memory, src_nodes, dst_nodes):
        """边预测接口"""
        src_embeddings = memory[src_nodes]  # [B, D]
        dst_embeddings = memory[dst_nodes]  # [B, D]
        edge_features = torch.cat([src_embeddings, dst_embeddings], dim=1)  # [B, 2D]
        return self.decoder(edge_features).squeeze(-1)  # [B]

    def get_preferential_attachment_weights(self):
        """导出择优连接权重，便于可解释性分析"""
        g = self.ode_func.gnn
        return {
            "w_s": g.w_s.detach(),
            "w_t": g.w_t.detach(),
            "w_p": g.w_p.detach(),
            "degree_scale": g.degree_scale.detach(),
            "degree_bias": g.degree_bias.detach(),
        }
