# PA-GNDE · Continuous-time graph representation learning

在不等间隔的交互之间连续演化节点状态。每次新事件到达时先预测，再更新两个端点的记忆，并导出指定时间截面的表示。

Continuous-time node representations with degree-biased graph attention and event updates.

[![CPU checks](https://github.com/chrisxu003/pa-gnde/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/pa-gnde/actions/workflows/test.yml)

## 快速运行

在仓库根目录使用 Python 3.11 虚拟环境。以下命令安装 CPU 版 PyTorch，运行示例并执行测试。无需下载研究数据或预训练权重。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pa_gnde --input examples/events.csv --epochs 2 --output outputs/train.json
python -m pytest -q
```

## 一条事件如何改变图

1. [历史图](src/pa_gnde/model.py) 将已发生的交互去重、移除自环、补齐反向边，按不同邻居数计算节点度。
2. 连续演化阶段使用带度偏置的图注意力构造微分方程，采用 `torchdiffeq` 的 Dormand–Prince 求解器。示例在历史图少于两条不同的无向边时采用衰减分支。
3. [事件回放](src/pa_gnde/experiment.py) 先对真实目标和一个替代目标评分，再用时间、事件特征和双方记忆执行 GRU 更新。当前边从下一次演化开始生效。

## 数据与表示导出

[示例 CSV](examples/events.csv) 包含 6 个节点和 20 条不等间隔事件。`source,target` 为从 0 开始的连续整数编号，两端须不同。`time` 要求非负且严格递增。可选的 `value` 是单维事件特征，默认为 1。至少需要 3 个节点和 5 条事件。请先将原始时间戳转换为从起点算起的合理时间单位。

| 参数 | 导出的状态 | 适用场景 |
| --- | --- | --- |
| `--snapshot train` | 仅回放前 70% 事件，默认设置 | 冻结节点表示后评估后续任务 |
| `--snapshot end` | 已吸收所有观测事件 | 离线分析与后续新事件处理 |

输出 JSON 的 `time` 记录最后一条已吸收事件的时刻，`embeddings` 每行对应一个节点。示例输出 6 个 12 维向量。输出文件禁止覆盖。省略 `--output` 只打印评估结果。

## 评估口径

节点集合预先给定。训练使用配对二分类，按每 8 条交互截断梯度。测试在线回放最后 30% 的交互。`pairwise_accuracy` 计算真实目标得分高于随机替代目标的比例，平分记半分。替代目标排除本次事件的两个端点。

示例聚焦编码器和事件级预测。逐事件求解适用于小规模验证，长序列的运行成本随历史图增长。示例分数只用于检查当前实现的行为。
