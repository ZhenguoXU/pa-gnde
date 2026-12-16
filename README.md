# PA-GNDE · Continuous-time graph representation learning

[![CPU checks](https://github.com/chrisxu003/pa-gnde/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/pa-gnde/actions/workflows/test.yml)

只训练一次事件预测模型，冻结编码器与解码器，再检验即时连边、固定时间窗连边和未来节点活跃度排序三个任务。

Continuous-time node representations with degree-biased graph attention and event updates.

[核心模型](src/pa_gnde/dynamic_gnde.py) · [实验实现](src/pa_gnde/study.py) · [复验指南](REPRODUCE.md) · [基础示例](QUICKSTART.md) · [关键测试](tests/test_transfer.py)

## 连续时间动态图编码器的三任务复用

**CollegeMsg**

使用 CollegeMsg 开头的 150 条非自环事件，89 个节点，训练、验证和测试分别为 97、23、30 条事件。每个种子有 13 个可评估的完整未来窗口。下表是当前实现的独立实验结果，训练 4 轮，使用 7、19、42 三个种子。数值为跨种子均值和总体标准差。

| 指标 | 均值 | 标准差 |
| --- | ---: | ---: |
| 即时 ROC-AUC | 0.7181 | 0.0311 |
| 历史频次即时 ROC-AUC | 0.5978 | 0.0300 |
| 固定窗口 ROC-AUC | 0.7024 | 0.0611 |
| 历史频次窗口 ROC-AUC | 0.6119 | 0.0000 |
| 固定窗口 AP | 0.0031 | 0.0020 |
| 历史频次窗口 AP | 0.0203 | 0.0000 |
| 活跃度 NDCG@50 | 0.4419 | 0.0335 |
| 历史频次 NDCG@50 | 0.4012 | 0.0000 |

模型在这个时间前缀的两项 AUC 和活跃度排序上高于历史频次，固定窗口 AP 则低于对照。窗口任务包含全部候选对，正例非常稀少，必须结合 AP 解读。每个锚点枚举节点对的成本为节点数平方，大图宜按时间前缀验证。

[查看逐种子记录](benchmarks/case.json) · [数据要求与评估口径](REPRODUCE.md)

## 从安装到复验

在仓库根目录使用干净的 Python 3.11 虚拟环境。以下命令使用带不规则时间间隔的合成交互流，无需下载研究数据。四轮短训练用于检查数值可复现性。上表的实际数据实验另见[完整命令](REPRODUCE.md)。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m pa_gnde.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m pa_gnde.research --out outputs/reference --verify
```

训练保存每个种子的模型与 `report.json`。最后一条命令在新进程中加载检查点，重新计算评估结果，发生偏差时以非零状态退出。要与已提交的[数值基准](benchmarks/reference.json)核对，可在最后一条命令末尾加 `--reference benchmarks/reference.json`。

## 研究范围

此处记录本仓库的评估协议和本次 CPU 实验。原始研究数据、历史权重与整套论文对照实验未随仓库分发。
