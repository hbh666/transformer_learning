# Transformer 架构学习

基于论文 ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) 的简易 PyTorch 实现。

## 文件结构

```
transformer/
├── model.py     # 完整 Transformer 实现 + Demo
└── README.md    # 本文件
```

## 核心组件

| 组件 | 文件位置 | 作用 |
|------|---------|------|
| **MultiHeadAttention** | `model.py` 开头 | 多头自注意力：让每个词"关注"序列中的所有词 |
| **PositionalEncoding** | `model.py` | 位置编码：注入位置信息（正弦/余弦） |
| **FeedForward** | `model.py` | 位置级前馈网络：非线性变换 |
| **EncoderLayer** | `model.py` | 编码器层：自注意力 + FFN + 残差 + LayerNorm |
| **DecoderLayer** | `model.py` | 解码器层：遮罩自注意力 + 交叉注意力 + FFN |
| **Transformer** | `model.py` | 完整模型：嵌入 → 编码器栈 → 解码器栈 → 输出 |

## 架构图（简化）

```
输入 (Input)
    │
    ├── Embedding + Positional Encoding
    │
    ▼
┌─────────────────────────────┐
│  Encoder Layer × N          │
│  ┌───────────────────────┐  │
│  │ Multi-Head Attention  │  │
│  │   ↓ + Residual + LN   │  │
│  │ Feed-Forward Network  │  │
│  │   ↓ + Residual + LN   │  │
│  └───────────────────────┘  │
└──────────┬──────────────────┘
           │ encoder_output
           ▼
┌──────────────────────────────┐
│  Decoder Layer × N           │
│  ┌────────────────────────┐  │
│  │ Masked Multi-Head Attn │  │
│  │   ↓ + Residual + LN    │  │
│  │ Cross Multi-Head Attn  │  │  ← Q=decoder, K,V=encoder
│  │   ↓ + Residual + LN    │  │
│  │ Feed-Forward Network   │  │
│  │   ↓ + Residual + LN    │  │
│  └────────────────────────┘  │
└──────────┬───────────────────┘
           ▼
    Linear + Softmax
           │
           ▼
    输出概率分布
```

## 快速运行

```bash
# 需要先安装 PyTorch
pip install torch

# 运行 demo（复制/反转任务，验证模型能训练）
python model.py
```

Demo 会：
1. 构建一个小型 Transformer（约 30 万参数）
2. 在"数字序列反转"任务上训练 200 步
3. 展示推理结果

## 关键概念速查

- **自注意力 (Self-Attention)**: 序列中每个位置都和其他所有位置计算相关性，加权聚合信息
- **多头 (Multi-Head)**: 把注意力拆成多个子空间并行计算，让模型关注不同层面的关系
- **位置编码 (Positional Encoding)**: 用正弦/余弦函数给序列注入位置信息——因为没有 RNN，模型本身感知不到顺序
- **残差连接 (Residual)**: `x + Sublayer(x)`，让梯度畅通无阻地流到浅层
- **LayerNorm**: 在特征维度做归一化，稳定训练
- **Teacher Forcing**: 训练时解码器直接使用真实目标序列作为输入（而非自己上一轮预测的结果）
