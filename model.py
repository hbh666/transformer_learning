"""
================================================================================
  Transformer 架构 —— 从零开始的简易实现（PyTorch）
  "Attention Is All You Need" (Vaswani et al., 2017)
================================================================================

本文件以教学为目的，逐个组件实现 Transformer，每个类都附有详细注释。
运行方式：python model.py （末尾有 demo）

核心组件一览：
  1. MultiHeadAttention  —— 多头自注意力
  2. PositionalEncoding   —— 位置编码
  3. FeedForward          —— 前馈网络
  4. EncoderLayer         —— 编码器层
  5. DecoderLayer         —— 解码器层
  6. Transformer          —— 完整模型
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
#  1. 多头自注意力 (Multi-Head Self-Attention)
# ============================================================================
class MultiHeadAttention(nn.Module):
    """
    注意力机制是 Transformer 的核心。

    直观理解：
      给定一个句子，每个词都要"看"句子中所有其他词，并根据相关性给它们打分，
    然后用这些分数对它们做加权平均——这样每个词的输出就融合了上下文信息。

    公式：
      Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    - Q (Query, 查询):  "我在找什么？"       ——当前词想要什么信息
    - K (Key, 键):      "我能提供什么？"     ——每个词能提供什么信息
    - V (Value, 值):    "我实际携带的内容"   ——每个词携带的真实信息

    多头机制：把 d_model 拆成 h 个"头"，每个头在不同子空间独立做注意力，
             最后拼起来再投影。这样模型能从多个角度理解语义。

    掩码 (mask) 有三种：
      - padding mask:    忽略 <pad> 位置
      - causal mask:     解码时防止看到未来词（自回归生成）
      - 两者可以结合
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.1):
        """
        参数:
            d_model: 模型总维度（必须能被 n_heads 整除）
            n_heads: 注意力头的数量
            dropout: 注意力权重的 dropout 概率
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头的维度

        # 将 Q、K、V 线性投影合并在一个大矩阵里，效率更高
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出投影：把多头的拼接结果映射回 d_model
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        query, key, value: (batch_size, seq_len, d_model)
        mask:              (batch_size, 1, seq_len, seq_len) 或可广播的形状

        返回: (batch_size, seq_len, d_model)
        """
        batch_size = query.size(0)

        # ---- 1. 线性投影 + 拆成多头 ----
        # 从 (B, L, d_model) 变成 (B, n_heads, L, d_k)
        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # ---- 2. 计算缩放点积注意力 ----
        # attention_scores: (B, n_heads, L_q, L_k)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 应用掩码（把不该注意的位置设为 -inf，softmax 后趋近 0）
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, float("-inf"))

        # softmax 得到注意力权重
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # ---- 3. 加权求和 ----
        # (B, n_heads, L_q, d_k)
        context = torch.matmul(attention_weights, V)

        # ---- 4. 拼接多头 + 输出投影 ----
        # 还原为 (B, L_q, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)

        return output


# ============================================================================
#  2. 位置编码 (Positional Encoding)
# ============================================================================
class PositionalEncoding(nn.Module):
    """
    Transformer 没有 RNN 那样的顺序结构，它是并行处理整个序列的。
    因此需要显式注入位置信息，告诉模型每个词在句子中的位置。

    这里使用正弦/余弦编码：
      PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    为什么用正弦/余弦？
      - 连续光滑，相邻位置编码相似
      - 任意位置偏移 k 都可以用线性函数表示，利于模型学习相对位置
      - 值域 [-1, 1]，数值稳定
    """

    def __init__(self, d_model: int = 512, max_len: int = 5000, dropout: float = 0.1):
        """
        参数:
            d_model: 编码维度（需与模型 d_model 一致）
            max_len: 支持的最大序列长度
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # 创建位置编码矩阵 (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # (max_len, 1)

        # div_term: 对不同维度使用不同频率，低维偏高、高维偏低
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # 偶数维用 sin，奇数维用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 注册为 buffer（不参与训练，但会随模型保存/加载）
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        返回: 加上位置编码后的张量，同形状
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ============================================================================
#  3. 前馈网络 (Position-wise Feed-Forward Network)
# ============================================================================
class FeedForward(nn.Module):
    """
    对每个位置独立应用的两层全连接网络（同一层内各位置共享参数）。

    公式: FFN(x) = ReLU(x @ W1 + b1) @ W2 + b2

    目的：给模型引入非线性变换能力，让每个位置的表示在注意力和 FFN
          交替中逐步抽象。
    """

    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1):
        """
        参数:
            d_model: 输入/输出维度
            d_ff:    隐藏层维度（论文中设为 4 * d_model = 2048）
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: (batch_size, seq_len, d_model) → 同形状"""
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================================
#  4. 编码器层 (Encoder Layer)
# ============================================================================
class EncoderLayer(nn.Module):
    """
    一个编码器层 = 多头自注意力 + 前馈网络，每个子层后跟 残差连接 & LayerNorm。

    残差连接 (Residual Connection):
      output = LayerNorm(x + Sublayer(x))
    这让梯度能直接流到浅层，允许堆叠很多层而不退化。
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        x:    (batch_size, seq_len, d_model) ——源语言嵌入 + 位置编码
        mask: padding mask
        """
        # 子层1: 自注意力 + 残差 + LayerNorm
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 子层2: FFN + 残差 + LayerNorm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


# ============================================================================
#  5. 解码器层 (Decoder Layer)
# ============================================================================
class DecoderLayer(nn.Module):
    """
    一个解码器层 = 遮罩自注意力 + 交叉注意力 + 前馈网络

    注意解码器有两个注意力子层：
      1. Masked Self-Attention:  看已生成的输出（用 causal mask 防窥未来）
      2. Cross-Attention:        看编码器的输出（Q 来自解码器，K,V 来自编码器）
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()

        # 遮罩自注意力：只看当前位置及之前的输出
        self.masked_self_attn = MultiHeadAttention(d_model, n_heads, dropout)

        # 交叉注意力：用解码器查询，去编码器输出中取信息
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)

        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # 三个 LayerNorm，对应三个子层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        x:               (batch_size, tgt_len, d_model) ——目标语言嵌入 + 位置编码
        encoder_output:  (batch_size, src_len, d_model) ——编码器最终输出
        src_mask:        源序列的 padding mask
        tgt_mask:        目标序列的 causal mask（下三角）
        """
        # ---- 子层1: 遮罩自注意力 ----
        attn_output = self.masked_self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # ---- 子层2: 交叉注意力（Q=x解码器, K,V=encoder_output编码器） ----
        cross_output = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_output))

        # ---- 子层3: 前馈网络 ----
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x


# ============================================================================
#  6. 完整 Transformer 模型
# ============================================================================
class Transformer(nn.Module):
    """
    把编码器栈、解码器栈串起来，加上输入/输出嵌入和最后的分类头。

    结构（简化视角）:
      输入 → Embedding + PositionalEncoding
          → [EncoderLayer × N]  → 编码器输出
          → [DecoderLayer × N]  → 解码器输出
          → Linear + Softmax    → 预测概率
    """

    def __init__(
        self,
        src_vocab_size: int,    # 源语言词表大小
        tgt_vocab_size: int,    # 目标语言词表大小
        d_model: int = 512,
        n_heads: int = 8,
        n_encoder_layers: int = 6,
        n_decoder_layers: int = 6,
        d_ff: int = 2048,
        max_len: int = 5000,
        dropout: float = 0.1,
        pad_idx: int = 0,       # <pad> token 的索引
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx

        # ---- 嵌入层 ----
        # 源语言和目标语言可以共享词表，也可以不共享
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 论文中 embedding 权重会乘以 sqrt(d_model)
        self.scale = math.sqrt(d_model)

        # ---- 位置编码 ----
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # ---- 编码器栈 ----
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_encoder_layers)
        ])

        # ---- 解码器栈 ----
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_decoder_layers)
        ])

        # ---- 输出层 ----
        self.output_linear = nn.Linear(d_model, tgt_vocab_size)

        # 参数初始化
        self._init_parameters()

    def _init_parameters(self):
        """Xavier 初始化，帮助梯度稳定传播"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # ------------------------------------------------------------------
    # 工具方法：生成掩码
    # ------------------------------------------------------------------
    def make_src_mask(self, src):
        """
        源序列 padding mask: 形状 (B, 1, 1, src_len)
        值为 1 表示"可以注意"，0 表示"忽略"
        """
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, src_len)

    def make_tgt_mask(self, tgt):
        """
        目标序列 mask = padding mask & causal mask
        形状 (B, 1, tgt_len, tgt_len)
        """
        batch_size, tgt_len = tgt.shape
        # 下三角矩阵（含对角线），即 causal mask
        causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).bool()
        # padding mask
        pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, tgt_len)
        # 两者叠加
        return causal_mask & pad_mask  # 广播: (1, tgt_len, tgt_len) & (B, 1, 1, tgt_len)

    # ------------------------------------------------------------------
    # 前向传播
    # ------------------------------------------------------------------
    def forward(self, src, tgt):
        """
        训练时的前向传播（使用 teacher forcing）

        src: (batch_size, src_len) ——源语言 token ID 序列
        tgt: (batch_size, tgt_len) ——目标语言 token ID 序列

        返回: (batch_size, tgt_len, tgt_vocab_size) ——每个位置的词表概率分布
        """
        # ---- 生成掩码 ----
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)

        # ---- 编码器 ----
        # 嵌入 + 缩放 + 位置编码
        src_emb = self.src_embedding(src) * self.scale
        src_emb = self.positional_encoding(src_emb)

        encoder_output = src_emb
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, src_mask)

        # ---- 解码器 ----
        tgt_emb = self.tgt_embedding(tgt) * self.scale
        tgt_emb = self.positional_encoding(tgt_emb)

        decoder_output = tgt_emb
        for layer in self.decoder_layers:
            decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)

        # ---- 输出映射 ----
        logits = self.output_linear(decoder_output)  # (B, tgt_len, vocab_size)

        return logits

    # ------------------------------------------------------------------
    # 推理（贪婪解码）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def greedy_decode(
        self, src, max_len: int = 100, bos_idx: int = 1, eos_idx: int = 2
    ):
        """
        逐词生成翻译结果。

        src:     (1, src_len) ——单条源语言序列
        max_len: 最大生成长度
        bos_idx: <bos> 起始符索引
        eos_idx: <eos> 结束符索引
        """
        self.eval()

        # ---- 编码器：只跑一次 ----
        src_mask = self.make_src_mask(src)
        src_emb = self.src_embedding(src) * self.scale
        src_emb = self.positional_encoding(src_emb)
        encoder_output = src_emb
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, src_mask)

        # ---- 解码器：逐词生成 ----
        generated = [bos_idx]

        for _ in range(max_len - 1):
            # 当前已生成的序列
            tgt = torch.tensor([generated], device=src.device)  # (1, cur_len)
            tgt_mask = self.make_tgt_mask(tgt)

            tgt_emb = self.tgt_embedding(tgt) * self.scale
            tgt_emb = self.positional_encoding(tgt_emb)
            decoder_output = tgt_emb
            for layer in self.decoder_layers:
                decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)

            # 取最后一个位置的 logits 预测下一个 token
            logits = self.output_linear(decoder_output)  # (1, cur_len, vocab_size)
            next_token = logits[:, -1, :].argmax(dim=-1).item()  # 贪婪选择

            generated.append(next_token)

            if next_token == eos_idx:
                break

        return generated


# ============================================================================
#  7. Demo: 用一个简单的复制任务展示模型能正常学习
# ============================================================================
def demo():
    """
    用一个很小的 Transformer 在"数字反转/复制"任务上测试。
    这只是验证代码能跑通并收敛，不代表训练了一个有用的模型。
    """
    print("=" * 60)
    print("  Transformer Demo —— 简易复制任务")
    print("=" * 60)

    # ---- 超参数（用小模型加速 demo） ----
    VOCAB_SIZE = 20     # 小词表
    D_MODEL = 128
    N_HEADS = 4
    N_LAYERS = 2
    D_FF = 256
    MAX_LEN = 15
    BATCH_SIZE = 32
    EPOCHS = 800
    PAD_IDX = 0
    BOS_IDX = 1
    EOS_IDX = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  使用设备: {device}")

    # ---- 构建模型 ----
    model = Transformer(
        src_vocab_size=VOCAB_SIZE,
        tgt_vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_encoder_layers=N_LAYERS,
        n_decoder_layers=N_LAYERS,
        d_ff=D_FF,
        max_len=MAX_LEN,
        dropout=0.1,
        pad_idx=PAD_IDX,
    ).to(device)

    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ---- 生成训练数据：输入 = [BOS, x, EOS], 输出 = [BOS, reverse(x), EOS] ----
    def generate_batch(batch_size):
        """生成随机序列对（反转任务）"""
        lengths = torch.randint(3, MAX_LEN - 1, (batch_size,))
        src = torch.full((batch_size, MAX_LEN), PAD_IDX, dtype=torch.long)
        tgt = torch.full((batch_size, MAX_LEN), PAD_IDX, dtype=torch.long)

        for i in range(batch_size):
            seq = torch.randint(3, VOCAB_SIZE, (lengths[i],))  # 随机 token
            src[i, 0] = BOS_IDX
            src[i, 1 : 1 + len(seq)] = seq
            src[i, 1 + len(seq)] = EOS_IDX

            tgt[i, 0] = BOS_IDX
            tgt[i, 1 : 1 + len(seq)] = seq.flip(0)  # 反转
            tgt[i, 1 + len(seq)] = EOS_IDX

        return src.to(device), tgt.to(device)

    # ---- 训练 ----
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        src, tgt = generate_batch(BATCH_SIZE)

        # 输入给解码器的是 tgt[:-1]（去掉最后一个），预测目标是 tgt[1:]（去掉第一个）
        logits = model(src, tgt[:, :-1])
        # logits: (B, tgt_len-1, vocab_size)
        labels = tgt[:, 1:]  # (B, tgt_len-1)

        loss = criterion(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 40 == 0:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  |  Loss: {loss.item():.4f}")

    # ---- 测试推理 ----
    print("\n  测试推理（数值反转）:")
    model.eval()
    src_test, tgt_test = generate_batch(3)

    for i in range(3):
        src_seq = src_test[i].tolist()
        gold_seq = tgt_test[i].tolist()
        pred = model.greedy_decode(src_test[i:i+1], max_len=MAX_LEN, bos_idx=BOS_IDX, eos_idx=EOS_IDX)

        # 清理显示（去掉 pad、bos、eos）
        src_tokens = [t for t in src_seq if t not in (PAD_IDX, BOS_IDX, EOS_IDX)]
        gold_tokens = [t for t in gold_seq if t not in (PAD_IDX, BOS_IDX, EOS_IDX)]
        pred_tokens = [t for t in pred if t not in (PAD_IDX, BOS_IDX, EOS_IDX)]

        print(f"    输入: {src_tokens}")
        print(f"    期望: {gold_tokens}")
        print(f"    预测: {pred_tokens}")
        match = "✓" if pred_tokens == gold_tokens else "✗"
        print(f"    结果: {match}\n")

    print("=" * 60)
    print("  Demo 完成！")
    print("=" * 60)


if __name__ == "__main__":
    demo()
