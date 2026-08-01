import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class SubjectEmbedding(nn.Module):
    def __init__(self, num_subjects, d_model):
        super(SubjectEmbedding, self).__init__()
        self.subject_embedding = nn.Embedding(num_subjects, d_model)
        self.shared_embedding = nn.Parameter(torch.randn(1, d_model))  # Shared token for unknown subjects
        self.mask_embedding = nn.Parameter(torch.randn(1, d_model))  # Mask token embedding

    def forward(self, subject_ids):
        if subject_ids[0] is None or torch.any(subject_ids >= self.subject_embedding.num_embeddings):
            batch_size = subject_ids.size(0)
            return self.shared_embedding.expand(batch_size, 1, -1)
        else:
            return self.subject_embedding(subject_ids).unsqueeze(1)


class MultiScaleTemporalDynamicsEncoder(nn.Module):
    # Reference: "SeeEEG: Semantic-aware EEG-based Multi-Modal Retrieval-Augmented Generation for High-Fidelity Visual Brain Decoding"
    def __init__(self, num_channels, sampling_rate=250, num_scales=3, scale_shift=1):
        """
        Args:
            num_channels (int): 输入通道数 (C + S)，即电极数+区域数。
                                这一步不改变通道数，只处理时间维度。
            sampling_rate (int): EEG 采样率。
            num_scales (int): 分支数量 (M)。
        """
        super().__init__()
        assert 2**(num_scales + scale_shift - 1) <= sampling_rate, "采样率过低，无法支持指定的尺度数量。"
        self.num_scales = num_scales
        self.conv_branches = nn.ModuleList()

        # 1. 构建并行卷积分支 (Depthwise Conv1D)
        # 关键点: groups = in_channels = out_channels
        # 这样每个卷积核只负责一个通道的时间滤波，不进行通道间融合
        for m in range(scale_shift, num_scales + scale_shift):
            kernel_size = int(sampling_rate // (2**m))
            if kernel_size % 2 == 0:
                kernel_size += 1
            padding = kernel_size // 2
            
            self.conv_branches.append(
                nn.Conv1d(
                    in_channels=num_channels,
                    out_channels=num_channels, # 输出通道数保持不变
                    kernel_size=kernel_size,
                    padding=padding,
                    stride=1,
                    groups=num_channels # <--- 关键：深度卷积，独立处理每个通道
                )
            )

        # 2. 门控网络 (Gating Network)
        # 论文提到: MLP-based gating network dynamically assigns weights g_m
        # 这里的权重通常是基于全局上下文计算的，用于决定哪个时间尺度更重要
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.gate_mlp = nn.Sequential(
            nn.Linear(num_channels, num_channels // 2),
            nn.ReLU(),
            nn.Linear(num_channels // 2, num_scales),
            nn.Softmax(dim=1) # 保证 sum(g_m) = 1
        )

        # self.gate_mlp = nn.Sequential(
        #     nn.Linear(sampling_rate, sampling_rate // 2),
        #     nn.GELU(),
        #     nn.Linear(sampling_rate // 2, num_scales),
        #     nn.Softmax(dim=1) # 保证 sum(g_m) = 1
        # )

    def forward(self, x):
        """
        Args:
            x: (Batch, C+S, L)
        Returns:
            z_ms: (Batch, C+S, L) - 保持了空间维度，供后续 Transformer 使用
        """
        batch_size, channels, time_steps = x.shape

        # --- Step 1: 并行深度卷积 ---
        # branch_outputs shape: (Batch, C+S, L, M)
        branch_outputs = []
        for conv in self.conv_branches:
            out = conv(x)
            branch_outputs.append(out)
        branch_outputs = torch.stack(branch_outputs, dim=-1)

        # --- Step 2: 计算门控权重 ---
        # 提取全局特征用于决策
        pooled_x = self.gap(x).view(batch_size, -1) # (Batch, C+S)
        
        # 计算每个尺度的权重
        # 注意：这里有两种理解，一种是所有通道共享同一组尺度权重 (Batch, M)
        # 另一种是每个通道有自己的尺度权重 (Batch, C+S, M)。
        # 考虑到论文说 "assigns weights g_m to each convolution branch"，
        # 且为了计算效率和稳定性，通常是全通道共享的标量权重（SKNet 风格）。
        # 如果要精细到每个通道，MLP 输出层需要是 num_scales * num_channels。
        # 下面实现的是全通道共享权重（即整张图认为某个频率更重要）。
        
        # gates = self.gate_mlp(x).unsqueeze(2) # (Batch, C+S, 1, M)

        gates = self.gate_mlp(pooled_x)

        # --- Step 3: 加权融合 ---
        # 调整形状以广播: (Batch, 1, 1, M)
        gates_expanded = gates.view(batch_size, 1, 1, self.num_scales)
        
        # z_{i, ms} = Sum(g_{i,m} * Conv(E))
        z_ms = torch.sum(branch_outputs * gates_expanded, dim=-1)
        # z_ms = torch.sum(branch_outputs * gates, dim=-1)
        # z_ms = torch.sum(branch_outputs * gates, dim=-1) + x

        return z_ms

        
# class DataEmbedding(nn.Module):
#     def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1, num_subjects=None):
#         super(DataEmbedding, self).__init__()
#         self.value_embedding = nn.Linear(c_in, d_model)
#         self.position_embedding = PositionalEmbedding(d_model=d_model)
#         self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
#         self.dropout = nn.Dropout(p=dropout)
#         self.subject_embedding = SubjectEmbedding(num_subjects, d_model) if num_subjects is not None else None
#         self.mask_token = nn.Parameter(torch.randn(1, d_model))  # Mask token embedding

#     def forward(self, x, x_mark, subject_ids=None, mask=None):
#         if x_mark is None:
#             x = self.value_embedding(x) 
#         else:
#             x = self.value_embedding(x) + self.temporal_embedding(x_mark) + self.position_embedding(x)

#         if mask is not None:
#             x = x * (~mask.bool()) + self.mask_token * mask.float()

#         if self.subject_embedding is not None:
#             subject_emb = self.subject_embedding(subject_ids)  # (batch_size, 1, d_model)
#             x = torch.cat([subject_emb, x], dim=1)  # 在序列维度上拼接 (batch_size, seq_len + 1, d_model)

#         return self.dropout(x)

class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1, pos_embed=False, joint_train=False, num_subjects=None, multi_scale_encoder=False):
        super(DataEmbedding, self).__init__()
        self.multi_scale_encoder = multi_scale_encoder

        # if multi_scale_encoder:
        #     self.value_embedding = MultiScaleTemporalDynamicsEncoder(num_channels=63)

        if multi_scale_encoder:
            self.temporal_encoder = MultiScaleTemporalDynamicsEncoder(num_channels=63)

        if joint_train and num_subjects is not None:
            self.value_embedding = nn.ModuleDict({
                str(subject_id): nn.Linear(c_in, d_model) for subject_id in range(num_subjects)
            })
        else:
            self.value_embedding = nn.Linear(c_in, d_model)  # 如果没有指定subjects，则使用单一的value embedding

        # self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.pos_embed = None
        if pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(63, d_model))
            nn.init.uniform_(self.pos_embed, -0.02, 0.02)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)
        self.subject_embedding = SubjectEmbedding(num_subjects, d_model) if num_subjects is not None else None
        self.mask_token = nn.Parameter(torch.randn(1, d_model))  # Mask token embedding
        self.joint_train = joint_train

        # self.modality_embedding = nn.Parameter(torch.randn(1, d_model))  # Modality token embedding
        
    def forward(self, x, x_mark, subject_ids=None, mask=None):
        # if self.multi_scale_encoder:
        #     x = self.value_embedding(x)

        if self.multi_scale_encoder:
            x = self.temporal_encoder(x)

        if self.joint_train:
            # 使用针对每个subject的特定value embedding
            x = torch.stack([self.value_embedding[str(subject_id.item())](x[i]) for i, subject_id in enumerate(subject_ids)])
        else:
            x = self.value_embedding(x)

        if x_mark is not None:
            x = x + self.temporal_embedding(x_mark) + self.position_embedding(x)

        if mask is not None:
            x = x * (~mask.bool()) + self.mask_token * mask.float()

        if self.subject_embedding is not None:
            subject_emb = self.subject_embedding(subject_ids)  # (batch_size, 1, d_model)
            if self.pos_embed is not None:
                x = x + self.pos_embed.unsqueeze(0)  # 添加位置嵌入
            x = torch.cat([subject_emb, x], dim=1)  # 在序列维度上拼接 (batch_size, seq_len + 1, d_model)

        # 添加模态嵌入
        # if self.modality_embedding is not None:
        #     modality_emb = self.modality_embedding.expand(x.size(0), 1, -1)
        #     x = torch.cat([modality_emb, x], dim=1)  # 在序列维度上拼接 (batch_size, seq_len + 2, d_model)

        return self.dropout(x)


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)


class DataEmbedding_wo_pos(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars
