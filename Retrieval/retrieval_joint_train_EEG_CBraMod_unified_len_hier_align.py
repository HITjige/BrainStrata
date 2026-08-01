import os
import sys
sys.path.append("..")

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

os.environ["WANDB_API_KEY"] = ""
os.environ["WANDB_MODE"] = 'offline'

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from eegdatasets_joint_subjects import EEGDataset, cfg

from einops.layers.torch import Rearrange

from torch.utils.data import DataLoader
import random
from util import wandb_logger, seed_everything, update_configs, plot_tsne, generate_mask, get_filtered_parameter_count
from torch import Tensor
import itertools
import re
from subject_layers.Transformer_EncDec import Encoder, EncoderLayer
from subject_layers.SelfAttention_Family import FullAttention, AttentionLayer
import numpy as np
from loss import ClipLoss, get_frequency_domain_loss, get_pcc
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
import copy

from model_utils.criss_cross_transformer import TransformerEncoderLayer, TransformerEncoder


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=128, target_len=60):
        super().__init__()
        # Revised from ShallowNet
        self.tsconv = nn.Sequential(
            # nn.Conv2d(1, emb_size, (1, 25), stride=(1, 1)),
            # nn.AvgPool2d((1, 51), (1, 5)),
            nn.Conv2d(1, emb_size, (1, 26), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.Conv2d(emb_size, emb_size, (target_len, 1), stride=(1, 1)),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.Dropout(0.25),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(emb_size, emb_size, (1, 1), stride=(1, 1)),  
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        # b, _, _, _ = x.shape
        x = x.unsqueeze(1)     
        # print("x", x.shape)   
        x = self.tsconv(x)
        # print("tsconv", x.shape)   
        x = self.projection(x)
        # print("projection", x.shape)  
        return x


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x


class Enc_eeg(nn.Sequential):
    def __init__(self, emb_size=40, target_len=60, **kwargs):
        super().__init__(
            PatchEmbedding(emb_size, target_len),
            FlattenHead()
        )

        
class Proj_eeg(nn.Sequential):
    def __init__(self, embedding_dim=37 * 64, proj_dim=1024, drop_proj=0.25):
        super().__init__(
            nn.Linear(embedding_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
        )


class PatchEncoder(nn.Module):
    def __init__(self, in_channels, d_model, seq_len, patch_size, pos_embed=True, num_subjects=10, joint_train=True, mask=False):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.pos_embed = pos_embed
        self.joint_train = joint_train
        self.mask = mask
        if pos_embed:
            self.temporal_positional_encoding = nn.Parameter(torch.randn(seq_len // patch_size, d_model))
            self.spatial_positional_encoding = nn.Parameter(torch.randn(in_channels, d_model))

        if joint_train and num_subjects is not None:
            self.proj_in = nn.ModuleDict({
                str(subject_id): nn.Linear(patch_size, d_model) for subject_id in range(num_subjects)
            })
        else:
            self.proj_in = nn.Linear(patch_size, d_model)

        if mask:
            self.mask_encoding = nn.Parameter(torch.zeros(patch_size), requires_grad=False)

    def forward(self, x, subject_ids, mask=None):
        bz, ch_num, patch_num, patch_size = x.shape

        if mask is not None:
            x[mask == 1] = self.mask_encoding

        if self.joint_train:
            x = torch.stack([self.proj_in[str(subject_id.item())](x[i]) for i, subject_id in enumerate(subject_ids)])
        else:
            x = self.proj_in(x)  # (bz, ch_num, patch_num, d_model)

        if self.pos_embed:
            x = x + self.temporal_positional_encoding.unsqueeze(0).unsqueeze(1) + self.spatial_positional_encoding.unsqueeze(0).unsqueeze(2)

        return x


class BackWardSolution(nn.Module):
    def __init__(self, target_len, n_dim, n_head, dropout=0.):
        super().__init__()
        assert n_dim % n_head == 0
        self.n_dim = n_dim
        self.n_head = n_head
        self.dropout = dropout
        self.target_len = target_len
        self.k = nn.Linear(n_dim, n_dim)
        self.v = nn.Linear(n_dim, n_dim)
        self.proj = nn.Linear(n_dim, n_dim)
        self.neuros = nn.Parameter(torch.randn(target_len, n_dim))
        self.neuros_pos_embed = nn.Parameter(torch.zeros(target_len, n_dim))
        nn.init.uniform_(self.neuros_pos_embed, -0.02, 0.02)
        self.norm = nn.LayerNorm(n_dim)

    def forward(self, k: torch.Tensor, x: torch.Tensor, training: bool=False):
        neuros = self.neuros.unsqueeze(0).expand(x.size(0), -1, -1)
        neuros = neuros + self.neuros_pos_embed.unsqueeze(0)
        B, N_q, _ = neuros.shape
        q = rearrange(neuros, "B T (H D) -> B H T D", H=self.n_head)
        k = rearrange(self.k(k), "B T (H D) -> B H T D", H=self.n_head)
        v = rearrange(self.v(x), "B T (H D) -> B H T D", H=self.n_head)
        dropout_p = self.dropout if training else 0.0
        output = (
            F.scaled_dot_product_attention(
                query=q, key=k, value=v, dropout_p=dropout_p, is_causal=False
            )
            .transpose(1, 2)
            .contiguous()
        )
        output = output.view(B, N_q, -1)
        output = self.proj(output)
        output = self.norm(output)
        return output


class ForwardSolution(nn.Module):
    def __init__(self, n_dim, n_head, dropout=0.):
        super().__init__()
        assert n_dim % n_head == 0
        self.n_dim = n_dim
        self.n_head = n_head
        self.dropout = dropout
        self.kv = nn.Linear(n_dim, 2 * n_dim)
        self.proj = nn.Linear(n_dim, n_dim)
        self.norm = nn.LayerNorm(n_dim)

    def forward(self, eeg_embedding: torch.Tensor, neurons: torch.Tensor, training: bool=False):
        B, C, _ = eeg_embedding.shape
        kv = self.kv(neurons)
        k, v = torch.split(kv, split_size_or_sections=self.n_dim, dim=-1)
        q = rearrange(eeg_embedding, "B T (H D) -> B H T D", H=self.n_head)
        k = rearrange(k, "B T (H D) -> B H T D", H=self.n_head)
        v = rearrange(v, "B T (H D) -> B H T D", H=self.n_head)
        dropout_p = self.dropout if training else 0.0
        output = (
            F.scaled_dot_product_attention(
                query=q, key=k, value=v, dropout_p=dropout_p, is_causal=False
            )
            .transpose(1, 2)
            .contiguous()
        )
        output = output.view(B, C, -1)
        output = self.proj(output)
        return self.norm(output)


class InterpolateConvUpsampler(nn.Module):
    """
    一个先插值放大，再用卷积细化特征的上采样模块。
    """
    def __init__(self, feature_dim, output_seq_len, mode='linear'):
        super().__init__()
        self.output_seq_len = output_seq_len
        self.mode = mode
        
        # 定义可学习的卷积层
        # 使用与输入通道数相同的卷积，只学习空间/时间模式
        self.res_conv = ResidualAdd(
            nn.Conv1d(
                in_channels=feature_dim, 
                out_channels=feature_dim, 
                kernel_size=3, 
                padding=1 # padding=1 保持序列长度不变
            )
        )
        self.norm = nn.LayerNorm(feature_dim) # 在特征维度上做归一化

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入张量，形状为 (Batch, Seq_len, Dim)。
        
        Returns:
            torch.Tensor: 上采样并细化后的张量，形状为 (Batch, output_seq_len, Dim)。
        """
        # 1. 调整维度: (B, S, D) -> (B, D, S)
        x = x[:, 1:]
        x_permuted = x.permute(0, 2, 1)
        
        # 2. 先用F.interpolate放大
        upsampled_permuted = F.interpolate(
            x_permuted, 
            size=self.output_seq_len, 
            mode=self.mode, 
            align_corners=False
        )
        
        # 3. 再通过卷积块学习和细化
        # 残差连接可以使训练更稳定
        x_conv = self.res_conv(upsampled_permuted)
        
        # 4. 还原维度: (B, D, S_out) -> (B, S_out, D)
        x_out = x_conv.permute(0, 2, 1)
        
        # 在最终输出前进行LayerNorm
        x_out = self.norm(x_out)
        
        return x_out


class GatedAttentionPooler(nn.Module):
    """
    使用门控注意力机制将时间序列 (t, d) 压缩为单个向量 (d)。
    """
    def __init__(self, dim, bottleneck_dim=128):
        super().__init__()
        
        # 门控网络 (Gating Network)
        # 它的任务是为每个时间步的token生成一个标量注意力分数
        # 输入是每个token的特征 (d)，输出是一个标量
        self.gating_network = nn.Sequential(
            nn.Linear(dim, bottleneck_dim),
            nn.Tanh(), # Tanh激活函数，输出在(-1, 1)
            nn.Linear(bottleneck_dim, 1)
        )
        
        # （可选）一个特征变换网络，在计算注意力之前对特征进行一次变换
        # 这可以增加模型的表达能力，类似于注意力机制中的Value变换
        self.feature_transform = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU()
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入的时间序列特征，形状为 (batch, seq_len, dim)。
                              在你的例子中，是 (b*c, t, d)。
        
        Returns:
            torch.Tensor: 压缩后的特征向量，形状为 (batch, dim)。
        """
        # 1. (可选) 对特征进行非线性变换
        transformed_features = self.feature_transform(x) # (batch, seq_len, dim)
        
        # 2. 通过门控网络计算每个token的注意力分数
        attention_scores = self.gating_network(x) # (batch, seq_len, 1)
        
        # 3. 使用Softmax将分数转换为权重分布
        # 在序列长度维度 (dim=1) 上进行softmax
        attention_weights = F.softmax(attention_scores, dim=1) # (batch, seq_len, 1)
        
        # 4. 使用注意力权重对变换后的特征进行加权求和
        # 我们希望将 (batch, seq_len, dim) 和 (batch, seq_len, 1) 相乘并求和
        # 可以通过广播机制实现
        # (batch, seq_len, dim) * (batch, seq_len, 1) -> (batch, seq_len, dim)
        # 然后在 seq_len 维度上求和
        context_vector = torch.sum(transformed_features * attention_weights, dim=1) # (batch, dim)
        
        return context_vector


class Config:
    def __init__(self, depth=1):  # 新增depth参数，默认为1
        self.task_name = 'classification'  # Example task name
        self.seq_len = 500                      # Sequence length
        self.pred_len = 500                     # Prediction length
        self.output_attention = False          # Whether to output attention weights
        self.d_model = 256                     # Model dimension
        self.embed = 'timeF'                   # Time encoding method
        self.freq = 'h'                        # Time frequency
        self.dropout = 0.25             # Dropout ratio
        self.factor = 1                        # Attention scaling factor
        self.n_heads = 4                       # Number of attention heads
        self.e_layers = 1                     # Number of encoder layers
        self.d_ff = 256                   # Feedforward network dimension
        self.activation = 'gelu'               # Activation function
        self.enc_in = 63                        # Encoder input dimension (example value)
        self.patch_size = 25                     # Patch size
        self.dual_branch = False               # Whether to use dual branch
        self.num_register_tokens = 0          # Number of register tokens
        self.moe = False
        self.pos_embed = True
        self.fusion_branch = False
        self.fusion_mode = "add"
        self.ema_decay = 0.99
        self.num_concepts = 1654
        self.latent_dim = 1024
        self.target_len = 23
        self.mask = False
        self.mask_ratio = 0.5
        self.align_img_feature_dim = 1280


class TSSAR(nn.Module):
    """
    Temporal-Spatial self-attention representation (TSSAR) module
    Paper link: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10285039
    """
    def __init__(self, sequence_length=500, num_subjects=10, joint_train=False, configs=None):
        super(TSSAR, self).__init__()
        default_config = Config()
        self.use_fmri_model_proj = (hasattr(configs, "fmri_ckpt_path") and configs.fmri_ckpt_path is not None) if configs is not None else False
        self.use_meg_model_proj = (hasattr(configs, "meg_ckpt_path") and configs.meg_ckpt_path is not None) if configs is not None else False
        if configs is not None:
            update_configs(configs, default_config)
        self.joint_train = joint_train
        self.enc_eeg = Enc_eeg(emb_size=64, target_len=default_config.target_len)
        self.proj_eeg = Proj_eeg()

        if self.use_fmri_model_proj:
            from retrieval_joint_train_fMRI_medformer_rerank_roi_patch_hier_align import ATMS as fMRIEncoder, Config as fMRIConfig
            fMRI_config = fMRIConfig()
            self.fmri_model = fMRIEncoder(joint_train=True, num_subjects=3, configs=fMRI_config)
            fmri_ckpt_path = configs.fmri_ckpt_path
            if os.path.exists(fmri_ckpt_path):
                print(f"Loading fMRI model from {fmri_ckpt_path}")
                self.fmri_model.load_state_dict(torch.load(fmri_ckpt_path), strict=True)
        elif self.use_meg_model_proj:
            from retrieval_joint_train_MEG_CBraMod_unified_len_hier_align import TSSAR as MEGEncoder, Config as MEGConfig
            MEG_config = MEGConfig()
            self.meg_model = MEGEncoder(joint_train=True, num_subjects=4, configs=MEG_config)
            meg_ckpt_path = configs.meg_ckpt_path
            if os.path.exists(meg_ckpt_path):
                print(f"Loading MEG model from {meg_ckpt_path}")
                self.meg_model.load_state_dict(torch.load(meg_ckpt_path), strict=True)

        if sequence_length % default_config.patch_size != 0:
            raise ValueError(f"Sequence length {sequence_length} must be divisible by patch size {default_config.patch_size}.")

        self.patch_size = default_config.patch_size
        self.d_model = default_config.d_model
        self.enc_in = default_config.enc_in
        self.seq_len = default_config.seq_len
        self.fusion_mode = default_config.fusion_mode
        self.latent_dim = default_config.latent_dim
        self.mask = default_config.mask
        self.mask_ratio = default_config.mask_ratio

        self.target_len = default_config.target_len
        self.init_len = self.enc_in
        print(f"Initial length: {self.init_len}, Target length after downsampling: {self.target_len}")

        self.t = self.seq_len // self.patch_size
        configs.wo_loss_recon = getattr(configs, "wo_loss_recon", True)
        self.patch_encoder = PatchEncoder(self.enc_in, self.d_model, self.seq_len, self.patch_size, pos_embed=default_config.pos_embed, 
                                          num_subjects=num_subjects, joint_train=joint_train and configs.wo_loss_recon, mask=self.mask)
        encoder_layer = TransformerEncoderLayer(
            d_model=self.d_model, nhead=default_config.n_heads, dim_feedforward=default_config.d_ff, batch_first=True, norm_first=True,
            activation=F.gelu
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=default_config.e_layers, enable_nested_tensor=False, pos_embed=True)

        self.backward_solution = BackWardSolution(target_len=self.target_len, n_dim=self.d_model, n_head=default_config.n_heads, dropout=default_config.dropout)

        self.forward_solution = ForwardSolution(n_dim=self.d_model, n_head=default_config.n_heads, dropout=default_config.dropout)

        self.decoder = TransformerEncoder(encoder_layer, num_layers=default_config.e_layers, enable_nested_tensor=False)

        self.proj_out = nn.Linear(self.d_model, self.patch_size)

        self.temporal_compresser = GatedAttentionPooler(dim=self.d_model, bottleneck_dim=128)

        self.self_attn_layer = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, default_config.factor, attention_dropout=default_config.dropout, output_attention=default_config.output_attention),
                        default_config.d_model, default_config.n_heads
                    ),
                    default_config.d_model,
                    default_config.d_ff,
                    dropout=default_config.dropout,
                    activation=default_config.activation,
                    moe=default_config.moe
                ) for l in range(default_config.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(default_config.d_model)
        )

        self.fusion_branch = default_config.fusion_branch
        if self.fusion_branch:
            self.adapter = copy.deepcopy(self.proj_eeg)  # For fusion, we use the same proj encoder

        if self.fusion_mode == "concat":
            self.fusion_proj = nn.Sequential(
                nn.Linear(self.latent_dim * 2, self.latent_dim),
                ResidualAdd(nn.Sequential(
                    nn.GELU(),
                    nn.Linear(self.latent_dim, self.latent_dim),
                    nn.Dropout(0.2),
                )),
                nn.LayerNorm(self.latent_dim)
            )
        elif self.fusion_mode == "gating":
            self.gate_layer = nn.Sequential(
                nn.Linear(self.latent_dim * 2, self.latent_dim),
                nn.Sigmoid()
            )
        elif self.fusion_mode == "gating_uni_dim":
            self.gate_layer = nn.Sequential(
                nn.Linear(self.latent_dim * 2, 1),
                nn.Sigmoid()
            )

        self.ema_decay = default_config.ema_decay
        self.num_concepts = default_config.num_concepts

        self.low_proj = nn.Linear(default_config.align_img_feature_dim, self.d_model)
        self.high_proj = nn.Linear(default_config.align_img_feature_dim, self.d_model)
        
        self.low_layer = nn.Linear(self.d_model, self.d_model)
        self.high_layer = nn.Linear(self.d_model, self.d_model)
        nn.init.zeros_(self.low_layer.weight)
        nn.init.zeros_(self.low_layer.bias)
        nn.init.zeros_(self.high_layer.weight)
        nn.init.zeros_(self.high_layer.bias)

        self.wo_low_level = configs.wo_low_level if hasattr(configs, "wo_low_level") else False
        self.wo_high_level = configs.wo_high_level if hasattr(configs, "wo_high_level") else False

        # 原型记忆库，可以是一个nn.Embedding层，但我们手动更新它
        # register_buffer使其成为模型状态的一部分，但不参与梯度更新
        self.register_buffer("prototypes", torch.randn(self.num_concepts, self.latent_dim))

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
         
    def forward(self, x, subject_ids, do_proj=False, training=False):
        # x = F.pad(x, (0, 256 - self.seq_len))  # Pad to 256 length
        x = rearrange(x, 'b c (t p) -> b c t p', p=self.patch_size)
        b, c, t, p = x.shape

        # x = rearrange(x, 'b c (t p) -> b t (c p)', p=self.patch_size)
        
        # if self.joint_train:
        #     # 使用针对每个subject的特定value embedding
        #     x = torch.stack([self.value_embedding[str(subject_id.item())](x[i]) for i, subject_id in enumerate(subject_ids)])
        # else:
        #     x = self.value_embedding(x)
        mask = None
        if self.mask:
            mask = generate_mask(b, c, self.t, self.mask_ratio, device=x.device)
        x = self.patch_encoder(x, subject_ids, mask=mask)  # (b, c, t / patch_size, d_model)

        # 添加low-level和high-level分支
        low_start, low_end = 1, 3
        high_start, high_end = 3, 7
        x_low, x_high = x[:, :, low_start:low_end], x[:, :, high_start:high_end]

        x = self.encoder(x, pos_ids=torch.arange(self.t, device=x.device))  # (b, c, t / patch_size, d_model)

        x_low = self.encoder(x_low, pos_ids=torch.arange(low_start, low_end, device=x.device))  # (b, c, 2, d_model)
        x_high = self.encoder(x_high, pos_ids=torch.arange(high_start, high_end, device=x.device))  # (b, c, 4, d_model)

        x = rearrange(x, 'b c t d -> (b t) c d')
        x_bz = x.shape[0]

        x_low = rearrange(x_low, 'b c t d -> (b t) c d')
        x_low_bz = x_low.shape[0]
        low_t = low_end - low_start
        x_high = rearrange(x_high, 'b c t d -> (b t) c d')
        high_t = high_end - high_start

        x = torch.cat((x, x_low, x_high), dim=0)  # (b', c, d_model)

        neurons = self.backward_solution(x, x, training=training)
        neurons_low = neurons[x_bz:x_bz + x_low_bz]
        neurons_high = neurons[x_bz + x_low_bz:]
        neurons = neurons[:x_bz]

        out, fusion_out = torch.randn(b, self.latent_dim).to(x.device), None
        if do_proj:
            neurons = self.pool_neurons(neurons)

            neurons_low = self.pool_neurons(neurons_low, t=low_t)
            neurons_high = self.pool_neurons(neurons_high, t=high_t)

            neurons_low_proj = self.low_layer(neurons_low)
            neurons_high_proj = self.high_layer(neurons_high)
            neurons = neurons + neurons_low_proj + neurons_high_proj

            if self.use_fmri_model_proj:
                out, fusion_out = self.fmri_model.proj(neurons)
            elif self.use_meg_model_proj:
                out, fusion_out = self.meg_model.proj(neurons)
            else:
                out, fusion_out = self.proj(neurons)

        return out, x, fusion_out, neurons, neurons_low, neurons_high, mask

    def pool_neurons(self, x, t=None):
        if t is None:
            t = self.t
        x = rearrange(x, '(b t) c d -> (b c) t d', t=t)
        x = self.temporal_compresser(x)  # (b * c, d_model)
        x = rearrange(x, '(b c) d -> b c d', c=self.target_len)
        return x

    def hierarchical_align(self, neurons_low, low_img_features, neurons_high, high_img_features):
        low_loss, high_loss = 0.0, 0.0

        # 低层次对齐
        if not self.wo_low_level:
            # neurons_low = self.low_proj(neurons_low)
            low_img_features = self.low_proj(low_img_features)
            neurons_low = neurons_low.mean(dim=1)
            low_loss = F.mse_loss(neurons_low, low_img_features)

        if not self.wo_high_level:
            # 高层次对齐
            # neurons_high = self.high_proj(neurons_high)
            high_img_features = self.high_proj(high_img_features)
            neurons_high = neurons_high.mean(dim=1)
            high_loss = F.mse_loss(neurons_high, high_img_features)

        return 0.5 * (low_loss + high_loss)
    
    def proj(self, x, pool_neurons=False):
        if pool_neurons:
            x = self.pool_neurons(x)  # (b, c, d_model)

        x = self.self_attn_layer(x, x, x, attn_mask=None)
            
        x = self.enc_eeg(x)

        if self.fusion_branch:
            if self.use_fmri_model_proj:
                adapter_out = self.fmri_model.adapter(x)
            else:
                adapter_out = self.adapter(x)

        x = self.proj_eeg(x)
        fusion_out = x
        out = x

        if self.fusion_branch:
            if self.fusion_mode == "add":
                out = (x + adapter_out) / 2.0
            elif self.fusion_mode == "concat":
                out = torch.cat((x, adapter_out), dim=-1)  # Concatenate along feature dimension
                out = self.fusion_proj(out)
            elif self.fusion_mode == "gating" or self.fusion_mode == "gating_uni_dim":
                gate = self.gate_layer(torch.cat((x, adapter_out), dim=-1))
                out = gate * x + (1 - gate) * adapter_out

        return out, fusion_out
    
    def decode(self, x, neurons, training=False):
        x = self.forward_solution(x, neurons, training=training)  # (b * t, c, d)
        x = rearrange(x, '(b t) c d -> b c t d', t=self.t)
        x = self.decoder(x)  # (b, c, t, d)
        x = self.proj_out(x)  # (b, c, t, patch_size)

        x = rearrange(x, 'b c t p -> b c (t p)')
        return x
    
    @torch.no_grad() # EMA更新不应有梯度
    def update_prototypes(self, latents, concept_indices):
        """
        使用EMA更新原型
        latents: (batch_size, latent_dim) - 包含EEG和fMRI的混合latents
        concept_indices: (batch_size,) - 每个latent对应的concept索引
        """
        unique_concepts = torch.unique(concept_indices)
        for c_idx in unique_concepts:
            # 找到所有属于这个concept的latents
            concept_latents = latents[concept_indices == c_idx]
            
            # 计算平均值
            avg_latent = concept_latents.mean(dim=0)
            
            # EMA更新
            self.prototypes[c_idx] = self.ema_decay * self.prototypes[c_idx] + \
                                     (1 - self.ema_decay) * avg_latent

    
def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    if match:
        return int(match.group())
    return None


def plot_channel_waveforms(original, reconstructed, times, ch_names, channels_to_plot=None, save_path=None, config=None):
    """
    绘制指定通道的原始信号和重建信号的波形对比图。
    """
    if channels_to_plot is None:
        # 如果未指定，随机选择几个通道
        channels_to_plot = np.random.choice(len(ch_names), 4, replace=False)
    
    n_channels = len(channels_to_plot)
    fig, axes = plt.subplots(n_channels, 1, figsize=(12, 2 * n_channels), sharex=True)
    if n_channels == 1:
        axes = [axes] # 保证axes是可迭代的

    for i, ch_idx in enumerate(channels_to_plot):
        ax = axes[i]
        ax.plot(times, original[ch_idx, :], label='Original', color='blue', alpha=0.8)
        ax.plot(times, reconstructed[ch_idx, :], label='Reconstructed', color='red', linestyle='--')
        ax.set_ylabel(f'Amplitude\nChannel: {ch_names[ch_idx]}')
        ax.legend()
        ax.grid(True, linestyle=':')
        
    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(f'Comparison of Original and Reconstructed EEG Waveforms (Latent Length: {config.target_len})', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path)
    plt.close()


def train_model(sub, eeg_model, dataloader, optimizer, device, text_features_all, img_features_all, config):
    eeg_model.train()
    text_features_all = text_features_all.to(device).float() # (n_cls, d)
    img_features_all = (img_features_all[::10]).to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    # alpha=0.99
    # features_list = []  # List to store features
    save_features= True
    clip_loss_func = ClipLoss()
    mse_loss_func = nn.MSELoss()
    loss_recon, loss_concept_clip, loss_align_proto, loss_proto_clip, loss_auxiliary, loss_hierarchical_align = \
        torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device)
    # mmd_loss_func = MMD_loss()
    for batch_idx, (_, eeg_data, labels, text, text_features, img, img_features, sub_ids, low_img_features, high_img_features) in enumerate(dataloader):
        eeg_data = eeg_data.to(device)
        # text_features = text_features.to(device).float()
        img_features = img_features.to(device).float()
        labels = labels.to(device)
        low_img_features = low_img_features.to(device).float()
        high_img_features = high_img_features.to(device).float()
        
        optimizer.zero_grad()
        
        batch_size = eeg_data.size(0)  # Assuming the first element is the data tensor
        # subject_id = extract_id_from_string(sub)
        subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
        subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
        # eeg_data = eeg_data.permute(0, 2, 1)
        # subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)        
        eeg_features, latent, _, neurons, neurons_low, neurons_high, mask = eeg_model(eeg_data, subject_ids, do_proj=config.wo_loss_recon, training=True)
        
        # features_list.append(eeg_features)
        logit_scale = eeg_model.logit_scale
        
        # a) 概念驱动的对比损失 (L_concept_clip)
        if not config.wo_loss_concept_clip:
            loss_concept_clip = 0.2 * clip_loss_func(eeg_features, img_features, logit_scale) + mse_loss_func(eeg_features, img_features)
        # text_loss = clip_loss_func(eeg_features, text_features, logit_scale)
        # loss = img_loss + text_loss
        # print("text_loss", text_loss)
        # print("img_loss", img_loss)
        # loss = alpha * img_loss + (1 - alpha) * text_loss

        # b) 自监督重建 (L_recon)
        if not config.wo_loss_recon:
            eeg_data = rearrange(eeg_data, 'b c (t p) -> b c t p', p=config.patch_size)
            recon = eeg_model.decode(latent, neurons)
            recon = rearrange(recon, 'b c (t p) -> b c t p', p=config.patch_size)
            if mask is not None:
                recon = recon[mask == 1]
                eeg_data = eeg_data[mask == 1]
            loss_recon = F.mse_loss(recon, eeg_data)
            # amp_loss, complex_distance, phase_loss = get_frequency_domain_loss(recon, eeg_data)
            # pcc_loss = torch.exp(-get_pcc(recon, eeg_data))  # 将PCC转换为损失
            # loss_auxiliary = 0.5 * complex_distance + pcc_loss
            # # loss_auxiliary = 0.2 * amp_loss + pcc_loss
            # # loss_auxiliary = pcc_loss

        if not config.wo_loss_proto:
            # c) 原型对齐损失 (L_align_proto)
            # 从记忆库中获取当前批次样本对应的原型
            target_prototypes = eeg_model.prototypes[labels]
            
            loss_align_proto = mse_loss_func(eeg_features, target_prototypes.detach())

            # d) 原型对比损失 (L_proto_clip)
            # 获取当前批次中出现的所有唯一concept的原型
            active_prototypes = eeg_model.prototypes[labels]
            
            loss_proto_clip = clip_loss_func(active_prototypes, img_features, logit_scale)

        if not config.wo_loss_hierarchical_align:
            # e) 分层对齐损失 (L_hierarchical_align)
            # 对齐不同层次的神经特征与对应层次的图像特征
            loss_hierarchical_align = eeg_model.hierarchical_align(neurons_low, low_img_features, neurons_high, high_img_features)

        # # f) MMD损失 (L_mmd_subj) - 最小化被试间偏移
        # loss_mmd_subj = 0.0
        # unique_subject_ids = torch.unique(subject_ids)
        
        # # 计算所有被试对之间的MMD
        # if len(unique_subject_ids) > 1:
        #     for i in range(len(unique_subject_ids)):
        #         for j in range(i + 1, len(unique_subject_ids)):
        #             subj_i_latents = eeg_features[subject_ids == unique_subject_ids[i]]
        #             subj_j_latents = eeg_features[subject_ids == unique_subject_ids[j]]
        #             loss_mmd_subj += mmd_loss_func(subj_i_latents, subj_j_latents)

        # loss = img_loss + 0.5 * loss_align_proto + loss_proto_clip + 0.1 * loss_mmd_subj
        loss = loss_recon + loss_concept_clip + 0.5 * loss_align_proto + loss_proto_clip + 0.1 * loss_hierarchical_align
        loss.backward()

        optimizer.step()
        total_loss += loss.item()

        # 更新原型 (EMA)
        if not config.wo_loss_proto:
            eeg_model.update_prototypes(eeg_features.detach(), labels)
        
        # logits = logit_scale * eeg_features @ text_features_all.T # (n_batch, n_cls)
        # Calculate corresponding logits
        logits_img = logit_scale * eeg_features @ img_features_all.T
        # logits_text = logit_scale * eeg_features @ text_features_all.T
        # logits_single = (logits_text + logits_img) / 2.0        
        # logits_text = logit_scale * eeg_features @ text_features_all.T
        logits_single = logits_img
        predicted = torch.argmax(logits_single, dim=1) # (n_batch, ) \in {0, 1, ..., n_cls-1}

        batch_size = predicted.shape[0]
        total += batch_size
        correct += (predicted == labels).sum().item()
        del eeg_data, labels, text, text_features, img, img_features, low_img_features, high_img_features
        
    average_loss = total_loss / (batch_idx+1)
    accuracy = correct / total
    return average_loss, accuracy


def evaluate_model(sub, eeg_model, dataloader, device, text_features_all, img_features_all, k, config, epoch=None):
    eeg_model.eval()

    all_features, all_subjects, all_concepts = [], [], []
    all_eeg_features = []
    subject_metrics = {}

    text_features_all = text_features_all.to(device).float()
    img_features_all = img_features_all.to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    # alpha = 0.99
    top5_correct = 0
    top5_correct_count = 0
    # Get all unique categories
    all_labels = set(range(text_features_all.size(0)))
    top5_acc = 0
    clip_loss_func = ClipLoss()
    mse_loss_func = nn.MSELoss()
    loss_recon, loss_concept_clip = torch.zeros((1,), device=device), torch.zeros((1,), device=device)
    with torch.no_grad():
        for batch_idx, (_, eeg_data, labels, text, text_features, img, img_features, sub_ids) in enumerate(dataloader):
            eeg_data = eeg_data.to(device)
            # text_features = text_features.to(device).float()
            labels = labels.to(device)
            img_features = img_features.to(device).float()
            
            batch_size = eeg_data.size(0)  # Assuming the first element is the data tensor
            # subject_id = extract_id_from_string(sub)
            subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
            subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
            # eeg_data = eeg_data.permute(0, 2, 1)
            # subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)        
            eeg_features, latent, _, neurons, _, _, mask = eeg_model(eeg_data, subject_ids, do_proj=config.wo_loss_recon, training=False)
            # if config.eval:
            #     all_eeg_features.append(eeg_features.detach().cpu())

            if config.plot_tsne:
                mask = labels < 1000
                all_features.append(eeg_features[mask].detach().cpu())
                all_subjects.append(subject_ids[mask].detach().cpu())
                all_concepts.append(labels[mask].detach().cpu())
        
            logit_scale = eeg_model.logit_scale 

            # a) 概念驱动的对比损失 (L_concept_clip)
            if not config.wo_loss_concept_clip:
                loss_concept_clip = clip_loss_func(eeg_features, img_features, logit_scale) + mse_loss_func(eeg_features, img_features)
            # text_loss = clip_loss_func(eeg_features, text_features, logit_scale)
            # loss = img_loss + text_loss
            # print("text_loss", text_loss)
            # print("img_loss", img_loss)
            # loss = alpha * img_loss + (1 - alpha) * text_loss

            # b) 自监督重建 (L_recon)
            if not config.wo_loss_recon:
                eeg_data = rearrange(eeg_data, 'b c (t p) -> b c t p', p=config.patch_size)
                recon = eeg_model.decode(latent, neurons)
                recon = rearrange(recon, 'b c (t p) -> b c t p', p=config.patch_size)
                if mask is not None:
                    recon = recon[mask == 1]
                    eeg_data = eeg_data[mask == 1]
                loss_recon = F.mse_loss(recon, eeg_data)

                if epoch == 0 and config.plot_recon and batch_idx == 0:
                    amp_loss, complex_distance, phase_loss = get_frequency_domain_loss(recon, eeg_data)
                    pcc_loss = torch.exp(-get_pcc(recon, eeg_data))  # 将PCC转换为损失
                    print(f"Amp Loss: {amp_loss.item():.4f}, Complex Distance: {complex_distance.item():.4f}, Phase Loss: {phase_loss.item():.4f}, PCC Loss: {pcc_loss.item():.4f}")

                    # Plot waveforms for the first batch
                    times = np.linspace(0, eeg_data.size(2) / 250, eeg_data.size(2))  # Assuming 250 Hz sampling rate
                    ch_names = [f"Ch{i+1}" for i in range(eeg_data.size(1))]
                    plot_channel_waveforms(
                        original=eeg_data[0].cpu().numpy(),
                        reconstructed=recon[0].detach().cpu().numpy(),
                        times=times,
                        ch_names=ch_names,
                        channels_to_plot=[0, 10, 20, 30],  # Example channel indices to plot
                        save_path=f"./{config.encoder_type}_recon_waveforms_{sub_ids[0]}_target_len_{config.target_len}.png",
                        config=config
                    )

            # print(eeg_features.type, text_features.type, img_features.type)
            # img_loss = loss_func(eeg_features, img_features, logit_scale)
            # text_loss = loss_func(eeg_features, text_features, logit_scale)
            # loss = img_loss*alpha + text_loss*(1-alpha)
            loss = loss_recon + loss_concept_clip
            
            total_loss += loss.item()
            
            for idx, label in enumerate(labels):
                subject_id = subject_ids[idx]
                if isinstance(subject_id, torch.Tensor):
                    subject_id = subject_id.item()
                subject_id = str(subject_id)
                subject_stat = subject_metrics.setdefault(
                    subject_id,
                    {"correct": 0, "top5_correct": 0, "total": 0},
                )

                # First, select k-1 categories from the ones excluding the correct category
                possible_classes = list(all_labels - {label.item()})
                selected_classes = random.sample(possible_classes, k-1) + [label.item()]
                selected_img_features = img_features_all[selected_classes]
                selected_text_features = text_features_all[selected_classes]
                
                if k==200:
                    # Calculate corresponding logits
                    logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                    logits_single = logits_img
                    # print("logits_single", logits_single.shape)
                    # Get the predicted category
                    predicted_label = selected_classes[torch.argmax(logits_single).item()] # (n_batch, ) \in {0, 1, ..., n_cls-1}
                    if predicted_label == label.item():
                        # print("predicted_label", predicted_label)
                        correct += 1
                        subject_stat["correct"] += 1
                    
                    # logits_single is the model output, assuming its shape is (n_batch, n_classes)
                    # label is the ground truth label, shape (n_batch,)
                    # Get top-5 predicted indices
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                           
                    # Check if the ground truth label is among the top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1      
                        subject_stat["top5_correct"] += 1                           
                    total += 1
                    subject_stat["total"] += 1
                elif k == 50 or k == 100:
                    # For k=50 or k=100, select k categories for evaluation
                    selected_classes = random.sample(possible_classes, k-1) + [label.item()]

                    logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                    logits_single = logits_img
                    
                    predicted_label = selected_classes[torch.argmax(logits_single).item()]
                    if predicted_label == label.item():
                        correct += 1
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                           
                    # Check if the ground truth label is among the top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1                                 
                    total += 1
                elif k==2 or k==4 or k==10:
                    selected_classes = random.sample(possible_classes, k-1) + [label.item()]
                    # Calculate corresponding logits
                    logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                    # logits_text = logit_scale * eeg_features[idx] @ selected_text_features.T
                    # logits_single = (logits_text + logits_img) / 2.0
                    logits_single = logits_img
                    # print("logits_single", logits_single.shape)
                    # Get the predicted category
                    predicted_label = selected_classes[torch.argmax(logits_single).item()] # (n_batch, ) \in {0, 1, ..., n_cls-1}
                    if predicted_label == label.item():
                        correct += 1
                    total += 1
                else:
                    print("Error.")
            del eeg_data, labels, text, text_features, img, img_features
                    
    average_loss = total_loss / (batch_idx+1)
    accuracy = correct / total
    top5_acc = top5_correct_count / total

    subject_results = {
        subject_id: {
            "top1_acc": stats["correct"] / stats["total"] if stats["total"] > 0 else 0.0,
            "top5_acc": stats["top5_correct"] / stats["total"] if stats["total"] > 0 else 0.0,
            "total": stats["total"],
        }
        for subject_id, stats in subject_metrics.items()
    }

    if all_eeg_features:
        all_eeg_features = torch.cat(all_eeg_features, dim=0)
        torch.save(all_eeg_features, f"./visualization/test_eeg_features.pt")

    if config.plot_tsne:
        all_features = torch.cat(all_features, dim=0).numpy()
        all_subjects = torch.cat(all_subjects, dim=0).numpy()
        all_concepts = torch.cat(all_concepts, dim=0).numpy()
        plot_tsne(all_features, all_subjects, "T-SNE Visualization of EEG Features (by subjects)", f"/usr/data/Document/BrainStrata/BrainStrata/Retrieval/tsne_plot_by_subjects_prototype.png")
        # plot_tsne(all_features, all_concepts, "T-SNE Visualization of EEG Features (by concepts)", f"/usr/data/Document/BrainStrata/BrainStrata/Retrieval/tsne_plot_by_concepts.png")

    return average_loss, accuracy, top5_acc, subject_results

def main_train_loop(sub, current_time, eeg_model, train_dataloader, test_dataloader, optimizer, device, 
                    text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config, logger=None):    
    if logger:
        logger = wandb_logger(config)  # Initialize logger only if it's enabled
        # logger.watch(eeg_model, logger)

    train_losses, train_accuracies = [], []
    test_losses, test_accuracies = [], []
    v2_accs = []
    v4_accs = []
    v10_accs = [] 
    train_loss, train_accuracy = 0.0, 0.0
    test_loss, test_accuracy = 0.0, 0.0
    v2_acc, v4_acc, v10_acc, v50_acc, v100_acc = 0.0, 0.0, 0.0, 0.0, 0.0
    v50_top5_acc, v100_top5_acc = 0.0, 0.0

    best_accuracy, best_top5_acc = 0.0, 0.0
    best_loss = float('inf')
    best_model_weights = None
    best_epoch_info = {}
    results = []  # List to store results for each epoch
    
    for epoch in range(config.epochs):
        if not config.eval:
            # Train the model
            train_loss, train_accuracy = train_model(sub, eeg_model, train_dataloader, optimizer, device, text_features_train_all, img_features_train_all, config=config)
            # train_losses.append(train_loss)
            # train_accuracies.append(train_accuracy)

        # Evaluate the model
        test_loss, test_accuracy, top5_acc, test_subject_results = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,k=200, config=config, epoch=epoch)
        if not config.wo_loss_concept_clip or config.eval:
            _, v2_acc, _, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 2, config=config)
            _, v4_acc, _, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 4, config=config)
            _, v10_acc, _, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 10, config=config)
            _, v50_acc, v50_top5_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=50, config=config)
            _, v100_acc, v100_top5_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=100, config=config)
            test_losses.append(test_loss)
            test_accuracies.append(test_accuracy)
            v2_accs.append(v2_acc)
            v4_accs.append(v4_acc)
            v10_accs.append(v10_acc)
        
        # Append results for this epoch
        epoch_results = {
        "epoch": epoch + 1,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "v2_acc": v2_acc,
        "v4_acc": v4_acc,
        "v10_acc": v10_acc,
        "top5_acc":top5_acc,
        "v50_acc": v50_acc,
        "v100_acc": v100_acc,
        "v50_top5_acc":v50_top5_acc,
        "v100_top5_acc": v100_top5_acc
        }

        results.append(epoch_results)

        if logger:
            logger.log({
                "Train Loss": train_loss,
                "Train Accuracy": train_accuracy,
                "Test Loss": test_loss,
                "Test Accuracy": test_accuracy,
                "v2 Accuracy": v2_acc,
                "v4 Accuracy": v4_acc,
                "v10 Accuracy": v10_acc,
                "top5_acc":top5_acc,
                "Epoch": epoch
            })

        if config.eval:
            print("Per-subject retrieval metrics:")
            for subject_id, metrics in sorted(test_subject_results.items()):
                print(
                    f"{subject_id}: top1={metrics['top1_acc']:.4f}, top5={metrics['top5_acc']:.4f}, total={metrics['total']}"
                )
            top1_list = [metrics['top1_acc'] for metrics in test_subject_results.values()]
            top5_list = [metrics['top5_acc'] for metrics in test_subject_results.values()]
            avg_top1 = sum(top1_list) / len(top1_list) if top1_list else 0.0
            std_top1 = np.std(top1_list) if top1_list else 0.0
            avg_top5 = sum(top5_list) / len(top5_list) if top5_list else 0.0
            std_top5 = np.std(top5_list) if top5_list else 0.0
            print(f"Average Top-1 Accuracy: {avg_top1:.4f} ± {std_top1:.4f}, Average Top-5 Accuracy: {avg_top5:.4f} ± {std_top5:.4f}")

        print(f"Epoch {epoch + 1}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, Top5 Accuracy: {top5_acc:.4f}")
        print(f"Epoch {epoch + 1}/{config.epochs} - v2 Accuracy:{v2_acc} - v4 Accuracy:{v4_acc} - v10 Accuracy:{v10_acc} - v50 Accuracy:{v50_acc} - v100 Accuracy:{v100_acc}")

        save_best = test_accuracy > best_accuracy or (test_accuracy == best_accuracy and top5_acc >= best_top5_acc) \
            if not config.wo_loss_concept_clip else test_loss <= best_loss
        if save_best and not config.eval:
            if not config.wo_loss_concept_clip:
                best_accuracy = test_accuracy
                best_top5_acc = top5_acc
            else:
                best_loss = test_loss
            best_model_weights = eeg_model.state_dict().copy()
            
            best_epoch_info = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "v2_acc":v2_acc,
                "v4_acc":v4_acc,
                "v10_acc":v10_acc,
                "top5_acc":top5_acc
            }

            os.makedirs(f"/usr/storage/data/ckpt/BrainStrata/models/contrast/across/{config.encoder_type}/{current_time}", exist_ok=True)             
            file_path = f"/usr/storage/data/ckpt/BrainStrata/models/contrast/across/{config.encoder_type}/{current_time}/best_model_{epoch + 1}.pth"
            torch.save(best_model_weights, file_path)
            print(f"Epoch {epoch + 1} best model saved in {file_path}!")

        print("-" * 80)

    # Construct the string information you want to annotate
    if not config.eval:
        # Construct the string information for annotation
        print(f"Best Model Info:")
        print(best_epoch_info)
        print("-" * 80)

    if logger:
        logger.finish()
    return results

import datetime
# Main function to parse arguments and run training
def main():
    parser = argparse.ArgumentParser(description='EEG Model Training Script')
    parser.add_argument('--data_path', type=str, default='/usr/storage/data/THINGS/Preprocessed_data_500Hz', help='Path to data')
    # parser.add_argument('--data_path', type=str, default='/home/ldy/4090_Workspace/4090_THINGS/Preprocessed_data_250Hz', help='Path to data')    
    parser.add_argument('--output_dir', type=str, default='./outputs/contrast', help='Directory to save output results')
    parser.add_argument('--project', type=str, default='fmri2image', help='Project name for logging')
    parser.add_argument('--entity', type=str, default="hitszjige", help='WandB entity name')
    parser.add_argument('--name', type=str, default="BrainStrata_reconstruction", help='Experiment name')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=40, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--insubject', action='store_true', default=False, help='Flag to indicate within-subject training')
    parser.add_argument('--encoder_type', type=str, default='TSSAR', choices=['TSSAR', 'ATMS', 'BrainStrata', 'EEGNetv4_Encoder', 'ATCNet_Encoder', 'EEGConformer_Encoder', 'EEGITNet_Encoder', 'ShallowFBCSPNet_Encoder'], help='Encoder type')
    parser.add_argument('--logger', action='store_true', default=False, help='Enable logging')
    parser.add_argument('--gpu', type=str, default='cuda:0', help='GPU device to use')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu', help='Device to run on (cpu or gpu)')
    parser.add_argument('--joint_train', action='store_true', default=False, help='Flag to indicate joint subject training (default: False)')
    parser.add_argument('--sub', type=str, default='sub-01', help='Subject ID to use for testing (default: sub-01)')
    parser.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'], help='List of subject IDs (default: sub-01 to sub-10)')
    parser.add_argument('--depth', type=int, default=1, help='Number of encoder layers (depth)')  # 新增depth参数
    parser.add_argument('--patch_size', type=int, default=25, help='Patch size for the eeg data')
    parser.add_argument('--dual_branch', action='store_true', default=False, help='Use dual-branch (seman and recon) encoder')
    parser.add_argument('--num_register_tokens', type=int, default=0, help='Number of register tokens')
    # parser.add_argument('--subjects', nargs='+', default=['sub-01'], help='List of subject IDs (default: sub-01 to sub-10)')
    parser.add_argument('--eval', action='store_true', default=False, help='Evaluate the model')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to the checkpoint file')
    parser.add_argument('--plot_tsne', action='store_true', default=False, help='Plot T-SNE visualization of features')
    parser.add_argument('--plot_recon', action='store_true', default=False, help='Plot reconstruction waveforms')
    parser.add_argument('--pos_embed', action='store_true', default=False, help='Employ positional embedding')
    
    parser.add_argument('--wo_loss_recon', action='store_true', default=False, help='Do not use intra-modal reconstruction loss')
    parser.add_argument('--wo_loss_concept_clip', action='store_true', default=False, help='Do not use brain-image contrastive loss')
    parser.add_argument('--wo_loss_proto', action='store_true', default=False, help='Do not use prototype loss')
    parser.add_argument('--wo_loss_hierarchical_align', action='store_true', default=False, help='Do not use hierarchical alignment loss')

    parser.add_argument('--target_len', type=int, default=23, help='Target length of the latent representation')  # 新增depth参数
    parser.add_argument('--freeze_encoder', action='store_true', default=False, help='Freeze the encoder during training')

    parser.add_argument('--fmri_ckpt_path', type=str, default=None, help='Path to the fMRI model checkpoint file')
    parser.add_argument('--meg_ckpt_path', type=str, default=None, help='Path to the MEG model checkpoint file')

    parser.add_argument('--mask', action='store_true', default=False, help='Apply masking during training')
    parser.add_argument('--mask_ratio', type=float, default=0.5, help='Ratio of the input to mask during training')

    parser.add_argument('--align_img_feature_dim', type=int, default=1280, help='Dimension of the hierarchically aligned image features')

    parser.add_argument('--wo_low_level', action='store_true', default=False, help='Do not use low-level features for hierarchical alignment')
    parser.add_argument('--wo_high_level', action='store_true', default=False, help='Do not use high-level features for hierarchical alignment')

    parser.add_argument('--low_level_layer', type=int, default=4, help='Layer index for low-level alignment (starting from 0)')
    parser.add_argument('--high_level_layer', type=int, default=15, help='Layer index for high-level alignment (starting from 0)')

    args = parser.parse_args()

    seed_everything(cfg.seed)
    
    # Set device based on the argument
    if args.device == 'gpu' and torch.cuda.is_available():
        device = torch.device(args.gpu)
    else:
        device = torch.device('cpu')
    data_path = args.data_path
    subjects = args.subjects    
    sub = args.sub if args.insubject else None
    current_time = datetime.datetime.now().strftime("%m-%d_%H-%M")
    
    # Re-initialize the models for each subject
    eeg_model = globals()[args.encoder_type](joint_train=args.joint_train, configs=args)
    eeg_model.to(device)

    exclude_list = ["forward_solution", "decoder", "proj_out", "self_attn_layer", "enc_eeg", "proj_eeg"]
    total, trainable = get_filtered_parameter_count(eeg_model, exclude_modules=exclude_list)
    print(f"Total parameters after filtering: {total}")
    print(f"Trainable parameters after filtering: {trainable}")

    if args.eval:
        args.epochs = 1

    if args.ckpt_path is not None:
        print(f"Loading model from {args.ckpt_path}")
        state_dict = torch.load(args.ckpt_path, map_location=device)
        eeg_model.load_state_dict(state_dict, strict=True)
        if args.joint_train and not args.eval and 'patch_encoder.proj_in.weight' in state_dict:
            with torch.no_grad(): # 确保不记录梯度操作
                for i in range(len(subjects)):
                    eeg_model.patch_encoder.proj_in[str(i)].weight.data = state_dict['patch_encoder.proj_in.weight'].clone()
                    eeg_model.patch_encoder.proj_in[str(i)].bias.data = state_dict['patch_encoder.proj_in.bias'].clone()

    if args.freeze_encoder:
        for p in eeg_model.parameters():
            p.requires_grad = False
        for name, param in eeg_model.named_parameters():
            trainable_modules = ["logit_scale", "enc_eeg", "proj_eeg", "temporal_compresser", "self_attn_layer"]
            for module in trainable_modules:
                if module in name:
                    param.requires_grad = True
        print("Encoder parameters are frozen.")
    
    optimizer = torch.optim.AdamW(itertools.chain(eeg_model.parameters()), lr=args.lr)

    for name, param in eeg_model.named_parameters():
        print(f"{name}: requires_grad={param.requires_grad}") 
    
    if not args.eval:
        train_dataset = EEGDataset(data_path, adap_subject=sub, subjects=subjects, train=True, hier_align=True, align_img_feature_dim=args.align_img_feature_dim, low_level_layer=args.low_level_layer, high_level_layer=args.high_level_layer)
    test_dataset = EEGDataset(data_path, adap_subject=sub, subjects=subjects, train=False)
    
    train_loader = None
    if not args.eval:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=1, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False)

    text_features_train_all = img_features_train_all = None
    if not args.eval:
        text_features_train_all = train_dataset.text_features
        img_features_train_all = train_dataset.img_features
    text_features_test_all = test_dataset.text_features
    img_features_test_all = test_dataset.img_features

    results = main_train_loop(sub, current_time, eeg_model, train_loader, test_loader, optimizer, device, 
                                text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config=args, logger=args.logger)

            
if __name__ == '__main__':
    main()
