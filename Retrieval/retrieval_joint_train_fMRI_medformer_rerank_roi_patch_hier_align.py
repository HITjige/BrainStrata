import os

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

os.environ["WANDB_API_KEY"] = ""
os.environ["WANDB_MODE"] = 'offline'

import numpy as np
import torch.nn as nn
from fmri_datasets_joint_subjects_rerank import fMRIDataset, cfg

from einops.layers.torch import Rearrange

from torch.utils.data import DataLoader
import random
from util import wandb_logger, seed_everything, update_configs, get_filtered_parameter_count
from torch import Tensor
import itertools
import re
from subject_layers.Transformer_EncDec import Encoder, EncoderLayer
from subject_layers.SelfAttention_Family import FullAttention, AttentionLayer
from loss import ClipLoss
import argparse

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from layers.SelfAttention_Family import MedformerLayer
from layers.Embed import ListPatchEmbedding
import copy


class Medformer(nn.Module):
    """
    Vanilla Transformer
    with O(L^2) complexity
    Paper link: https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
    """

    def __init__(self, configs):
        super(Medformer, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.enc_in = configs.enc_in
        self.single_channel = configs.single_channel
        # Embedding
        patch_len_list = list(map(int, configs.patch_len_list.split(",")))
        stride_list = patch_len_list
        seq_len = configs.seq_len
        patch_num_list = [
            int((seq_len - patch_len) / stride + 2)
            for patch_len, stride in zip(patch_len_list, stride_list)
        ]
        augmentations = configs.augmentations.split(",")
        
        self.enc_embedding = ListPatchEmbedding(
            configs.enc_in,  # 8
            configs.d_model,  # 250
            patch_len_list,  # [2, 4, 8]
            stride_list,  # [2, 4, 8]
            configs.dropout,
            augmentations,
            configs.single_channel,
        )
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    MedformerLayer(
                        len(patch_len_list),
                        configs.d_model,
                        configs.n_heads,
                        configs.dropout,
                        configs.output_attention,
                        configs.no_inter_attn,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        # Decoder
        if self.task_name == "classification":  # True
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model
                * sum(patch_num_list)
                * (1 if not self.single_channel else configs.enc_in),
                configs.num_class,
            )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        raise NotImplementedError

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        raise NotImplementedError

    def anomaly_detection(self, x_enc):
        raise NotImplementedError

    def classification(self, x_enc, x_mark_enc):
        # Embedding
        enc_out = self.enc_embedding(x_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        if self.single_channel:  # False
            enc_out = torch.reshape(enc_out, (-1, self.enc_in, *enc_out.shape[-2:]))

        # Output
        output = self.act(
            enc_out
        )  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.dropout(output)
        # output = output.reshape(
            # output.shape[0], -1
        # )  # (batch_size, seq_length * d_model)
        # output = self.projection(output)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc=None):
        dec_out = self.classification(x_enc, x_mark_enc)
        return dec_out  # [B, N]
        

class Config:
    def __init__(self):  # 新增depth参数，默认为1
        self.task_name = 'classification'  # Example task name        
        self.seq_len = 256                      # Sequence length
        self.pred_len = 250                     # Prediction length
        self.output_attention = False          # Whether to output attention weights
        self.d_model = 256                     # Model dimension
        self.embed = 'timeF'                   # Time encoding method
        self.freq = 'h'                        # Time frequency
        # self.dropout = 0.1             # Dropout ratio
        self.dropout = 0.25             # Dropout ratio
        self.factor = 1                        # Attention scaling factor
        self.n_heads = 4                       # Number of attention heads
        self.e_layers = 1                     # Number of encoder layers
        self.d_ff = 256                 # Feedforward network dimension
        self.activation = 'gelu'               # Activation function
        self.enc_in = 23                         # Encoder input dimension (example value)
        self.dual_branch = False               # Whether to use dual branch
        self.num_register_tokens = 0          # Number of register tokens
        self.moe = False
        self.pos_embed = False
        self.fusion_branch = False
        self.fusion_mode = "add"
        self.ema_decay = 0.99
        self.num_concepts = 633
        self.latent_dim = 1024
        self.align_img_feature_dim = 64


class ShallowAttention(nn.Module):
    def __init__(self, dim1 = 128, dim2 = 128):
        super().__init__()
        
        #dim = 256
        self.mlp1  = nn.Sequential(
            nn.Conv1d(dim1, dim1//2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(dim1//2, dim1, kernel_size=1)
        )

        self.norm1 = nn.BatchNorm1d(dim1)

        self.mlp2  = nn.Sequential(
            nn.Linear(dim2, dim2//2),
            nn.GELU(),
            nn.Linear(dim2//2, dim2)
        )

        self.norm2 = nn.BatchNorm1d(dim1)

        nn.init.constant_(self.norm2.weight, 0)
        nn.init.constant_(self.norm2.bias, 0)   

    def forward(self, x, x_mark=None, subject_ids=None):
        #print('x', x.size())
        # n, c, h, w, d = x.size()
        # x = x.view(n, c, -1)
        x = x.permute(0, 2, 1)  # (b, l, d) -> (b, d, l)

        x = x + self.norm1(self.mlp1(x))
    
        x = x + self.norm2(self.mlp2(x))

        x = x.permute(0, 2, 1)  # (b, d, l) -> (b, l, d)
      
        return x
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0., max_len=23):
        super(PositionalEncoding, self).__init__()
        # self.value_embedding = nn.Linear(879, d_model)
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model), requires_grad=True)
        # self.cls_token = nn.Parameter(torch.randn(1, 1, d_model), requires_grad=True)
        self.dropout = nn.Dropout(p=dropout)
        # self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x = self.value_embedding(x)  # (b, l, d_model)
        x = x + self.pe[:, :x.size(1)]
        # x = torch.cat((self.cls_token.expand(x.size(0), -1, -1), x), dim=1)  # Add cls token
        return self.dropout(x)
        # return self.norm(x)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


class RoiSpecificConv(nn.Module):
    def __init__(self, n_rois, input_dim, output_dim):
        super().__init__()
        # 使用一个1x1的卷积层，设置groups=n_rois
        # 这意味着输入通道被分成n_rois组，每组（即每个ROI）独立进行卷积
        self.conv = nn.Conv1d(
            in_channels=n_rois * input_dim, 
            out_channels=n_rois * output_dim, 
            kernel_size=1, 
            groups=n_rois
        )

        self.n_rois = n_rois
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        # x shape: (batch_size, n_rois, input_dim)
        batch_size = x.shape[0]
        
        # 为了使用Conv1d，我们需要将数据reshape
        # (batch_size, n_rois * input_dim, 1)
        x_reshaped = x.reshape(batch_size, self.n_rois * self.input_dim, 1)
        
        # 应用分组卷积
        conv_out = self.conv(x_reshaped) # shape: (batch_size, n_rois * output_dim, 1)
        
        # reshape回序列格式
        result = conv_out.reshape(batch_size, self.n_rois, self.output_dim)
        
        return result


class SubjectRoiFiLM(nn.Module):
    """
    使用FiLM式调节来处理被试-区域交互的异质性。
    """
    def __init__(self, n_subjects, n_rois, subject_embedding_dim, roi_embedding_dim, token_dim):
        super().__init__()
        self.n_subjects = n_subjects
        self.n_rois = n_rois
        self.token_dim = token_dim

        self.subject_embedding = nn.Embedding(n_subjects, subject_embedding_dim)
        self.roi_embedding = nn.Embedding(n_rois, roi_embedding_dim)

        condition_vector_dim = subject_embedding_dim + roi_embedding_dim
        self.film_generator = nn.Sequential(
            nn.Linear(condition_vector_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU()
        )

    def forward(self, roi_tokens, subject_ids):
        """
        Args:
            roi_tokens (torch.Tensor): 输入的ROI tokens，形状为 (batch_size, n_rois, token_dim)。
            subject_ids (torch.Tensor): 每个样本对应的被试ID，形状为 (batch_size,)。
        
        Returns:
            torch.Tensor: 经过FiLM调节后的ROI tokens，形状与输入相同。
        """
        # 获取维度信息
        batch_size, n_rois, token_dim = roi_tokens.shape
        
        # --- 1. 准备被试嵌入 ---
        # 获取当前batch的被试嵌入
        # shape: (batch_size, subject_embedding_dim)
        subj_embeds = self.subject_embedding(subject_ids)
        
        # 为了与每个ROI拼接，需要将它扩展
        # shape: (batch_size, 1, subject_embedding_dim) -> (batch_size, n_rois, subject_embedding_dim)
        subj_embeds_expanded = subj_embeds.unsqueeze(1).expand(-1, n_rois, -1)

        # --- 2. 准备ROI嵌入 ---
        # 获取所有ROI的嵌入
        # shape: (n_rois, roi_embedding_dim)
        all_roi_embeds = self.roi_embedding.weight
        
        # 为了与每个样本拼接，需要将它扩展
        # shape: (1, n_rois, roi_embedding_dim) -> (batch_size, n_rois, roi_embedding_dim)
        roi_embeds_expanded = all_roi_embeds.unsqueeze(0).expand(batch_size, -1, -1)

        # --- 3. 组合形成条件向量 ---
        # 拼接被试和ROI嵌入
        # shape: (batch_size, n_rois, subject_embedding_dim + roi_embedding_dim)
        condition_vectors = torch.cat([subj_embeds_expanded, roi_embeds_expanded], dim=2)
        
        # --- 4. 并行生成FiLM参数 ---
        # film_generator期望的输入是2D的 (N, C)，所以需要reshape
        # shape: (batch_size * n_rois, condition_vector_dim)
        # condition_vectors_reshaped = condition_vectors.reshape(batch_size * n_rois, -1)
        
        # 通过MLP生成所有gamma和beta
        # shape: (batch_size * n_rois, token_dim * 2)
        film_params = self.film_generator(condition_vectors)
        
        # reshape回原来的3D结构
        # shape: (batch_size, n_rois, token_dim * 2)
        # film_params_reshaped = film_params.reshape(batch_size, n_rois, -1)
        
        # 分割参数
        # gammas 和 betas 的形状都是 (batch_size, n_rois, token_dim)
        gammas, betas = torch.chunk(film_params, 2, dim=2)

        # --- 5. 应用FiLM调节 ---
        # y = gamma * x + beta
        # 这里的维度完全匹配，可以直接进行逐元素操作
        modulated_tokens = gammas * roi_tokens + betas

        return modulated_tokens


class SubjectROIEmbedding(nn.Module):
    def __init__(self, c_in, d_model, n_rois, joint_train=False, num_subjects=None, modality_emb=False, num_register_tokens=4, pos_embed=False):
        super(SubjectROIEmbedding, self).__init__()
        self.joint_train = joint_train
        self.n_rois = n_rois
        if joint_train and num_subjects is not None:
            self.value_embedding = nn.ModuleDict({
                str(subject_id): nn.Linear(d_model, d_model) for subject_id in range(num_subjects)
            })
        else:
            self.value_embedding = nn.Linear(d_model, d_model)  # 如果没有指定subjects，则使用单一的value embedding
        self.roi_conv = nn.Conv1d(
            in_channels=n_rois * c_in, 
            out_channels=n_rois * d_model, 
            kernel_size=1, 
            groups=n_rois
        )
        self.subject_embedding = nn.Embedding(num_subjects, d_model) if num_subjects is not None else None

        self.modality_embedding = nn.Parameter(torch.randn(1, d_model)) if modality_emb else None  # Modality token embedding

        self.pos_embed = None
        if pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(23, d_model))
            nn.init.uniform_(self.pos_embed, -0.02, 0.02)

        self.num_register_tokens = num_register_tokens
        if num_register_tokens > 0:
            self.register_tokens = nn.Parameter(torch.randn(num_register_tokens, d_model))

    def forward(self, x, subject_ids=None):
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1, 1)
        
        # 应用分组卷积
        x = self.roi_conv(x) # shape: (batch_size, n_rois * output_dim, 1)
        
        # reshape回序列格式
        x = x.reshape(batch_size, self.n_rois, -1)

        x = F.gelu(x)

        if self.joint_train:
            # 使用针对每个subject的特定value embedding
            x = torch.stack([self.value_embedding[str(subject_id.item())](x[i]) for i, subject_id in enumerate(subject_ids)])
        else:
            x = self.value_embedding(x)

        if self.pos_embed is not None:
            x = x + self.pos_embed.unsqueeze(0)  # 添加位置嵌入

        x_low = x[:, :3]
        x_high = x[:, -3:]

        if self.num_register_tokens > 0:
            register_tokens = self.register_tokens.unsqueeze(0).expand(batch_size, -1, -1)  # (batch_size, num_register_tokens, d_model)
            x = torch.cat((register_tokens, x), dim=1)  # 在序列维度上拼接 (batch_size, seq_len + num_register_tokens, d_model)

        if self.subject_embedding is not None:
            subject_emb = self.subject_embedding(subject_ids).unsqueeze(1)  # (batch_size, 1, d_model)
            x = torch.cat([subject_emb, x], dim=1)  # 在序列维度上拼接 (batch_size, seq_len + 1, d_model)

        # 添加模态嵌入
        if self.modality_embedding is not None:
            modality_emb = self.modality_embedding.expand(x.size(0), 1, -1)
            x = torch.cat([modality_emb, x], dim=1)  # 在序列维度上拼接 (batch_size, seq_len + 2, d_model)

        return x, x_low, x_high  # 返回完整的嵌入以及低层和高层的ROI嵌入

        
class iTransformer(nn.Module):
    def __init__(self, configs, joint_train=False, num_subjects=3, hier_align=True):
        super(iTransformer, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.joint_train = joint_train
        self.num_register_tokens = configs.num_register_tokens
        self.hier_align = hier_align

        self.enc_embedding = SubjectROIEmbedding(configs.seq_len, configs.d_model, configs.enc_in, joint_train=joint_train, num_subjects=num_subjects, num_register_tokens=configs.num_register_tokens, pos_embed=configs.pos_embed)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    moe=configs.moe
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        self.dual_branch = configs.dual_branch
        if self.dual_branch:
            self.recon_encoder = copy.deepcopy(self.encoder)  # 用于重建编码器

        # self.hier_fusion_layer = nn.Linear(configs.d_model * 3, configs.d_model)
        self.low_layer = nn.Linear(configs.d_model, configs.d_model)
        self.high_layer = nn.Linear(configs.d_model, configs.d_model)
        nn.init.zeros_(self.low_layer.weight)
        nn.init.zeros_(self.low_layer.bias)
        nn.init.zeros_(self.high_layer.weight)
        nn.init.zeros_(self.high_layer.bias)

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        b, _, _ = x_enc.shape

        # Embedding
        enc_out, enc_out_low, enc_out_high = self.enc_embedding(x_enc, subject_ids)

        enc_out_seman = self.encoder(enc_out, attn_mask=None)

        d = enc_out_low.shape[-1]
        enc_out_low_seman = self.encoder(enc_out_low, attn_mask=None)
        enc_out_low_seman_padding = self.low_layer(enc_out_low_seman)
        # enc_out_low_seman = enc_out_low_seman[:, 1:]
        enc_out_low_seman_padding = torch.cat((enc_out_low_seman_padding, torch.zeros((b, 23 - 3, d), device=enc_out_low_seman.device)), dim=1)  # 在序列维度上添加全零的token
        enc_out_high_seman = self.encoder(enc_out_high, attn_mask=None)
        enc_out_high_seman_padding = self.high_layer(enc_out_high_seman)
        # enc_out_high_seman = enc_out_high_seman[:, 1:]
        enc_out_high_seman_padding = torch.cat((torch.zeros((b, 23 - 3, d), device=enc_out_high_seman.device), enc_out_high_seman_padding), dim=1)  # 在序列维度上添加全零的token

        enc_out_recon = self.recon_encoder(enc_out, attn_mask=None) if self.dual_branch else enc_out_seman  # 用于重建的编码器
        # enc_out = enc_out[:, :23, :]
        if self.joint_train:
            cls_token = enc_out_recon[:, 0]
            # enc_out = enc_out[:, 1:, :]
            enc_out_seman = enc_out_seman[:, 2 + self.num_register_tokens:, :] if self.enc_embedding.modality_embedding is not None else enc_out_seman[:, 1 + self.num_register_tokens:, :]
            if self.dual_branch:
                enc_out_recon = enc_out_recon[:, 2 + self.num_register_tokens:, :] if self.enc_embedding.modality_embedding is not None else enc_out_recon[:, 1 + self.num_register_tokens:, :]
            else:
                enc_out_recon = enc_out_seman

        if self.hier_align:
            enc_out_seman = enc_out_seman + enc_out_low_seman_padding + enc_out_high_seman_padding  # 在特征维度上相加融合

        register_tokens = None
        if self.num_register_tokens > 0:
            register_tokens = enc_out_recon[:, 2:2 + self.num_register_tokens, :] if self.enc_embedding.modality_embedding is not None else enc_out_recon[:, 1:1 + self.num_register_tokens:, :]
        
        return enc_out_seman, cls_token, register_tokens, enc_out_recon, enc_out_low_seman, enc_out_high_seman  # 返回语义编码、cls token和重建编码


class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=128):
        super().__init__()
        # Revised from ShallowNet
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, emb_size, (1, 26), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.Conv2d(emb_size, emb_size, (23, 1), stride=(1, 1)),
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


class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x


class Enc_eeg(nn.Sequential):
    def __init__(self, emb_size=64, **kwargs):
        super().__init__(
            PatchEmbedding(emb_size),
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


class ATMS(nn.Module):    
    def __init__(self, num_subjects=3, joint_train=False, configs=None, hier_align=True):
        super(ATMS, self).__init__()
        # default_config = Config() if configs is None else configs
        default_config = Config()
        self.use_eeg_model_proj = (hasattr(configs, "eeg_ckpt_path") and configs.eeg_ckpt_path is not None) if configs is not None else False
        if configs is not None:
            update_configs(configs, default_config)
        self.encoder = iTransformer(default_config, joint_train=joint_train, hier_align=hier_align)
        # self.subject_wise_linear = nn.ModuleList([nn.Linear(default_config.seq_len, default_config.d_model) for _ in range(num_subjects)])
        self.enc_eeg = Enc_eeg(emb_size=64)
        self.proj_eeg = Proj_eeg()
        # self.proj_eeg[-1].weight.data.fill_(0.0)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        # self.linear = nn.Linear(23 * default_config.d_model, 1024)

        if self.use_eeg_model_proj:
            from retrieval_joint_train_EEG_CBraMod_unified_len_hier_align import TSSAR as EEGEncoder, Config as EEGConfig
            EEG_config = EEGConfig()
            self.eeg_model = EEGEncoder(joint_train=True, num_subjects=10, configs=EEG_config)
            eeg_ckpt_path = configs.eeg_ckpt_path
            if os.path.exists(eeg_ckpt_path):
                print(f"Loading EEG model from {eeg_ckpt_path}")
                self.eeg_model.load_state_dict(torch.load(eeg_ckpt_path), strict=True)

        self.d_model = default_config.d_model
        self.seq_len = default_config.seq_len
        self.enc_in = default_config.enc_in
        self.fusion_mode = default_config.fusion_mode
        self.latent_dim = default_config.latent_dim

        self.recon_decoder = nn.Sequential(
            copy.deepcopy(self.encoder.encoder),
            nn.Linear(self.d_model, self.seq_len)
        )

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
                nn.Linear(1024 * 2, 1024),
                ResidualAdd(nn.Sequential(
                    nn.GELU(),
                    nn.Linear(1024, 1024),
                    nn.Dropout(0.2),
                )),
                nn.LayerNorm(1024)
            )
        elif self.fusion_mode == "gating":
            self.gate_layer = nn.Sequential(
                nn.Linear(1024 * 2, 1024),
                nn.Sigmoid()
            )
        elif self.fusion_mode == "gating_uni_dim":
            self.gate_layer = nn.Sequential(
                nn.Linear(1024 * 2, 1),
                nn.Sigmoid()
            )

        self.ema_decay = default_config.ema_decay
        self.num_concepts = default_config.num_concepts

        self.low_proj = nn.Linear(default_config.align_img_feature_dim, self.d_model)
        self.high_proj = nn.Linear(default_config.align_img_feature_dim, self.d_model)
        # self.low_proj = nn.Linear(self.d_model, default_config.align_img_feature_dim)
        # self.high_proj = nn.Linear(self.d_model, default_config.align_img_feature_dim)

        # 原型记忆库，可以是一个nn.Embedding层，但我们手动更新它
        # register_buffer使其成为模型状态的一部分，但不参与梯度更新
        self.register_buffer("prototypes", torch.randn(self.num_concepts, self.latent_dim))
        
    def forward(self, x, subject_ids):
        x_seman, cls_token, register_tokens, x_recon, x_seman_low, x_seman_high = self.encoder(x, None, subject_ids)  # (b, 23, d)

        out, fusion_out = self.proj(x_seman)

        return out, cls_token, register_tokens, x_seman, x_recon, fusion_out, x_seman_low, x_seman_high  # 返回投影后的特征、cls token、语义编码和重建编码

    def hierarchical_align(self, neurons_low, low_img_features, neurons_high, high_img_features):
        # 低层次对齐
        # neurons_low = self.low_proj(neurons_low)
        low_img_features = self.low_proj(low_img_features)
        neurons_low = neurons_low.mean(dim=1)
        low_loss = F.mse_loss(neurons_low, low_img_features)

        # 高层次对齐
        # neurons_high = self.high_proj(neurons_high)
        high_img_features = self.high_proj(high_img_features)
        neurons_high = neurons_high.mean(dim=1)
        high_loss = F.mse_loss(neurons_high, high_img_features)

        return 0.5 * (low_loss + high_loss)
    
    def proj(self, x):
        x = self.self_attn_layer(x, x, x, attn_mask=None)

        x = self.enc_eeg(x)

        fusion_out = None
        if self.fusion_branch:
            if self.use_eeg_model_proj:
                adapter_out = self.eeg_model.adapter(x)
            else:
                adapter_out = self.adapter(x)
            # fusion_out = self.fusion_branch_proj(fusion_out)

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

    def decode(self, x, cls_token, register_tokens):
        if register_tokens is not None:
            x = torch.cat((register_tokens, x), dim=1)  # Add register tokens at the beginning
        x = torch.cat((cls_token.unsqueeze(1), x), dim=1)  # Add cls_token at the beginning

        x = self.recon_decoder(x)

        x = x[:, 1:]
        if register_tokens is not None:
            x = x[:, self.num_register_tokens:]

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


class RidgeRegression(nn.Module):
    # make sure to add weight_decay when initializing optimizer to enable regularization
    def __init__(self, input_sizes=(10999, 10212, 8128), out_features=1024, joint_train=False, configs=None): 
        super(RidgeRegression, self).__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.out_features = out_features
        self.linears = nn.ModuleList([  # 每个被试一个线性层
                nn.Linear(input_size, out_features) for input_size in input_sizes
            ])
        
    def forward(self, x, subject_ids):
        out = self.linears[subject_ids[0].item() - 1](x)
        return out
    

class MLP(nn.Module):
    def __init__(self, in_dims=(10999, 10212, 8128), proj_dim=1024, drop=0.2, joint_train=False, configs=None):
        super(MLP, self).__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim)
            ) for in_dim in in_dims
        ])

    def forward(self, x, subject_ids):
        out = self.mlps[subject_ids[0].item() - 1](x)
        return out

    
def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    if match:
        return int(match.group())
    return None

def train_model(sub, eeg_model, dataloader, optimizer, device, text_features_all, img_features_all, config):
    eeg_model.train()
    text_features_all = text_features_all.to(device).float() # (n_cls, d)
    img_features_all = (img_features_all[::12]).to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    # alpha=0.99
    features_list = []  # List to store features
    save_features= True
    clip_loss_func = ClipLoss()
    mse_loss_func = nn.MSELoss()
    loss_recon, loss_concept_clip, loss_align_proto, loss_proto_clip, loss_hierarchical_align = \
        torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device), torch.zeros((1,), device=device)
    # mmd_loss_func = MMD_loss()
    for batch_idx, (_, eeg_data, labels, text, text_features, img, img_features, sub_ids, low_img_features, high_img_features) in enumerate(dataloader):
        eeg_data = eeg_data.to(device)
        text_features = text_features.to(device).float()
        img_features = img_features.to(device).float()
        labels = labels.to(device)
        low_img_features = low_img_features.to(device).float()
        high_img_features = high_img_features.to(device).float()
        
        optimizer.zero_grad()
        
        batch_size = eeg_data.size(0)  # Assuming the first element is the data tensor
        subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
        subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
        eeg_features, cls_token, register_tokens, _, recon_latent, _, eeg_features_low, eeg_features_high = eeg_model(eeg_data, subject_ids)
        
        # features_list.append(eeg_features)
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
            recon = eeg_model.decode(recon_latent, cls_token, register_tokens)
            loss_recon = F.mse_loss(recon, eeg_data)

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
            loss_hierarchical_align = eeg_model.hierarchical_align(eeg_features_low, low_img_features, eeg_features_high, high_img_features)

        # # e) MMD损失 (L_mmd_subj) - 最小化被试间偏移
        # loss_mmd_subj = 0.0
        # unique_subject_ids = torch.unique(subject_ids)
        
        # # 计算所有被试对之间的MMD
        # if len(unique_subject_ids) > 1:
        #     for i in range(len(unique_subject_ids)):
        #         for j in range(i + 1, len(unique_subject_ids)):
        #             subj_i_latents = eeg_features[subject_ids == unique_subject_ids[i]]
        #             subj_j_latents = eeg_features[subject_ids == unique_subject_ids[j]]
        #             loss_mmd_subj += mmd_loss_func(subj_i_latents, subj_j_latents)

        loss = loss_recon + loss_concept_clip + 0.5 * loss_align_proto + loss_proto_clip + 0.1 * loss_hierarchical_align
        # loss = img_loss + 0.5 * loss_mmd_subj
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


def evaluate_model(sub, eeg_model, dataloader, device, text_features_all, img_features_all, k, config):
    eeg_model.eval()

    all_fmri_features = []
    subject_metrics = {}

    text_features_all = text_features_all.to(device).float()
    img_features_all = (img_features_all[::12]).to(device).float()
    # img_features_all = (img_features_all.reshape(-1, 12, *img_features_all.shape[1:])).mean(1).to(device).float()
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
            text_features = text_features.to(device).float()
            labels = labels.to(device)
            img_features = img_features.to(device).float()
            
            batch_size = eeg_data.size(0)  # Assuming the first element is the data tensor
            subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
            subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
            eeg_features, cls_token, register_tokens, _, recon_latent, _, _, _ = eeg_model(eeg_data, subject_ids)
            # if config.eval:
            #     all_fmri_features.append(eeg_features.detach().cpu())

            logit_scale = eeg_model.logit_scale 
            # print(eeg_features.type, text_features.type, img_features.type)
            # a) 概念驱动的对比损失 (L_concept_clip)
            if not config.wo_loss_concept_clip:
                loss_concept_clip = 0.2 * clip_loss_func(eeg_features, img_features, logit_scale) + mse_loss_func(eeg_features, img_features)
            # text_loss = clip_loss_func(eeg_features, text_features, logit_scale)
            # loss = img_loss*alpha + text_loss*(1-alpha)
             # b) 自监督重建 (L_recon)
            if not config.wo_loss_recon:
                recon = eeg_model.decode(recon_latent, cls_token, register_tokens)
                loss_recon = F.mse_loss(recon, eeg_data)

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
                
                if k==87:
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
                elif k == 50:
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

    if all_fmri_features:
        all_fmri_features = torch.cat(all_fmri_features, dim=0)
        torch.save(all_fmri_features, f"./visualization/test_fmri_features.pt")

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
        test_loss, test_accuracy, top5_acc, test_subject_results = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,k=87, config=config)
        if not config.wo_loss_concept_clip or config.eval:
            _, v2_acc, _, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 2, config=config)
            _, v4_acc, _, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 4, config=config)
            _, v10_acc, _, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 10, config=config)
            _, v50_acc, v50_top5_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=50, config=config)
            _, v100_acc, v100_top5_acc = test_loss, test_accuracy, top5_acc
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
    parser.add_argument('--data_path', type=str, default='/usr/data/data/THINGS_fMRI/Preprocessed_rerank_roi_patch256', help='Path to data')
    parser.add_argument('--output_dir', type=str, default='./outputs/contrast', help='Directory to save output results')
    parser.add_argument('--project', type=str, default='fmri2image', help='Project name for logging')
    parser.add_argument('--entity', type=str, default="hitszjige", help='WandB entity name')
    parser.add_argument('--name', type=str, default="BrainStrata_fMRI_retrieval", help='Experiment name')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=40, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--insubject', action='store_true', default=False, help='Flag to indicate within-subject training')
    parser.add_argument('--encoder_type', type=str, default='ATMS', choices=['ATMS', 'EEGNetv4_Encoder', 'ATCNet_Encoder', 'EEGConformer_Encoder', 'EEGITNet_Encoder', 'ShallowFBCSPNet_Encoder', 'RidgeRegression', 'MLP'], help='Encoder type')
    parser.add_argument('--logger', action='store_true', default=False, help='Enable logging')
    parser.add_argument('--gpu', type=str, default='cuda:0', help='GPU device to use')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu', help='Device to run on (cpu or gpu)')
    parser.add_argument('--joint_train', action='store_true', default=False, help='Flag to indicate joint subject training (default: False)')
    parser.add_argument('--sub', type=str, default='sub-01', help='Subject ID to use for testing (default: sub-01)')
    parser.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03'], help='List of subject IDs (default: sub-01 to sub-10)')
    parser.add_argument('--depth', type=int, default=4, help='Number of encoder layers (depth)')  # 新增depth参数    
    parser.add_argument('--no_ave', action='store_true', default=False, help='Do not average the test data within the same concept')
    parser.add_argument('--dual_branch', action='store_true', default=False, help='Use dual-branch (seman and recon) encoder')
    parser.add_argument('--num_register_tokens', type=int, default=0, help='Number of register tokens')
    parser.add_argument('--eval', action='store_true', default=False, help='Evaluate the model')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to the checkpoint file')
    parser.add_argument('--pos_embed', action='store_true', default=False, help='Employ positional embedding')

    parser.add_argument('--wo_loss_recon', action='store_true', default=False, help='Do not use intra-modal reconstruction loss')
    parser.add_argument('--wo_loss_concept_clip', action='store_true', default=False, help='Do not use brain-image contrastive loss')
    parser.add_argument('--wo_loss_proto', action='store_true', default=False, help='Do not use prototype loss')
    parser.add_argument('--wo_loss_hierarchical_align', action='store_true', default=False, help='Do not use hierarchical alignment loss')

    parser.add_argument('--eeg_ckpt_path', type=str, default=None, help='Path to the EEG model checkpoint file')

    parser.add_argument('--align_img_feature_dim', type=int, default=1280, help='Dimension of the hierarchically aligned image features')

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
    eeg_model = globals()[args.encoder_type](joint_train=True, configs=args, hier_align=not args.wo_loss_hierarchical_align)
    eeg_model.to(device)

    exclude_list = ["recon_decoder", "self_attn_layer", "enc_eeg", "proj_eeg"]
    total, trainable = get_filtered_parameter_count(eeg_model, exclude_modules=exclude_list)
    print(f"Total parameters after filtering: {total}")
    print(f"Trainable parameters after filtering: {trainable}")

    if args.eval:
        args.epochs = 1

    if args.ckpt_path is not None:
        print(f"Loading model from {args.ckpt_path}")
        eeg_model.load_state_dict(torch.load(args.ckpt_path, map_location=device), strict=False)
    
    optimizer = torch.optim.AdamW(itertools.chain(eeg_model.parameters()), lr=args.lr)
    
    train_dataset = fMRIDataset(data_path, adap_subject=sub, subjects=subjects, train=True, padding=False, no_ave=args.no_ave, hier_align=True, align_img_feature_dim=args.align_img_feature_dim, low_level_layer=args.low_level_layer, high_level_layer=args.high_level_layer)
    test_dataset = fMRIDataset(data_path, adap_subject=sub, subjects=subjects, train=False, padding=False, no_ave=args.no_ave)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False)

    text_features_train_all = train_dataset.text_features
    text_features_test_all = test_dataset.text_features
    img_features_train_all = train_dataset.img_features
    img_features_test_all = test_dataset.img_features

    results = main_train_loop(sub, current_time, eeg_model, train_loader, test_loader, optimizer, device, 
                                text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config=args, logger=args.logger)

            
if __name__ == '__main__':
    main()
