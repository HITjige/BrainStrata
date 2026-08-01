import os

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

os.environ["WANDB_API_KEY"] = ""
os.environ["WANDB_MODE"] = 'offline'

import numpy as np
import torch.nn as nn
import sys
sys.path.append("..")
from eegdatasets_joint_subjects import EEGDataset
from megdatasets_joint_subjects_rerank import MEGDataset
from fmri_datasets_joint_subjects_rerank import fMRIDataset, cfg
from eeg_fmri_datasets_joint_subjects_rerank import EEGMEGfMRIDataset

import random
from util import wandb_logger, seed_everything, update_configs

import re
import numpy as np
from loss import ClipLoss
import argparse
from torch import nn
from torch.optim import AdamW
from retrieval_joint_train_fMRI_medformer_rerank_roi_patch_hier_align import ATMS as FMRIEncoder, Config as fMRIConfig
from retrieval_joint_train_EEG_CBraMod_unified_len_hier_align import TSSAR as EEGEncoder, Config as EEGConfig
from retrieval_joint_train_MEG_CBraMod_unified_len_hier_align import TSSAR as MEGEncoder, Config as MEGConfig
import argparse
import datetime
import numpy as np
import os
import copy

import torch

from model_utils.GRL import GradientReversalLayer

import warnings
warnings.filterwarnings("ignore")
    
def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    if match:
        return int(match.group())
    return None

def fix_bn(m):
    # 冻结 BatchNorm 层
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()


class UnifiedEncoder(nn.Module):
    def __init__(self, modalities={"eeg": 10, "meg": 4, "fmri": 3}, joint_train=False, **configs):
        super(UnifiedEncoder, self).__init__()
        self.modalities = modalities
        self.joint_train = joint_train

        self.eeg_encoder = EEGEncoder(joint_train=joint_train, configs=configs["EEG_config"])
        if "meg" in modalities:
            self.meg_encoder = MEGEncoder(joint_train=joint_train, configs=configs["MEG_config"])
        if "fmri" in modalities:
            self.fmri_encoder = FMRIEncoder(joint_train=joint_train, configs=configs["fMRI_config"])
        config = configs["config"]

        if not config.wo_shared_decoder:
            shared_modules = ["self_attn_layer", "enc_eeg", "proj_eeg"]
            for module_name in shared_modules:
                eeg_module = getattr(self.eeg_encoder, module_name)
                if "meg" in modalities:
                    setattr(self.meg_encoder, module_name, eeg_module)
                if "fmri" in modalities:
                    setattr(self.fmri_encoder, module_name, eeg_module)

        if config.share_prototypes:
            if "meg" in modalities:
                self.meg_encoder.prototypes = self.eeg_encoder.prototypes[:len(self.meg_encoder.prototypes)]
            if "fmri" in modalities:
                self.fmri_encoder.prototypes = self.eeg_encoder.prototypes[:len(self.fmri_encoder.prototypes)]

        self.domain_adaptation = config.domain_adaptation
        if self.domain_adaptation:
            # 梯度反转层
            self.grl = GradientReversalLayer(config.lambda_val)
            # 模态判别器
            self.modality_discriminator = nn.Sequential(
                copy.deepcopy(self.eeg_encoder.enc_eeg),
                nn.Linear(37 * 64, 1024),
                nn.LayerNorm(1024),
                nn.GELU(),
                nn.Linear(1024, len(modalities)), # 输出一个logit值
                # Sigmoid将在损失函数中应用
            )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_scale_clip = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x, subject_ids, cur_modality="eeg"):
        pass
    

def train_model(unified_model, dataloader, optimizer, device, text_features_all, img_features_all, config, eval_modality='eeg', epoch=0):
    unified_model.train()
    
    total_loss = 0
    total_loss_recon = 0
    total_loss_concept_clip = 0
    total_loss_fusion = 0
    total_loss_adversarial = 0
    total_loss_hierarchical_align = 0
    alpha = 1.0
    clip_loss_func = ClipLoss()
    mse_loss_func = nn.MSELoss()
    # adversarial_loss_fn = nn.BCEWithLogitsLoss()
    adversarial_loss_fn = nn.CrossEntropyLoss()
    loss = torch.zeros((1,), device=device)
    
    for batch_idx, data in enumerate(dataloader):
        loss_recon = loss_concept_clip = loss_fusion = loss_align_proto = loss_proto_clip = loss_adversarial = loss_hierarchical_align = torch.zeros((1,), device=device)
        lambda_recon, lambda_concept_clip, lambda_fusion, lambda_proto, lambda_adversarial, lambda_hier_align = 0.0, 1.0, 0.0, 0.0, 1.0, 1.0

        eeg_data, eeg_sub_ids, eeg_image_features, eeg_text_features, eeg_labels, eeg_low_img_features, eeg_high_img_features = data["eeg"]
        eeg_data = eeg_data.to(device).float()
        eeg_image_features = eeg_image_features.to(device).float()
        eeg_text_features = eeg_text_features.to(device).float()
        eeg_clip_features = alpha * eeg_image_features + (1 - alpha) * eeg_text_features
        eeg_low_img_features = eeg_low_img_features.to(device).float()
        eeg_high_img_features = eeg_high_img_features.to(device).float()
        eeg_subject_ids = [extract_id_from_string(sub_id) for sub_id in eeg_sub_ids]
        eeg_subject_ids = torch.tensor(eeg_subject_ids, dtype=torch.long).to(device) - 1
        
        if "meg" in unified_model.modalities:
            meg_data, meg_sub_ids, meg_image_features, meg_text_features, meg_labels, meg_low_img_features, meg_high_img_features = data["meg"]
            meg_data = meg_data.to(device).float()
            meg_image_features = meg_image_features.to(device).float()
            meg_text_features = meg_text_features.to(device).float()
            meg_clip_features = alpha * meg_image_features + (1 - alpha) * meg_text_features
            meg_low_img_features = meg_low_img_features.to(device).float()
            meg_high_img_features = meg_high_img_features.to(device).float()
            meg_subject_ids = [extract_id_from_string(sub_id) for sub_id in meg_sub_ids]
            meg_subject_ids = torch.tensor(meg_subject_ids, dtype=torch.long).to(device) - 1
        
        if "fmri" in unified_model.modalities:
            fmri_data, fmri_sub_ids, fmri_image_features, fmri_text_features, fmri_labels, fmri_mask, match_mask, fmri_low_img_features, fmri_high_img_features = data["fmri"]
            fmri_data = fmri_data.to(device).float()
            fmri_image_features = fmri_image_features.to(device).float()
            fmri_text_features = fmri_text_features.to(device).float()
            fmri_clip_features = alpha * fmri_image_features + (1 - alpha) * fmri_text_features
            fmri_low_img_features = fmri_low_img_features.to(device).float()
            fmri_high_img_features = fmri_high_img_features.to(device).float()
            fmri_subject_ids = [extract_id_from_string(sub_id) for sub_id in fmri_sub_ids]
            fmri_subject_ids = torch.tensor(fmri_subject_ids, dtype=torch.long).to(device) - 1

        batch_size = eeg_data.size(0)
        
        # 编码
        proj_eeg_latent, _, eeg_fusion_latent, eeg_latent, eeg_latent_low, eeg_latent_high, mask = unified_model.eeg_encoder(eeg_data, eeg_subject_ids, do_proj=True, training=True)
        if "meg" in unified_model.modalities:
            proj_meg_latent, _, meg_fusion_latent, meg_latent, meg_latent_low, meg_latent_high, mask = unified_model.meg_encoder(meg_data, meg_subject_ids, do_proj=True, training=True)
        if "fmri" in unified_model.modalities:
            proj_fmri_latent, fmri_cls_token, fmri_register_tokens, fmri_latent, fmri_recon_latent, fmri_fusion_latent, fmri_latent_low, fmri_latent_high = unified_model.fmri_encoder(fmri_data, fmri_subject_ids)

        if not config.wo_loss_fusion and config.fusion_branch:
            eeg_fusion_latent_norm = eeg_fusion_latent / eeg_fusion_latent.norm(p=2, dim=-1, keepdim=True)
            if "meg" in unified_model.modalities:
                meg_fusion_latent_norm = meg_fusion_latent / meg_fusion_latent.norm(p=2, dim=-1, keepdim=True)
            if "fmri" in unified_model.modalities:
                fmri_fusion_latent_norm = fmri_fusion_latent / fmri_fusion_latent.norm(p=2, dim=-1, keepdim=True)

            if "meg" in unified_model.modalities:
                eeg_meg_sim_matrix = eeg_fusion_latent_norm @ meg_fusion_latent_norm.t() * unified_model.logit_scale
                meg_eeg_sim_matrix = meg_fusion_latent_norm @ eeg_fusion_latent_norm.t() * unified_model.logit_scale
            
            if "fmri" in unified_model.modalities:
                eeg_fmri_sim_matrix = eeg_fusion_latent_norm @ fmri_fusion_latent_norm.t() * unified_model.logit_scale
                fmri_eeg_sim_matrix = fmri_fusion_latent_norm @ eeg_fusion_latent_norm.t() * unified_model.logit_scale

            if "meg" in unified_model.modalities and "fmri" in unified_model.modalities:
                meg_fmri_sim_matrix = meg_fusion_latent_norm @ fmri_fusion_latent_norm.t() * unified_model.logit_scale
                fmri_meg_sim_matrix = fmri_fusion_latent_norm @ meg_fusion_latent_norm.t() * unified_model.logit_scale

        # 计算损失
        # a) 自监督重建损失
        # if not config.wo_loss_recon:
        #     loss_recon = mse_loss_fn(eeg_recon, eeg_data)
        #     loss_recon = loss_recon + mse_loss_fn(fmri_recon, fmri_data)
        #     loss_recon = loss_recon / lambda_recon

        # b) 概念驱动的对比损失
        if not config.wo_loss_concept_clip:
            loss_concept_clip = 0.2 * clip_loss_func(proj_eeg_latent, eeg_clip_features, unified_model.eeg_encoder.logit_scale)
            if not config.wo_loss_mse:
                loss_concept_clip = loss_concept_clip + mse_loss_func(proj_eeg_latent, eeg_clip_features)
            if "meg" in unified_model.modalities:
                loss_concept_clip = loss_concept_clip + 0.2 * clip_loss_func(proj_meg_latent, meg_clip_features, unified_model.meg_encoder.logit_scale)
                if not config.wo_loss_mse:
                    loss_concept_clip = loss_concept_clip + mse_loss_func(proj_meg_latent, meg_clip_features)
                lambda_concept_clip += 1.0
            if "fmri" in unified_model.modalities:
                loss_concept_clip = loss_concept_clip + clip_loss_func(proj_fmri_latent, fmri_clip_features, unified_model.fmri_encoder.logit_scale)
                if not config.wo_loss_mse:
                    loss_concept_clip = loss_concept_clip + mse_loss_func(proj_fmri_latent, fmri_clip_features)
                lambda_concept_clip += 1.0
            loss_concept_clip = loss_concept_clip / lambda_concept_clip

        # c) 跨模态对比损失
        if not config.wo_loss_fusion and config.fusion_branch:
            # loss_fusion = mse_loss_fn(eeg_fmri_sim_matrix, eeg_fmri_clip_sim_matrix)
            if "meg" in unified_model.modalities:
                eeg_meg_clip_sim_matrix = meg_eeg_clip_sim_matrix = torch.eye(batch_size, device=device)
                eeg_meg_loss_fusion = 0.2 * (F.cross_entropy(eeg_meg_sim_matrix, eeg_meg_clip_sim_matrix) + \
                    F.cross_entropy(meg_eeg_sim_matrix, meg_eeg_clip_sim_matrix))
                # if len(unified_model.modalities) == 3:
                #     eeg_meg_loss_fusion = eeg_meg_loss_fusion * torch.exp(-unified_model.s_EM) + unified_model.s_EM
                loss_fusion = loss_fusion + eeg_meg_loss_fusion
                lambda_fusion += 2.0

            if "fmri" in unified_model.modalities:
                eeg_fmri_clip_sim_matrix = fmri_eeg_clip_sim_matrix = torch.eye(batch_size, device=device)
                eeg_fmri_loss_fusion = F.cross_entropy(eeg_fmri_sim_matrix, eeg_fmri_clip_sim_matrix) + \
                    F.cross_entropy(fmri_eeg_sim_matrix, fmri_eeg_clip_sim_matrix)
                # if len(unified_model.modalities) == 3:
                #     eeg_fmri_loss_fusion = eeg_fmri_loss_fusion * torch.exp(-unified_model.s_EF) + unified_model.s_EF
                loss_fusion = loss_fusion + eeg_fmri_loss_fusion
                lambda_fusion += 2.0
            
            if "meg" in unified_model.modalities and "fmri" in unified_model.modalities:
                meg_fmri_clip_sim_matrix = fmri_meg_clip_sim_matrix = torch.eye(batch_size, device=device)
                meg_fmri_loss_fusion = 0.2 * (F.cross_entropy(meg_fmri_sim_matrix, meg_fmri_clip_sim_matrix) + \
                    F.cross_entropy(fmri_meg_sim_matrix, fmri_meg_clip_sim_matrix))
                # if len(unified_model.modalities) == 3:
                #     meg_fmri_loss_fusion = meg_fmri_loss_fusion * torch.exp(-unified_model.s_MF) + unified_model.s_MF
                loss_fusion = loss_fusion + meg_fmri_loss_fusion
                lambda_fusion += 2.0

            loss_fusion = loss_fusion / lambda_fusion

        if not config.wo_loss_proto:
            # d) 原型对齐损失 (L_align_proto)
            # 从记忆库中获取当前批次样本对应的原型
            if "meg" in unified_model.modalities:
                meg_target_prototypes = unified_model.meg_encoder.prototypes[meg_labels]
                loss_align_proto = loss_align_proto + mse_loss_func(proj_meg_latent, meg_target_prototypes.detach())
                lambda_proto += 1.0
            if "fmri" in unified_model.modalities:
                fmri_target_prototypes = unified_model.fmri_encoder.prototypes[fmri_labels]
                loss_align_proto = loss_align_proto + mse_loss_func(proj_fmri_latent, fmri_target_prototypes.detach())
                lambda_proto += 1.0
            if not config.wo_eeg_fusion_branch:
                eeg_target_prototypes = unified_model.eeg_encoder.prototypes[eeg_labels]
                loss_align_proto = loss_align_proto + mse_loss_func(proj_eeg_latent, eeg_target_prototypes.detach())
                lambda_proto += 1.0
            loss_align_proto = loss_align_proto / lambda_proto

            # e) 原型对比损失 (L_proto_clip)
            # 获取当前批次中出现的所有唯一concept的原型
            if "meg" in unified_model.modalities:
                meg_active_prototypes = unified_model.meg_encoder.prototypes[meg_labels]
                loss_proto_clip = loss_proto_clip + clip_loss_func(meg_active_prototypes, meg_clip_features, unified_model.meg_encoder.logit_scale)
            if "fmri" in unified_model.modalities:
                fmri_active_prototypes = unified_model.fmri_encoder.prototypes[fmri_labels]
                loss_proto_clip = loss_proto_clip + clip_loss_func(fmri_active_prototypes, fmri_clip_features, unified_model.fmri_encoder.logit_scale)
            if not config.wo_eeg_fusion_branch:
                eeg_active_prototypes = unified_model.eeg_encoder.prototypes[eeg_labels]
                loss_proto_clip = loss_proto_clip + clip_loss_func(eeg_active_prototypes, eeg_clip_features, unified_model.eeg_encoder.logit_scale)
            loss_proto_clip = loss_proto_clip / lambda_proto

        # f) 分层对齐损失 (L_hierarchical_align)
        # 对齐不同层次的神经特征与对应层次的图像特征
        if not config.wo_loss_hierarchical_align:
            loss_hierarchical_align = unified_model.eeg_encoder.hierarchical_align(eeg_latent_low, eeg_low_img_features, eeg_latent_high, eeg_high_img_features)
            if "meg" in unified_model.modalities:
                loss_hierarchical_align = loss_hierarchical_align + unified_model.meg_encoder.hierarchical_align(meg_latent_low, meg_low_img_features, meg_latent_high, meg_high_img_features)
                lambda_hier_align += 1.0
            if "fmri" in unified_model.modalities:
                loss_hierarchical_align = loss_hierarchical_align + unified_model.fmri_encoder.hierarchical_align(fmri_latent_low, fmri_low_img_features, fmri_latent_high, fmri_high_img_features)
                lambda_hier_align += 1.0
            loss_hierarchical_align = loss_hierarchical_align / lambda_hier_align

        # g) 域适应损失
        if config.domain_adaptation:
            z_combined = eeg_latent
            modality_label = 0
            eeg_domain_labels = torch.full((batch_size,), modality_label, dtype=torch.long, device=device)
            domain_labels = eeg_domain_labels
            if "meg" in unified_model.modalities:
                z_combined = torch.cat([z_combined, meg_latent], dim=0)
                modality_label += 1
                meg_domain_labels = torch.full((batch_size,), modality_label, dtype=torch.long, device=device)
                domain_labels = torch.cat([domain_labels, meg_domain_labels], dim=0)
            if "fmri" in unified_model.modalities:
                z_combined = torch.cat([z_combined, fmri_latent], dim=0)
                modality_label += 1
                fmri_domain_labels = torch.full((batch_size,), modality_label, dtype=torch.long, device=device)
                domain_labels = torch.cat([domain_labels, fmri_domain_labels], dim=0)
            z_combined = unified_model.grl(z_combined)
            domain_logits = unified_model.modality_discriminator(z_combined)
            
            loss_adversarial = adversarial_loss_fn(domain_logits, domain_labels) / lambda_adversarial
                    
        # 总损失与反向传播
        loss = (lambda_recon * loss_recon + 
                lambda_concept_clip * loss_concept_clip + 
                lambda_fusion * 0.5 * loss_fusion +
                lambda_proto * (0.5 * loss_align_proto + loss_proto_clip) +
                lambda_adversarial * 0.5 * loss_adversarial +
                lambda_hier_align * 0.1 * loss_hierarchical_align)
        
        optimizer.zero_grad()

        # =====================================================================
        # 梯度冲突分析
        # =====================================================================
        # if "meg" in unified_model.modalities and "fmri" in unified_model.modalities:
        #     # 1. 定义我们要观察的“共享参数”
        #     # 这里选择共享的 self_attn_layer 和 proj_eeg 作为观察对象
        #     shared_params = list(unified_model.eeg_encoder.self_attn_layer.parameters()) + \
        #                     list(unified_model.eeg_encoder.enc_eeg.parameters()) + \
        #                     list(unified_model.eeg_encoder.proj_eeg.parameters())
            
        #     shared_params = [p for p in shared_params if p.requires_grad]

        #     # 2. 剥离出各个模态专属的 Loss
        #     # 注意：这里需要重新单独算一下，或者你在前面计算时把它们存成单独的变量
        #     loss_eeg_specific = clip_loss_func(proj_eeg_latent, eeg_clip_features, unified_model.eeg_encoder.logit_scale) + \
        #                         mse_loss_func(proj_eeg_latent, eeg_clip_features)
        #     loss_fmri_specific = clip_loss_func(proj_fmri_latent, fmri_clip_features, unified_model.fmri_encoder.logit_scale) + \
        #                          mse_loss_func(proj_fmri_latent, fmri_clip_features)
        #     loss_meg_specific = clip_loss_func(proj_meg_latent, meg_clip_features, unified_model.meg_encoder.logit_scale) + \
        #                         mse_loss_func(proj_meg_latent, meg_clip_features)

        #     # 3. 使用 autograd.grad 独立计算梯度
        #     grad_eeg = torch.autograd.grad(loss_eeg_specific, shared_params, retain_graph=True, allow_unused=True)
        #     grad_fmri = torch.autograd.grad(loss_fmri_specific, shared_params, retain_graph=True, allow_unused=True)
        #     grad_meg = torch.autograd.grad(loss_meg_specific, shared_params, retain_graph=True, allow_unused=True)

        #     # 4. 将梯度展平并拼接成一维向量
        #     def flatten_grads(grads):
        #         return torch.cat([g.contiguous().view(-1) for g in grads if g is not None])

        #     vec_grad_eeg = flatten_grads(grad_eeg)
        #     vec_grad_fmri = flatten_grads(grad_fmri)
        #     vec_grad_meg = flatten_grads(grad_meg)

        #     # 5. 计算梯度之间的余弦相似度
        #     cos_sim_eeg_fmri = F.cosine_similarity(vec_grad_eeg.unsqueeze(0), vec_grad_fmri.unsqueeze(0)).item()
        #     cos_sim_meg_fmri = F.cosine_similarity(vec_grad_meg.unsqueeze(0), vec_grad_fmri.unsqueeze(0)).item()
        #     cos_sim_eeg_meg = F.cosine_similarity(vec_grad_eeg.unsqueeze(0), vec_grad_meg.unsqueeze(0)).item()

        #     # 6. 打印出来
        #     print(f"Grad Sim [EEG-fMRI]: {cos_sim_eeg_fmri:.4f} | [MEG-fMRI]: {cos_sim_meg_fmri:.4f} | [EEG-MEG]: {cos_sim_eeg_meg:.4f}")

        # Backward pass and optimization
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(unified_model.parameters(), max_norm=1.0)
        
        optimizer.step()
    
        total_loss += loss.item()
        total_loss_recon += loss_recon.item()
        total_loss_concept_clip += loss_concept_clip.item()
        total_loss_fusion += loss_fusion.item()
        total_loss_adversarial += loss_adversarial.item()
        total_loss_hierarchical_align += loss_hierarchical_align.item()

        if not config.wo_loss_proto:
            # 更新原型 (EMA)
            if not config.share_prototypes:
                if "meg" in unified_model.modalities:
                    unified_model.meg_encoder.update_prototypes(proj_meg_latent.detach(), meg_labels)
                if "fmri" in unified_model.modalities:
                    unified_model.fmri_encoder.update_prototypes(proj_fmri_latent.detach(), fmri_labels)
                if not config.wo_eeg_fusion_branch:
                    unified_model.eeg_encoder.update_prototypes(proj_eeg_latent.detach(), eeg_labels)
            else:
                unified_model.eeg_encoder.update_prototypes(torch.cat([proj_meg_latent.detach(), proj_fmri_latent.detach(), proj_eeg_latent.detach()]), \
                                                            torch.cat([meg_labels, fmri_labels, eeg_labels]))

        del eeg_data, eeg_sub_ids, eeg_image_features, eeg_text_features, eeg_clip_features, eeg_low_img_features, eeg_high_img_features
        if "meg" in unified_model.modalities:
            del meg_data, meg_sub_ids, meg_image_features, meg_text_features, meg_clip_features, meg_low_img_features, meg_high_img_features
        if "fmri" in unified_model.modalities:
            del fmri_data, fmri_sub_ids, fmri_image_features, fmri_text_features, fmri_mask, match_mask, fmri_clip_features, fmri_low_img_features, fmri_high_img_features

    average_loss = total_loss / (batch_idx + 1)
    average_loss_recon = total_loss_recon / (batch_idx+1)
    average_loss_concept_clip = total_loss_concept_clip / (batch_idx+1)
    average_loss_fusion = total_loss_fusion / (batch_idx+1)
    average_loss_adversarial = total_loss_adversarial / (batch_idx+1)
    average_loss_hierarchical_align = total_loss_hierarchical_align / (batch_idx+1)

    return average_loss, average_loss_recon, average_loss_concept_clip, average_loss_fusion, average_loss_adversarial, average_loss_hierarchical_align

def evaluate_retrieval(unified_model, dataloader, device, text_features_all, img_features_all, k, config, eval_modality='eeg'):
    unified_model.eval()

    text_features_all = text_features_all[eval_modality].to(device).float()
    if eval_modality=='eeg':
        img_features_all = img_features_all[eval_modality].to(device).float()
    elif eval_modality=='meg' or eval_modality=='fmri':
        img_features_all = (img_features_all[eval_modality][::12]).to(device).float()

    total_loss = 0
    correct = 0
    total = 0
    top5_correct = 0
    top5_correct_count = 0
    # Get all unique classes
    all_labels = set(range(text_features_all.size(0)))
    top5_acc = 0
    clip_loss_func = ClipLoss()
    batch_idx = 0
    img_features_all = img_features_all.float()  # 转换为 float16
    text_features_all = text_features_all.float()  # 转换为 float16

    print(f"img_features_all: {img_features_all.shape}, text_features_all: {text_features_all.shape}, all_labels: {len(all_labels)}")

    with torch.no_grad():
        for batch_idx, (modal, data, labels, text, text_features, img, img_features, sub_ids) in enumerate(dataloader):
            data = data.to(device)
            # text_features = text_features.to(device).float()
            labels = labels.to(device)
            img_features = img_features.to(device).float()
            
            batch_size = data.size(0) 
            subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
            subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
            
            if eval_modality == 'eeg':
                proj_latent, _, fusion_latent, latent, latent_low, latent_high, mask = unified_model.eeg_encoder(data, subject_ids, do_proj=True, training=False)
                logit_scale = unified_model.eeg_encoder.logit_scale.float()

            elif eval_modality == 'meg':
                proj_latent, _, fusion_latent, latent, latent_low, latent_high, mask = unified_model.meg_encoder(data, subject_ids, do_proj=True, training=False)
                logit_scale = unified_model.meg_encoder.logit_scale.float()

            elif eval_modality == 'fmri':
                proj_latent, cls_token, register_tokens, latent, recon_latent, _, latent_low, latent_high = unified_model.fmri_encoder(data, subject_ids)
                logit_scale = unified_model.fmri_encoder.logit_scale.float()
            
            img_loss = clip_loss_func(proj_latent, img_features, logit_scale)
    
            loss = img_loss
        
            total_loss += loss.item()
            
            for idx, label in enumerate(labels):
                # First, select k-1 classes excluding the correct class
                possible_classes = list(all_labels - {label.item()})
                selected_classes = random.sample(possible_classes, k-1) + [label.item()]
                selected_img_features = img_features_all[selected_classes]
                selected_text_features = text_features_all[selected_classes]
                
                if k==200 or k==87:
                    # Compute the corresponding logits
                    logits_img = logit_scale * proj_latent[idx] @ selected_img_features.T
                    logits_single = logits_img
                    # print("logits_single", logits_single.shape)
                    # Get the predicted class
                    predicted_label = selected_classes[torch.argmax(logits_single).item()] # (n_batch, ) in {0, 1, ..., n_cls-1}
                    if predicted_label == label.item():
                        # print("predicted_label", predicted_label)
                        correct += 1
                    
                    # logits_single is the model's output, shape (n_batch, n_classes)
                    # label is the true label, shape (n_batch,)
                    # Get the indices of the top-5 predictions
                    # print("logits_single", logits_single)
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                   
                    # Check if the true label is in the top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1                                
                    total += 1
                elif k == 50 or k == 100:
                    # For k=50 or 100, select k classes for evaluation
                    selected_classes = random.sample(possible_classes, k-1) + [label.item()]

                    logits_img = logit_scale * proj_latent[idx] @ selected_img_features.T
                    logits_single = logits_img
                    
                    predicted_label = selected_classes[torch.argmax(logits_single).item()]
                    if predicted_label == label.item():
                        correct += 1
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                   
                    # Check if the true label is in the top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1                                
                    total += 1
                elif k==2 or k==4 or k==10:
                    selected_classes = random.sample(possible_classes, k-1) + [label.item()]
                    # Compute the corresponding logits
                    logits_img = logit_scale * proj_latent[idx] @ selected_img_features.T
                    # logits_text = logit_scale * neural_features[idx] @ selected_text_features.T
                    # logits_single = (logits_text + logits_img) / 2.0
                    logits_single = logits_img
                    # print("logits_single", logits_single.shape)
                    # Get the predicted class
                    predicted_label = selected_classes[torch.argmax(logits_single).item()] # (n_batch, ) in {0, 1, ..., n_cls-1}
                    if predicted_label == label.item():
                        correct += 1
                    total += 1
                else:
                    print("Error.")
            del modal, data, labels, text, text_features, img, img_features, sub_ids
    # print("total_loss", total_loss)
    average_loss = total_loss / (batch_idx+1)
    accuracy = correct / total
    top5_acc = top5_correct_count / total
    return average_loss, accuracy, top5_acc

def main_train_loop(current_time, unified_model, train_dataloader, test_dataloader, optimizer, device, text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config, logger=None, eval_modalities=['eeg',], retrieval_loaders=None):
    logger = wandb_logger(config) if logger else None
    # logger.watch(unified_model,logger)
    v2_accs = {}
    v4_accs = {}
    v10_accs = {}
    train_loss, train_loss_recon, train_loss_concept_clip, train_loss_fusion, train_loss_adversarial, train_loss_hierarchical_align = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    best_accuracy = {}
    best_top5_acc = {}
    best_corr = 0.
    best_top5_corr = 0.
    for eval_modality in eval_modalities:
        best_accuracy[eval_modality] = 0.0
        best_top5_acc[eval_modality] = 0.0
    best_model_weights = None
    best_epoch_info = {}
    results = []  # List to store results for each epoch
    test_accuracies, top5_accs = {}, {}
   
    for epoch in range(config.epochs):
        if not config.eval:
            # Train the model
            train_loss, train_loss_recon, train_loss_concept_clip, train_loss_fusion, train_loss_adversarial, train_loss_hierarchical_align = train_model(unified_model, train_dataloader, optimizer, device, text_features_train_all, img_features_train_all, config=config, eval_modality=eval_modality, epoch=epoch)

        for eval_modality in eval_modalities:
            retrieval_loader = retrieval_loaders[eval_modality]
            k = 200 if eval_modality == "eeg" or eval_modality == "meg" else 87
            _, test_accuracy, top5_acc = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=k, config=config, eval_modality=eval_modality)
            test_accuracies[eval_modality] = test_accuracy
            top5_accs[eval_modality] = top5_acc
            # if config.eval:
            _, v2_acc, _ = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=2, config=config, eval_modality=eval_modality)
            _, v4_acc, _ = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=4, config=config, eval_modality=eval_modality)
            _, v10_acc, _ = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=10, config=config, eval_modality=eval_modality)
            v2_accs[eval_modality] = v2_acc
            v4_accs[eval_modality] = v4_acc
            v10_accs[eval_modality] = v10_acc

        log_info = {
            "Train Loss": train_loss,
            "Train_loss_recon": train_loss_recon,
            "Train_loss_concept_clip": train_loss_concept_clip,
            "Train_loss_fusion": train_loss_fusion,
            "Train_loss_adversarial": train_loss_adversarial,
            "Train_loss_hierarchical_align": train_loss_hierarchical_align,
            "Epoch": epoch
        }
        for eval_modality in eval_modalities:
            log_info[f"{eval_modality.upper()} Test Accuracy"] = test_accuracies[eval_modality]
            log_info[f"{eval_modality.upper()} Top5 Accuracy"] = top5_accs[eval_modality]
        if logger:
            logger.log(log_info)

        print(f"Epoch {epoch + 1}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Loss Recon: {train_loss_recon:.4f}, Train Loss Concept CLIP: {train_loss_concept_clip:.4f}, Train Loss Fusion: {train_loss_fusion:.4f}, Train Loss Adversarial: {train_loss_adversarial:.4f}, Train Loss Hierarchical Align: {train_loss_hierarchical_align:.4f}")
        # print(f"Test Loss: {test_loss:.4f}, Test Loss Recon: {test_loss_recon:.4f}, Test Loss Concept CLIP: {test_loss_concept_clip:.4f}, Test Loss Fusion: {test_loss_fusion:.4f}, Test Accuracy: {test_accuracy:.4f}, Top5 Accuracy: {top5_acc:.4f}")
        for eval_modality in eval_modalities:
            print(f"{eval_modality.upper()} Test Accuracy: {test_accuracies[eval_modality]:.4f}, Top5 Accuracy: {top5_accs[eval_modality]:.4f}")
        # if config.eval:
        for eval_modality in eval_modalities:
            print(f"{eval_modality.upper()} v2 Accuracy:{v2_accs[eval_modality]} - v4 Accuracy:{v4_accs[eval_modality]} - v10 Accuracy:{v10_accs[eval_modality]}")

        if not config.eval:
            save_weight = False
            cur_corr = 0.
            cur_top5_corr = 0.
            for eval_modality in eval_modalities:
                cur_corr += test_accuracies[eval_modality]
                cur_top5_corr += top5_accs[eval_modality]
            cur_corr /= len(eval_modalities)
            cur_top5_corr /= len(eval_modalities)
            if cur_corr > best_corr or (cur_corr == best_corr and cur_top5_corr >= best_top5_corr):
                best_corr = cur_corr
                best_top5_corr = cur_top5_corr
                save_weight = True
            if save_weight:
                for eval_modality in eval_modalities:
                    best_accuracy[eval_modality] = test_accuracies[eval_modality]
                    best_top5_acc[eval_modality] = top5_accs[eval_modality]
                best_model_weights = unified_model.state_dict().copy()
                
                best_epoch_info = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_loss_recon": train_loss_recon,
                    "train_loss_concept_clip": train_loss_concept_clip,
                    "train_loss_fusion": train_loss_fusion,
                    "train_loss_adversarial": train_loss_adversarial,
                    "train_loss_hierarchical_align": train_loss_hierarchical_align,
                }
                for eval_modality in eval_modalities:
                    best_epoch_info[f"{eval_modality}_test_accuracy"] = test_accuracies[eval_modality]
                    best_epoch_info[f"{eval_modality}_top5_acc"] = top5_accs[eval_modality]

                os.makedirs(f"/usr/storage/data/ckpt/BrainStrata/models/contrast/across/{config.encoder_type}/{current_time}", exist_ok=True)             
                file_path = f"/usr/storage/data/ckpt/BrainStrata/models/contrast/across/{config.encoder_type}/{current_time}/best_model.pth"
                torch.save(best_model_weights, file_path)
                print(f"Epoch {epoch + 1} best model saved in {file_path}!")

        print("-" * 80)

    if not config.eval:
        # Construct the string information for annotation
        print(f"Best Model Info:")
        print(best_epoch_info)
        print("-" * 80)

    if logger:
        logger.finish()
    return results

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

import argparse
import os
import datetime
import torch
from torch.utils.data import DataLoader
from transformers import AdamW

def main():
    # Use argparse to parse the command-line arguments
    parser = argparse.ArgumentParser(description='EEG Transformer Training Script')
    # New parameter to specify which modalities to train on
    parser.add_argument('--modalities', nargs='+', choices=['eeg', 'meg', 'fmri'], default=['eeg', 'meg', 'fmri'], help='List of modalities to train on (e.g., eeg, meg, fmri)')
    # 新增参数，用于指定评估的模态
    parser.add_argument('--eval_modalities', nargs='+', choices=['eeg', 'meg', 'fmri'], default=['fmri'], help='Modalities to evaluate on')
       
    parser.add_argument('--eeg_data_path', type=str, default="/usr/storage/data/THINGS/Preprocessed_data_500Hz", help='Path to the EEG dataset')
    parser.add_argument('--meg_data_path', type=str, default="/usr/data/data/THINGS_MEG/preprocessed_newsplit_500Hz", help='Path to the MEG dataset')    
    parser.add_argument('--fmri_data_path', type=str, default="/usr/data/data/THINGS_fMRI/Preprocessed_rerank_roi_patch256", help='Path to the fMRI dataset')      
    
    # Output directory and logging configuration
    parser.add_argument('--output_dir', type=str, default='./outputs/contrast', help='Directory to save output results')    
    parser.add_argument('--project', type=str, default="fmri2image", help='WandB project name')
    parser.add_argument('--entity', type=str, default="hitszjige", help='WandB entity name')
    parser.add_argument('--name', type=str, default="BrainStrata_EEG_fMRI_retrieval", help='Experiment name')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=40, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=300, help='Batch size')
    parser.add_argument('--logger', action='store_true', default=False, help='Enable WandB logging')
    parser.add_argument('--gpu', type=str, default='cuda:0', help='GPU device to use')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu', help='Device to run on (cpu or gpu)')    
    parser.add_argument('--insubject', action='store_true', default=False, help='In-subject mode or cross-subject mode')
    parser.add_argument('--encoder_type', type=str, default='Unified_EEG+MEG+fMRI_EEG', help='Encoder type')
    # parser.add_argument('--test_subjects', nargs='+', default=None, help='Subject ID to test on')        
    parser.add_argument('--eeg_subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'], help='List of subject IDs (default: sub-01 to sub-10)')                
    parser.add_argument('--meg_subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04'], help='List of MEG subject IDs')    
    parser.add_argument('--fmri_subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03'], help='List of fMRI subject IDs')

    parser.add_argument('--eval', action='store_true', default=False, help='Evaluate the model')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to the checkpoint file')
    parser.add_argument('--no_ave', action='store_true', default=False, help='Do not average the test data within the same concept')
    parser.add_argument('--one_stage', action='store_true', default=False, help='Employ one-stage training')
    parser.add_argument('--fmri_shared', action='store_true', default=False, help='Research the concepts shared with fMRI')

    parser.add_argument('--wo_loss_recon', action='store_true', default=False, help='Do not use intra-modal reconstruction loss')
    parser.add_argument('--wo_loss_concept_clip', action='store_true', default=False, help='Do not use brain-image contrastive loss')
    parser.add_argument('--wo_loss_fusion', action='store_true', default=False, help='Do not use cross-modality fusion loss')
    parser.add_argument('--wo_loss_proto', action='store_true', default=False, help='Do not use prototype loss')
    parser.add_argument('--wo_loss_hierarchical_align', action='store_true', default=False, help='Do not use hierarchical alignment loss')

    parser.add_argument('--fusion_branch', action='store_true', default=False, help='Use fusion-branch for cross-modality interaction and information supplementation')
    parser.add_argument('--fusion_mode', type=str, default='add', choices=['add', 'concat', 'gating', 'gating_uni_dim'], help='Fusion mode for cross-modality interaction')

    parser.add_argument('--eeg_ckpt_path', type=str, default=None, help='Path to the pretrained eeg checkpoint file')
    parser.add_argument('--fmri_leading', action='store_true', default=False, help='Dataset leading with fMRI modality')
    parser.add_argument('--wo_eeg_fusion_branch', action='store_true', default=False, help='Do not use EEG fusion branch')

    parser.add_argument('--share_prototypes', action='store_true', default=False, help='Share prototypes between EEG and fMRI')
    parser.add_argument('--domain_adaptation', action='store_true', default=False, help='Use domain adaptation with gradient reversal layer')
    parser.add_argument('--lambda_val', type=float, default=1.0, help='Weight for gradient reversal layer')

    parser.add_argument('--align_img_feature_dim', type=int, default=1280, help='Dimension of the hierarchically aligned image features')

    parser.add_argument('--wo_shared_decoder', action='store_true', default=False, help='Do not share semantic decoder')
    parser.add_argument('--wo_loss_mse', action='store_true', default=False, help='Do not use MSE loss')

    args = parser.parse_args()

    EEG_config = EEGConfig()
    MEG_config = MEGConfig()
    fMRI_config = fMRIConfig()
    update_configs(args, EEG_config, MEG_config, fMRI_config)

    if args.wo_eeg_fusion_branch:
        EEG_config.fusion_branch = False

    seed_everything(cfg.seed)

    # Initialize training loop
    current_time = datetime.datetime.now().strftime("%m-%d_%H-%M")
    
    encoder_paths = {}
    for path in args.encoder_paths:
        key, value = path.split('=')
        encoder_paths[key] = value
    # Set device based on the argument
    device = torch.device(args.gpu if args.device == 'gpu' and torch.cuda.is_available() else 'cpu')

    # Initialize empty datasets for each modality
    eeg_train_dataset = eeg_test_dataset = None
    meg_train_dataset = meg_test_dataset = None
    fmri_train_dataset = fmri_test_dataset = None
    train_dataset = train_loader = None
    text_features_train_all = {}
    text_features_test_all = {}
    img_features_train_all = {}
    img_features_test_all = {}

    print(args.modalities)

    # Load datasets based on selected modalities
    if 'eeg' in args.modalities:
        if not args.eval:
            eeg_train_dataset = EEGDataset(args.eeg_data_path, subjects=args.eeg_subjects, train=True, fmri_shared=args.fmri_shared, hier_align=True, align_img_feature_dim=args.align_img_feature_dim)
            text_features_train_all['eeg'] = eeg_train_dataset.text_features
            img_features_train_all['eeg'] = eeg_train_dataset.img_features
            print("text_features_train_all['eeg']", text_features_train_all['eeg'].shape)
            print("img_features_train_all['eeg']", img_features_train_all['eeg'].shape)
        eeg_test_dataset = EEGDataset(args.eeg_data_path, subjects=args.eeg_subjects, train=False, fmri_shared=args.fmri_shared)
        text_features_test_all['eeg'] = eeg_test_dataset.text_features
        img_features_test_all['eeg'] = eeg_test_dataset.img_features
        print("text_features_test_all['eeg']", text_features_test_all['eeg'].shape)
        print("img_features_test_all['eeg']", img_features_test_all['eeg'].shape)

    if 'meg' in args.modalities:
        if not args.eval:
            meg_train_dataset = MEGDataset(args.meg_data_path, subjects=args.meg_subjects, train=True, fmri_shared=args.fmri_shared, no_ave=args.no_ave, hier_align=True, align_img_feature_dim=args.align_img_feature_dim)
            text_features_train_all['meg'] = meg_train_dataset.text_features
            img_features_train_all['meg'] = meg_train_dataset.img_features
            print("text_features_train_all['meg']", text_features_train_all['meg'].shape)
            print("img_features_train_all['meg']", img_features_train_all['meg'].shape)
        meg_test_dataset = MEGDataset(args.meg_data_path, subjects=args.meg_subjects, train=False, fmri_shared=args.fmri_shared, no_ave=args.no_ave)
        text_features_test_all['meg'] = meg_test_dataset.text_features
        img_features_test_all['meg'] = meg_test_dataset.img_features
        print("text_features_test_all['meg']", text_features_test_all['meg'].shape)
        print("img_features_test_all['meg']", img_features_test_all['meg'].shape)

    if 'fmri' in args.modalities:
        # fmri_train_dataset = MetafMRIDataset(args.fmri_data_path, args.fmri_subjects, train=True)
        if not args.eval:
            fmri_train_dataset = fMRIDataset(args.fmri_data_path, subjects=args.fmri_subjects, train=True, padding=False, no_ave=args.no_ave, hier_align=True, align_img_feature_dim=args.align_img_feature_dim)
            text_features_train_all['fmri'] = fmri_train_dataset.text_features
            img_features_train_all['fmri'] = fmri_train_dataset.img_features
            print("text_features_train_all['fmri']", text_features_train_all['fmri'].shape)
            print("img_features_train_all['fmri']", img_features_train_all['fmri'].shape)
        fmri_test_dataset = fMRIDataset(args.fmri_data_path, subjects=args.fmri_subjects, train=False, padding=False, no_ave=args.no_ave)
        text_features_test_all['fmri'] = fmri_test_dataset.text_features
        img_features_test_all['fmri'] = fmri_test_dataset.img_features
        print("text_features_test_all['fmri']", text_features_test_all['fmri'].shape)
        print("img_features_test_all['fmri']", img_features_test_all['fmri'].shape)

    modalities = {}
    if 'eeg' in args.modalities:
        modalities['eeg'] = 10
    if 'meg' in args.modalities:
        modalities['meg'] = 4
    if 'fmri' in args.modalities:
        modalities['fmri'] = 3
    unified_model = UnifiedEncoder(modalities=modalities, joint_train=not args.insubject, config=args, EEG_config=EEG_config, MEG_config=MEG_config, fMRI_config=fMRI_config)
    unified_model.to(device)

    if args.eval:
        args.epochs = 1

    if args.eeg_ckpt_path is not None:
        print(f"Loading pretrained EEG encoder from {args.eeg_ckpt_path}")
        unified_model.eeg_encoder.load_state_dict(torch.load(args.eeg_ckpt_path, map_location=device), strict=False)
        for name, p in unified_model.eeg_encoder.named_parameters():
            p.requires_grad = False
            if not args.wo_eeg_fusion_branch:
                if "fusion" in name or "gate" in name or "prototype" in name:
                    p.requires_grad = True
        for p in unified_model.eeg_decoder.parameters():
                p.requires_grad = False
        if args.wo_eeg_fusion_branch:
            unified_model.eeg_logit_scale.requires_grad_(False)
        else:
            unified_model.prototypes.requires_grad_(True)

    if args.ckpt_path is not None:
        print(f"Loading model from {args.ckpt_path}")
        unified_model.load_state_dict(torch.load(args.ckpt_path, map_location=device))

    optimizer = AdamW([p for p in unified_model.parameters() if p.requires_grad], lr=args.lr)

    for name, param in unified_model.named_parameters():
        print(f"{name}: requires_grad={param.requires_grad}")    
    def format_num(num):
        for unit in ['','K','M','B','T']:
            if num < 1000:
                return f"{num:.2f}{unit}"
            num /= 1000
        return f"{num:.2f}P"

    # 计算并打印模型的总参数量和可训练参数量
    total_params = sum(p.numel() for p in unified_model.parameters())
    trainable_params = sum(p.numel() for p in unified_model.parameters() if p.requires_grad)
    print(f"Total parameters: {format_num(total_params)}")
    print(f"Trainable parameters: {format_num(trainable_params)}")

    # 计算并打印可训练参数的百分比
    if total_params > 0:
        trainable_percentage = (trainable_params / total_params) * 100
        print(f"Trainable parameters percentage: {trainable_percentage:.2f}%")
    else:
        print("Total parameters count is zero, cannot compute percentage.")
            
    if not args.eval:
        train_dataset = EEGMEGfMRIDataset(eeg_train_dataset, meg_train_dataset, fmri_train_dataset, one_stage=args.one_stage, train=True, no_ave=args.no_ave)
        print(f"Train dataset size: {len(train_dataset)}")
    # test_dataset = EEGMEGfMRIDataset(eeg_test_dataset, meg_test_dataset, fmri_test_dataset, one_stage=args.one_stage, train=False, no_ave=args.no_ave)
    test_dataset = None
    # print(f"Train dataset size: {len(train_dataset)}, Test dataset size: {len(test_dataset)}")

    if not args.eval:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=1, drop_last=False)
    # test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    test_loader = None

    retrieval_loaders = {}
    if 'eeg' in args.eval_modalities:
        retrieval_loaders["eeg"] = DataLoader(eeg_test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    if 'meg' in args.eval_modalities:
        retrieval_loaders["meg"] = DataLoader(meg_test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    if 'fmri' in args.eval_modalities:
        retrieval_loaders["fmri"] = DataLoader(fmri_test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)

    # Perform the main training loop
    results = main_train_loop(current_time, unified_model, train_loader, test_loader, optimizer, device, 
                             text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config=args, 
                             logger=args.logger, eval_modalities=args.eval_modalities, retrieval_loaders=retrieval_loaders)


if __name__ == '__main__':
    main()

