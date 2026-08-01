import os

import torch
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
from data_preparing.datasets_mixer import MetaDataLoader

from torch.utils.data import DataLoader
import random
from util import wandb_logger, seed_everything

import itertools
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

import torch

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
    def __init__(self, modalities={"eeg": 10, "meg": 4, "fmri": 3}, joint_train=False, wo_shared_decoder=False, freeze_semantic_decoder=False, freeze_adapter=False, **configs):
        super(UnifiedEncoder, self).__init__()
        self.modalities = modalities
        self.joint_train = joint_train
        self.num_register_tokens = configs["EEG_config"].num_register_tokens

        self.eeg_encoder = EEGEncoder(joint_train=joint_train, configs=configs["EEG_config"])
        if "meg" in modalities:
            self.meg_encoder = MEGEncoder(joint_train=joint_train, configs=configs["MEG_config"])
        if "fmri" in modalities:
            self.fmri_encoder = FMRIEncoder(joint_train=joint_train, configs=configs["fMRI_config"])

        if not wo_shared_decoder:
            shared_modules = ["self_attn_layer", "enc_eeg", "proj_eeg"]
            for module_name in shared_modules:
                eeg_module = getattr(self.eeg_encoder, module_name)
                if "meg" in modalities:
                    setattr(self.meg_encoder, module_name, eeg_module)
                if "fmri" in modalities:
                    setattr(self.fmri_encoder, module_name, eeg_module)

        if freeze_semantic_decoder:
            freeze_modules = ["self_attn_layer", "enc_eeg", "proj_eeg"]
            if freeze_adapter:
                freeze_modules.append("adapter")
            for module_name in freeze_modules:
                eeg_module = getattr(self.eeg_encoder, module_name)
                if freeze_semantic_decoder:
                    for param in eeg_module.parameters():
                        param.requires_grad = False
                if wo_shared_decoder:
                    if "meg" in modalities:
                        meg_module = getattr(self.meg_encoder, module_name)
                        for param in meg_module.parameters():
                            param.requires_grad = False
                    if "fmri" in modalities:
                        fmri_module = getattr(self.fmri_encoder, module_name)
                        for param in fmri_module.parameters():
                            param.requires_grad = False

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_scale_clip = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x, subject_ids, cur_modality="eeg"):
        pass
    

def train_model(unified_model, dataloader, optimizer, device, text_features_all, img_features_all, config, eval_modality='eeg', epoch=0):
    unified_model.train()
    if config.freeze_semantic_decoder:
        freeze_modules = ["self_attn_layer", "enc_eeg", "proj_eeg", "forward_solution", "decoder", "proj_out"]
        for module_name in freeze_modules:
            eeg_module = getattr(unified_model.eeg_encoder, module_name)
            eeg_module.eval()
    
    total_loss = 0
    total_loss_recon = 0
    total_loss_concept_clip = 0
    total_loss_concept_cross_clip = 0
    total_loss_cycle = 0
    total_loss_disentangle = 0
    total_loss_hierarchical_align = 0
    alpha = 1.0
    clip_loss_func = ClipLoss()
    mse_loss_func = nn.MSELoss()
    loss_recon = loss_concept_clip = loss_concept_cross_clip = loss_cycle = loss_disentangle = loss_align_proto = loss_proto_clip = loss_hierarchical_align = torch.zeros((1,), device=device)
    loss = torch.zeros((1,), device=device)
    
    for batch_idx, (modal, data, labels, text, text_features, img, img_features, sub_ids, low_img_features, high_img_features) in enumerate(dataloader):
        lambda_recon, lambda_concept_clip, lambda_concept_cross_clip, lambda_cycle, lambda_disentangle, lambda_proto, lambda_hier_align = 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
        
        data = data.to(device).float()

        img_features = img_features.to(device).float()
        text_features = text_features.to(device).float()

        clip_features = alpha * img_features + (1 - alpha) * text_features

        low_img_features = low_img_features.to(device).float()
        high_img_features = high_img_features.to(device).float()

        batch_size = data.size(0)
        subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
        subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
        
        # 编码
        if "eeg" in modal:
            proj_latent, _, fusion_latent, latent, latent_low, latent_high, mask = unified_model.eeg_encoder(data, subject_ids, do_proj=True, training=True)
        elif "meg" in modal:
            proj_latent, _, fusion_latent, latent, latent_low, latent_high, mask = unified_model.meg_encoder(data, subject_ids, do_proj=True, training=True)
        elif "fmri" in modal:
            proj_latent, cls_token, register_tokens, latent, _, fusion_latent, latent_low, latent_high = unified_model.fmri_encoder(data, subject_ids)

        # 计算损失
        # a) 自监督重建损失
        # if not config.wo_loss_recon:
        #     loss_recon = mse_loss_fn(recon, data)
        #     loss_recon = loss_recon / lambda_recon

        # b) 概念驱动的对比损失
        if not config.wo_loss_concept_clip:
            if "eeg" in modal:
                loss_concept_clip = 0.2 * clip_loss_func(proj_latent, clip_features, unified_model.eeg_encoder.logit_scale)
                if not config.wo_loss_mse:
                    loss_concept_clip = loss_concept_clip + mse_loss_func(proj_latent, clip_features)
            elif "meg" in modal:
                loss_concept_clip = clip_loss_func(proj_latent, clip_features, unified_model.meg_encoder.logit_scale)
                if not config.wo_loss_mse:
                    loss_concept_clip = loss_concept_clip +  + 0.5 * mse_loss_func(proj_latent, clip_features)
            elif "fmri" in modal:
                loss_concept_clip = clip_loss_func(proj_latent, clip_features, unified_model.fmri_encoder.logit_scale)
                if not config.wo_loss_mse:
                    loss_concept_clip = loss_concept_clip + 0.2 * mse_loss_func(proj_latent, clip_features)
            loss_concept_clip = loss_concept_clip / lambda_concept_clip

        if not config.wo_loss_proto:
            # c) 原型对齐损失 (L_align_proto)
            # 从记忆库中获取当前批次样本对应的原型
            if "eeg" in modal:
                target_prototypes = unified_model.eeg_encoder.prototypes[labels]
                loss_align_proto = mse_loss_func(proj_latent, target_prototypes.detach())
            elif "meg" in modal:
                target_prototypes = unified_model.meg_encoder.prototypes[labels]
                loss_align_proto = mse_loss_func(proj_latent, target_prototypes.detach())
            elif "fmri" in modal:
                target_prototypes = unified_model.fmri_encoder.prototypes[labels]
                loss_align_proto = mse_loss_func(proj_latent, target_prototypes.detach())
            loss_align_proto = loss_align_proto / lambda_proto

            # d) 原型对比损失 (L_proto_clip)
            # 获取当前批次中出现的所有唯一concept的原型
            if "eeg" in modal:
                active_prototypes = unified_model.eeg_encoder.prototypes[labels]
                loss_proto_clip = clip_loss_func(active_prototypes, clip_features, unified_model.eeg_encoder.logit_scale)
            elif "meg" in modal:
                active_prototypes = unified_model.meg_encoder.prototypes[labels]
                loss_proto_clip = clip_loss_func(active_prototypes, clip_features, unified_model.meg_encoder.logit_scale)
            elif "fmri" in modal:
                active_prototypes = unified_model.fmri_encoder.prototypes[labels]
                loss_proto_clip = clip_loss_func(active_prototypes, clip_features, unified_model.fmri_encoder.logit_scale)
            
            loss_proto_clip = loss_proto_clip / lambda_proto

        # e) 分层对齐损失 (L_hierarchical_align)
        # 对齐不同层次的神经特征与对应层次的图像特征
        if not config.wo_loss_hierarchical_align:
            if "eeg" in modal:
                loss_hierarchical_align = unified_model.eeg_encoder.hierarchical_align(latent_low, low_img_features, latent_high, high_img_features)
            elif "meg" in modal:
                loss_hierarchical_align = unified_model.meg_encoder.hierarchical_align(latent_low, low_img_features, latent_high, high_img_features)
            elif "fmri" in modal:
                loss_hierarchical_align = unified_model.fmri_encoder.hierarchical_align(latent_low, low_img_features, latent_high, high_img_features)
            loss_hierarchical_align = loss_hierarchical_align / lambda_hier_align
                    
        # 总损失与反向传播
        loss = (lambda_recon * loss_recon + 
                lambda_concept_clip * loss_concept_clip + 
                0.0005 * lambda_cycle * loss_cycle +
                0.00005 * lambda_concept_cross_clip * loss_concept_cross_clip +
                0.00005 * lambda_disentangle * loss_disentangle +
                0.5 * loss_align_proto + loss_proto_clip +
                0.1 * loss_hierarchical_align)
        
        optimizer.zero_grad()

        # Backward pass and optimization
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(unified_model.parameters(), max_norm=1.0)
        
        optimizer.step()
    
        total_loss += loss.item()
        total_loss_recon += loss_recon.item()
        total_loss_concept_clip += loss_concept_clip.item()
        total_loss_concept_cross_clip += loss_concept_cross_clip.item()
        total_loss_cycle += loss_cycle.item()
        total_loss_disentangle += loss_disentangle.item()
        total_loss_hierarchical_align += loss_hierarchical_align.item()
        
        if not config.wo_loss_proto and config.ema_update_prototypes:
            # 更新原型 (EMA)
            if "eeg" in modal:
                unified_model.eeg_encoder.update_prototypes(proj_latent.detach(), labels)
            elif "meg" in modal:
                unified_model.meg_encoder.update_prototypes(proj_latent.detach(), labels)
            elif "fmri" in modal:
                unified_model.fmri_encoder.update_prototypes(proj_latent.detach(), labels)
        
        del modal, data, labels, text, text_features, img, img_features, sub_ids, low_img_features, high_img_features
    
    average_loss = total_loss / (batch_idx + 1)
    average_loss_recon = total_loss_recon / (batch_idx+1)
    average_loss_concept_clip = total_loss_concept_clip / (batch_idx+1)
    average_loss_concept_cross_clip = total_loss_concept_cross_clip / (batch_idx+1)
    average_loss_cycle = total_loss_cycle / (batch_idx+1)
    average_loss_disentangle = total_loss_disentangle / (batch_idx+1)
    average_loss_hierarchical_align = total_loss_hierarchical_align / (batch_idx+1)

    return average_loss, average_loss_recon, average_loss_concept_clip, average_loss_concept_cross_clip, average_loss_cycle, average_loss_disentangle, average_loss_hierarchical_align

def evaluate_model(unified_model, dataloader, device, text_features_all, img_features_all, k, config, eval_modality='eeg', epoch=0):
    unified_model.eval()

    total_loss = 0
    total_loss_recon = 0
    total_loss_concept_clip = 0
    total_loss_concept_cross_clip = 0
    total_loss_cycle = 0
    total_loss_disentangle = 0
    alpha = 1.0
    clip_loss_func = ClipLoss()
    mse_loss_func = nn.MSELoss()
    loss_recon = loss_concept_clip = loss_concept_cross_clip = loss_cycle = loss_disentangle = loss_align_proto = loss_proto_clip = loss_hierarchical_align = torch.zeros((1,), device=device)
    loss = torch.zeros((1,), device=device)
    
    for batch_idx, (modal, data, labels, text, text_features, img, img_features, sub_ids) in enumerate(dataloader):
        lambda_recon, lambda_concept_clip, lambda_concept_cross_clip, lambda_cycle, lambda_disentangle, lambda_proto = 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
        
        data = data.to(device).float()

        img_features = img_features.to(device).float()
        text_features = text_features.to(device).float()

        clip_features = alpha * img_features + (1 - alpha) * text_features

        batch_size = data.size(0)
        subject_ids = [extract_id_from_string(sub_id) for sub_id in sub_ids]
        subject_ids = torch.tensor(subject_ids, dtype=torch.long).to(device) - 1
        
        # 编码
        if "eeg" in modal:
            proj_latent, _, fusion_latent, latent, _, _, mask = unified_model.eeg_encoder(data, subject_ids, do_proj=True, training=False)
        elif "meg" in modal:
            proj_latent, _, fusion_latent, latent, _, _, mask = unified_model.meg_encoder(data, subject_ids, do_proj=True, training=False)
        elif "fmri" in modal:
            proj_latent, cls_token, register_tokens, latent, _, fusion_latent, _, _ = unified_model.fmri_encoder(data, subject_ids)

        # 计算损失
        # a) 自监督重建损失
        # if not config.wo_loss_recon:
        #     loss_recon = mse_loss_fn(recon, data)
        #     loss_recon = loss_recon / lambda_recon

        # b) 概念驱动的对比损失
        if not config.wo_loss_concept_clip:
            if "eeg" in modal:
                loss_concept_clip = clip_loss_func(proj_latent, clip_features, unified_model.eeg_encoder.logit_scale) + 0.5 * mse_loss_func(proj_latent, clip_features)
            elif "meg" in modal:
                loss_concept_clip = clip_loss_func(proj_latent, clip_features, unified_model.meg_encoder.logit_scale) + 0.5 * mse_loss_func(proj_latent, clip_features)
            elif "fmri" in modal:
                loss_concept_clip = clip_loss_func(proj_latent, clip_features, unified_model.fmri_encoder.logit_scale) + 0.5 * mse_loss_func(proj_latent, clip_features)
            loss_concept_clip = loss_concept_clip / lambda_concept_clip

        if not config.wo_loss_proto:
            # c) 原型对齐损失 (L_align_proto)
            # 从记忆库中获取当前批次样本对应的原型
            if "eeg" in modal:
                target_prototypes = unified_model.eeg_encoder.prototypes[labels]
                loss_align_proto = mse_loss_func(proj_latent, target_prototypes.detach())
            elif "meg" in modal:
                target_prototypes = unified_model.meg_encoder.prototypes[labels]
                loss_align_proto = mse_loss_func(proj_latent, target_prototypes.detach())
            elif "fmri" in modal:
                target_prototypes = unified_model.fmri_encoder.prototypes[labels]
                loss_align_proto = mse_loss_func(proj_latent, target_prototypes.detach())
            loss_align_proto = loss_align_proto / lambda_proto

            # d) 原型对比损失 (L_proto_clip)
            # 获取当前批次中出现的所有唯一concept的原型
            if "eeg" in modal:
                active_prototypes = unified_model.eeg_encoder.prototypes[labels]
                loss_proto_clip = clip_loss_func(active_prototypes, clip_features, unified_model.eeg_encoder.logit_scale)
            elif "meg" in modal:
                active_prototypes = unified_model.meg_encoder.prototypes[labels]
                loss_proto_clip = clip_loss_func(active_prototypes, clip_features, unified_model.meg_encoder.logit_scale)
            elif "fmri" in modal:
                active_prototypes = unified_model.fmri_encoder.prototypes[labels]
                loss_proto_clip = clip_loss_func(active_prototypes, clip_features, unified_model.fmri_encoder.logit_scale)
            
            loss_proto_clip = loss_proto_clip / lambda_proto
                    
        # 总损失与反向传播
        loss = (lambda_recon * loss_recon + 
                lambda_concept_clip * loss_concept_clip + 
                0.0005 * lambda_cycle * loss_cycle +
                0.00005 * lambda_concept_cross_clip * loss_concept_cross_clip +
                0.00005 * lambda_disentangle * loss_disentangle +
                0.5 * loss_align_proto + loss_proto_clip)
    
        total_loss += loss.item()
        total_loss_recon += loss_recon.item()
        total_loss_concept_clip += loss_concept_clip.item()
        total_loss_concept_cross_clip += loss_concept_cross_clip.item()
        total_loss_cycle += loss_cycle.item()
        total_loss_disentangle += loss_disentangle.item()
        
        del modal, data, labels, text, text_features, img, img_features, sub_ids
    
    average_loss = total_loss / (batch_idx + 1)
    average_loss_recon = total_loss_recon / (batch_idx+1)
    average_loss_concept_clip = total_loss_concept_clip / (batch_idx+1)
    average_loss_concept_cross_clip = total_loss_concept_cross_clip / (batch_idx+1)
    average_loss_cycle = total_loss_cycle / (batch_idx+1)
    average_loss_disentangle = total_loss_disentangle / (batch_idx+1)

    return average_loss, average_loss_recon, average_loss_concept_clip, average_loss_concept_cross_clip, average_loss_cycle, average_loss_disentangle

def evaluate_retrieval(unified_model, dataloader, device, text_features_all, img_features_all, k, config, eval_modality='eeg'):
    unified_model.eval()

    subject_metrics = {}

    text_features_all = text_features_all[eval_modality].to(device).float()
    if eval_modality=='eeg':
        # img_features_all = (img_features_all[eval_modality][::10]).to(device).float()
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
    all_eeg_features, all_meg_features, all_fmri_features = [], [], []
    all_eeg_fusion_features, all_meg_fusion_features, all_fmri_fusion_features = [], [], []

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
                if config.eval and config.save_features:
                    all_eeg_features.append(proj_latent.detach().cpu())
                    all_eeg_fusion_features.append(fusion_latent.detach().cpu())
                logit_scale = unified_model.eeg_encoder.logit_scale.float()

            elif eval_modality == 'meg':
                proj_latent, _, fusion_latent, latent, latent_low, latent_high, mask = unified_model.meg_encoder(data, subject_ids, do_proj=True, training=False)
                if config.eval and config.save_features:
                    all_meg_features.append(proj_latent.detach().cpu())
                    all_meg_fusion_features.append(fusion_latent.detach().cpu())
                logit_scale = unified_model.meg_encoder.logit_scale.float()

            elif eval_modality == 'fmri':
                proj_latent, cls_token, register_tokens, latent, _, fusion_latent, latent_low, latent_high = unified_model.fmri_encoder(data, subject_ids)
                if config.eval and config.save_features:
                    all_fmri_features.append(proj_latent.detach().cpu())
                    all_fmri_fusion_features.append(fusion_latent.detach().cpu())
                logit_scale = unified_model.fmri_encoder.logit_scale.float()
            
            img_loss = clip_loss_func(proj_latent, img_features, logit_scale)
    
            loss = img_loss
        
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
                        subject_stat["correct"] += 1
                    
                    # logits_single is the model's output, shape (n_batch, n_classes)
                    # label is the true label, shape (n_batch,)
                    # Get the indices of the top-5 predictions
                    # print("logits_single", logits_single)
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                   
                    # Check if the true label is in the top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1
                        subject_stat["top5_correct"] += 1                                
                    total += 1
                    subject_stat["total"] += 1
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

    subject_results = {
        subject_id: {
            "top1_acc": stats["correct"] / stats["total"] if stats["total"] > 0 else 0.0,
            "top5_acc": stats["top5_correct"] / stats["total"] if stats["total"] > 0 else 0.0,
            "total": stats["total"],
        }
        for subject_id, stats in subject_metrics.items()
    }

    if config.eval and config.save_features:
        modalities = "_".join(config.modalities)
        if all_eeg_features:
            all_eeg_features = torch.cat(all_eeg_features, dim=0)
            torch.save(all_eeg_features, f"./visualization/{modalities}_pretraining_hard_label_hier_align_finetuning_test_eeg_features.pt")
        if all_meg_features:
            all_meg_features = torch.cat(all_meg_features, dim=0)
            torch.save(all_meg_features, f"./visualization/{modalities}_pretraining_hard_label_hier_align_finetuning_test_meg_features.pt")
        if all_fmri_features:
            all_fmri_features = torch.cat(all_fmri_features, dim=0)
            torch.save(all_fmri_features, f"./visualization/{modalities}_pretraining_hard_label_hier_align_finetuning_test_fmri_features.pt")
    return average_loss, accuracy, top5_acc, subject_results

def main_train_loop(test_subjects, current_time, unified_model, train_dataloader, test_dataloader, optimizer, device, text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config, logger=None, eval_modalities=['eeg',], retrieval_loaders=None):
    logger = wandb_logger(config) if logger else None
    # logger.watch(unified_model,logger)
    v2_accs = {}
    v4_accs = {}
    v10_accs = {}
    test_subject_results = {}
    train_loss, train_loss_recon, train_loss_concept_clip, train_loss_concept_cross_clip, train_loss_cycle, train_loss_disentangle, train_loss_hierarchical_align = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    test_loss, test_loss_recon, test_loss_concept_clip, test_loss_concept_cross_clip, test_loss_cycle, test_loss_disentangle = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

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
            train_loss, train_loss_recon, train_loss_concept_clip, train_loss_concept_cross_clip, train_loss_cycle, train_loss_disentangle, train_loss_hierarchical_align = train_model(unified_model, train_dataloader, optimizer, device, text_features_train_all, img_features_train_all, config=config, eval_modality=eval_modality, epoch=epoch)

            test_loss, test_loss_recon, test_loss_concept_clip, test_loss_concept_cross_clip, test_loss_cycle, test_loss_disentangle = evaluate_model(unified_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=200, config=config, eval_modality=eval_modality, epoch=epoch)
        for eval_modality in eval_modalities:
            retrieval_loader = retrieval_loaders[eval_modality]
            k = 200 if eval_modality == "eeg" or eval_modality == "meg" else 87
            _, test_accuracy, top5_acc, test_subject_result = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=k, config=config, eval_modality=eval_modality)
            test_accuracies[eval_modality] = test_accuracy
            top5_accs[eval_modality] = top5_acc
            # if config.eval:
            _, v2_acc, _, _ = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=2, config=config, eval_modality=eval_modality)
            _, v4_acc, _, _ = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=4, config=config, eval_modality=eval_modality)
            _, v10_acc, _, _ = evaluate_retrieval(unified_model, retrieval_loader, device, text_features_test_all, img_features_test_all, k=10, config=config, eval_modality=eval_modality)
            v2_accs[eval_modality] = v2_acc
            v4_accs[eval_modality] = v4_acc
            v10_accs[eval_modality] = v10_acc
            test_subject_results[eval_modality] = test_subject_result

        log_info = {
            "Train Loss": train_loss,
            "Train_loss_recon": train_loss_recon,
            "Train_loss_concept_clip": train_loss_concept_clip,
            "Train_loss_concept_cross_clip": train_loss_concept_cross_clip,
            "Train_loss_cycle": train_loss_cycle,
            "Train_loss_disentangle": train_loss_disentangle,
            "Train_loss_hierarchical_align": train_loss_hierarchical_align,
            "Test Loss": test_loss,
            "Test_loss_recon": test_loss_recon,
            "Test_loss_concept_clip": test_loss_concept_clip,
            "Test_loss_concept_cross_clip": test_loss_concept_cross_clip,
            "Test_loss_cycle": test_loss_cycle,
            "Test_loss_disentangle": test_loss_disentangle,
            "Epoch": epoch
        }
        for eval_modality in eval_modalities:
            log_info[f"{eval_modality.upper()} Test Accuracy"] = test_accuracies[eval_modality]
            log_info[f"{eval_modality.upper()} Top5 Accuracy"] = top5_accs[eval_modality]
        if logger:
            logger.log(log_info)

        if config.eval:
            for modality, metrics in test_subject_results.items():
                print(f"{modality} - Per-subject retrieval metrics:")
                for subject_id, subject_metrics in sorted(metrics.items()):
                    print(
                        f"{subject_id}: top1={subject_metrics['top1_acc']:.4f}, top5={subject_metrics['top5_acc']:.4f}, total={subject_metrics['total']}"
                    )
                top1_list = [subject_metrics['top1_acc'] for subject_metrics in metrics.values()]
                top5_list = [subject_metrics['top5_acc'] for subject_metrics in metrics.values()]
                avg_top1 = sum(top1_list) / len(top1_list) if top1_list else 0.0
                std_top1 = np.std(top1_list, ddof=1) if top1_list else 0.0
                avg_top5 = sum(top5_list) / len(top5_list) if top5_list else 0.0
                std_top5 = np.std(top5_list, ddof=1) if top5_list else 0.0
                print(f"Average Top-1 Accuracy: {avg_top1:.4f} ± {std_top1:.4f}, Average Top-5 Accuracy: {avg_top5:.4f} ± {std_top5:.4f}")

        print(f"Epoch {epoch + 1}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Loss Recon: {train_loss_recon:.4f}, Train Loss Concept CLIP: {train_loss_concept_clip:.4f}, Train Loss Concept Cross CLIP: {train_loss_concept_cross_clip:.4f}, Train Loss Cycle: {train_loss_cycle:.4f}, Train Loss Disentangle: {train_loss_disentangle:.4f}, Train Loss Hierarchical Align: {train_loss_hierarchical_align:.4f}")
        print(f"Test Loss: {test_loss:.4f}, Test Loss Recon: {test_loss_recon:.4f}, Test Loss Concept CLIP: {test_loss_concept_clip:.4f}, Test Loss Concept Cross CLIP: {test_loss_concept_cross_clip:.4f}, Test Loss Cycle: {test_loss_cycle:.4f}, Test Loss Disentangle: {test_loss_disentangle:.4f}")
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
                    "train_loss_concept_cross_clip": train_loss_concept_cross_clip,
                    "train_loss_cycle": train_loss_cycle,
                    "train_loss_disentangle": train_loss_disentangle,
                    "train_loss_hierarchical_align": train_loss_hierarchical_align,
                    "test_loss": test_loss,
                    "test_loss_recon": test_loss_recon,
                    "test_loss_concept_clip": test_loss_concept_clip,
                    "test_loss_concept_cross_clip": test_loss_concept_cross_clip,
                    "test_loss_cycle": test_loss_cycle,
                    "test_loss_disentangle": test_loss_disentangle,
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

def update_configs(args, *configs):
    for key, value in args.__dict__.items():
        for config in configs:
            if key in config.__dict__:
                setattr(config, key, value)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

import argparse
import os
import datetime
import torch
from torch.utils.data import DataLoader
import itertools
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
    parser.add_argument('--test_subjects', nargs='+', default=None, help='Subject ID to test on')        
    parser.add_argument('--eeg_subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'], help='List of subject IDs (default: sub-01 to sub-10)')                
    parser.add_argument('--meg_subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04'], help='List of MEG subject IDs')    
    parser.add_argument('--fmri_subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03'], help='List of fMRI subject IDs')

    parser.add_argument('--eval', action='store_true', default=False, help='Evaluate the model')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to the checkpoint file')
    parser.add_argument('--no_ave', action='store_true', default=False, help='Do not average the test data within the same concept')
    # parser.add_argument('--one_stage', action='store_true', default=False, help='Employ one-stage training')
    parser.add_argument('--fmri_shared', action='store_true', default=False, help='Research the concepts shared with fMRI')
    parser.add_argument('--load_prototypes', action='store_true', default=False, help='Load the pre-training prototypes')
    parser.add_argument('--save_features', action='store_true', default=False, help='Save the extracted features during evaluation')

    parser.add_argument('--wo_loss_cycle', action='store_true', default=False, help='Do not use cycle consistency loss')
    parser.add_argument('--wo_loss_recon', action='store_true', default=False, help='Do not use intra-modal reconstruction loss')
    parser.add_argument('--wo_loss_concept_clip', action='store_true', default=False, help='Do not use brain-image contrastive loss')
    parser.add_argument('--wo_loss_concept_cross_clip', action='store_true', default=False, help='Do not use cross-modal concept-based matching loss')
    parser.add_argument('--wo_loss_disentangle', action='store_true', default=False, help='Do not use disentanglement loss')
    parser.add_argument('--wo_loss_proto', action='store_true', default=False, help='Do not use prototype loss')
    parser.add_argument('--wo_loss_hierarchical_align', action='store_true', default=False, help='Do not use hierarchical alignment loss')

    parser.add_argument('--freeze_semantic_decoder', action='store_true', default=False, help='Freeze semantic decoder during training')
    parser.add_argument('--ema_update_prototypes', action='store_true', default=False, help='Use exponential moving average to update prototypes during training')

    parser.add_argument('--fusion_branch', action='store_true', default=False, help='Use fusion-branch for cross-modality interaction and information supplementation')
    parser.add_argument('--fusion_mode', type=str, default='add', choices=['add', 'concat', 'gating', 'gating_uni_dim'], help='Fusion mode for cross-modality interaction')

    parser.add_argument('--align_img_feature_dim', type=int, default=1280, help='Dimension of the hierarchically aligned image features')

    parser.add_argument('--wo_shared_decoder', action='store_true', default=False, help='Do not share semantic decoder')
    parser.add_argument('--wo_loss_mse', action='store_true', default=False, help='Do not use MSE loss')
    parser.add_argument('--freeze_adapter', action='store_true', default=False, help='Freeze adapter parameters during training')

    args = parser.parse_args()

    EEG_config = EEGConfig()
    MEG_config = MEGConfig()
    fMRI_config = fMRIConfig()
    update_configs(args, EEG_config, MEG_config, fMRI_config)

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
    eeg_train_dataset = None
    meg_train_dataset = None
    fmri_train_dataset = None
    text_features_train_all = {}
    text_features_test_all = {}
    img_features_train_all = {}
    img_features_test_all = {}

    print(args.modalities)

    # Load datasets based on selected modalities
    if 'eeg' in args.modalities:
        # args.test_subjects = args.test_subjects[0] if args.test_subjects is not None and args.insubject else None
        if not args.eval:
            eeg_train_dataset = EEGDataset(args.eeg_data_path, subjects=args.eeg_subjects, train=True, fmri_shared=args.fmri_shared, hier_align=True, align_img_feature_dim=args.align_img_feature_dim)
            # with open("./visualization/train_shared_index.pickle", mode='wb') as file:
            #     pickle.dump(eeg_train_dataset.shared_index, file)
            text_features_train_all['eeg'] = eeg_train_dataset.text_features
            img_features_train_all['eeg'] = eeg_train_dataset.img_features
            print("text_features_train_all['eeg']", text_features_train_all['eeg'].shape)
            print("img_features_train_all['eeg']", img_features_train_all['eeg'].shape)
        eeg_test_dataset = EEGDataset(args.eeg_data_path, subjects=args.eeg_subjects, train=False, fmri_shared=args.fmri_shared)
        # with open("./visualization/test_shared_index.pickle", mode='wb') as file:
        #     pickle.dump(eeg_test_dataset.shared_index, file)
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
    unified_model = UnifiedEncoder(modalities=modalities, joint_train=not args.insubject, wo_shared_decoder=args.wo_shared_decoder, freeze_semantic_decoder=args.freeze_semantic_decoder, freeze_adapter=args.freeze_adapter, EEG_config=EEG_config, MEG_config=MEG_config, fMRI_config=fMRI_config)
    unified_model.to(device)

    if args.eval:
        args.epochs = 1

    if args.ckpt_path is not None:
        print(f"Loading model from {args.ckpt_path}")
        state_dict = torch.load(args.ckpt_path, map_location=device)
        unified_model.load_state_dict(state_dict, strict=False)
        if 'eeg' in args.modalities and args.load_prototypes and 'eeg_encoder.prototypes' in state_dict:
            unified_model.eeg_encoder.prototypes = torch.randn(EEG_config.num_concepts, EEG_config.latent_dim).to(device)
            unified_model.eeg_encoder.prototypes[eeg_train_dataset.shared_index] = \
                state_dict['eeg_encoder.prototypes'][:len(eeg_train_dataset.shared_index)]
        if 'meg' in args.modalities and args.load_prototypes and 'meg_encoder.prototypes' in state_dict:
            unified_model.meg_encoder.prototypes = torch.randn(MEG_config.num_concepts, MEG_config.latent_dim).to(device)
            unified_model.meg_encoder.prototypes[meg_train_dataset.shared_index] = \
                state_dict['meg_encoder.prototypes'][:len(meg_train_dataset.shared_index)]

    optimizer = AdamW(itertools.chain(unified_model.parameters()), lr=args.lr)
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
            
    # Define the meta data loader dynamically based on selected modalities
    train_loader = None
    if not args.eval:
        train_loader = MetaDataLoader(
            eeg_dataset=eeg_train_dataset if 'eeg' in args.modalities else None,
            meg_dataset=meg_train_dataset if 'meg' in args.modalities else None,
            fmri_dataset=fmri_train_dataset if 'fmri' in args.modalities else None,
            batch_size=args.batch_size,
            drop_last=False,
            modalities=args.modalities,
            num_workers=1
        )
    test_loader = MetaDataLoader(
        eeg_dataset=eeg_test_dataset if 'eeg' in args.modalities else None,
        meg_dataset=meg_test_dataset if 'meg' in args.modalities else None,
        fmri_dataset=fmri_test_dataset if 'fmri' in args.modalities else None,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        modalities=args.modalities,
        num_workers=0
    )

    retrieval_loaders = {}
    if 'eeg' in args.eval_modalities:
        retrieval_loaders["eeg"] = DataLoader(eeg_test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    if 'meg' in args.eval_modalities:
        retrieval_loaders["meg"] = DataLoader(meg_test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    if 'fmri' in args.eval_modalities:
        retrieval_loaders["fmri"] = DataLoader(fmri_test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)

    # Perform the main training loop
    results = main_train_loop(args.test_subjects, current_time, unified_model, train_loader, test_loader, optimizer, device, 
                             text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config=args, 
                             logger=args.logger, eval_modalities=args.eval_modalities, retrieval_loaders=retrieval_loaders)


if __name__ == '__main__':
    main()

