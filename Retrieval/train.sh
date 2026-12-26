#!/usr/bin/env bash
set -e

# Usage: bash train.sh [eeg|meg|fmri|joint|stage2-eeg|stage2-meg|stage2-fmri] [training options]
# The default mode trains on fMRI alone.
cd "$(dirname "$0")"
mode=${1:-fmri}
if [ "$#" -gt 0 ]; then shift; fi

case "$mode" in
    eeg)
        # Train on EEG data from multiple subjects.
        python -u retrieval_joint_train_EEG_CBraMod_unified_len_hier_align.py \
            --joint_train --gpu cuda:0 --output_dir ./outputs/contrast --encoder_type TSSAR \
            --name BrainStrata_EEG_TSSAR_b256_hier_align --batch_size 256 \
            --wo_loss_recon "$@"
        ;;
    meg)
        # Train on MEG data from multiple subjects.
        python -u retrieval_joint_train_MEG_CBraMod_unified_len_hier_align.py \
            --joint_train --gpu cuda:0 --output_dir ./outputs/contrast --encoder_type TSSAR \
            --name BrainStrata_MEG_TSSAR_b256_hier_align --batch_size 256 \
            --wo_loss_recon "$@"
        ;;
    fmri)
        # Train on fMRI data from multiple subjects.
        python -u retrieval_joint_train_fMRI_rerank_roi_patch_hier_align.py \
            --joint_train --gpu cuda:0 --output_dir ./outputs/contrast --encoder_type ATMS \
            --name BrainStrata_fMRI_b256_hier_align --batch_size 256 \
            --wo_loss_recon "$@"
        ;;
    joint)
        # Stage 1 trains jointly on concepts shared across EEG, MEG, and fMRI.
        python -u retrieval_joint_train_EEG_TSSAR_fMRI_rerank_roi_patch_MEG_rerank_concept_matching_hier_align.py \
            --gpu cuda:0 --output_dir ./outputs/contrast \
            --modalities eeg meg fmri --eval_modalities eeg meg fmri \
            --name BrainStrata_eeg_meg_fMRI_retrieval_concept_matching_b128_joint_train --batch_size 128 \
            --encoder_type Unified_TSSAR_ROI_Patch \
            --fusion_branch --fusion_mode gating_uni_dim --fmri_shared "$@"
        ;;
    stage2-eeg|stage2-meg|stage2-fmri)
        # Stage 2 fine-tunes one modality. Pass --ckpt_path to select the Stage 1 checkpoint.
        modality=${mode#stage2-}
        batch_size=256
        prototype_args=()
        if [[ "$modality" != fmri ]]; then
            prototype_args=(--load_prototypes)
        fi
        if [[ "$modality" == meg ]]; then
            batch_size=128
        fi
        python -u retrieval_joint_train_EEG_MEG_TSSAR_fMRI_rerank_roi_patch_hier_align.py \
            --gpu cuda:0 --output_dir ./outputs/contrast \
            --modalities "$modality" --eval_modalities "$modality" \
            --name "BrainStrata_eeg_meg_fMRI_retrieval_b${batch_size}_joint_train_${modality}_finetuning" \
            --batch_size "$batch_size" --encoder_type Unified_TSSAR_ROI_Patch \
            --fusion_branch --fusion_mode gating_uni_dim --freeze_semantic_decoder \
            "${prototype_args[@]}" --ema_update_prototypes --wo_loss_hierarchical_align \
            --ckpt_path /path/to/stage_1_checkpoint.pth "$@"
        ;;
    *)
        echo "Usage: bash $0 [eeg|meg|fmri|joint|stage2-eeg|stage2-meg|stage2-fmri] [training options]" >&2
        exit 2
        ;;
esac
