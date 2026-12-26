<div align="center">

<h2 style="border-bottom: 1px solid lightgray;">BrainStrata: Neurophysiology-Guided Stratified Alignment for Visual Decoding across EEG, MEG, and fMRI</h2>

<!-- Badges and Links Section -->
<div style="display: flex; align-items: center; justify-content: center;">

</div>

<br/>

</div>

BrainStrata: Neurophysiology-Guided Stratified Alignment for Visual Decoding across EEG, MEG, and fMRI


<!--  -->
<img src="motivation.png" alt="Motivation" style="max-width: 80%; height: auto;"/>  

The motivation of BrainStrata.


<img src="training_framework.png" alt="Framework" style="max-width: 80%; height: auto;"/>

Overall Architecture of BrainStrata.


<!-- ## Environment setup -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Environment setup</h2>

Run ``setup.sh`` to quickly create a conda environment that contains the packages necessary to run our scripts; activate the environment with conda activate BrainStrata.


```
. setup.sh
```

You can also create a new conda environment and install the required dependencies by running
```
conda env create -f environment.yml
conda activate BrainStrata
```

<!-- ## Prepare for Dataset -->

To download the raw data，you can follow：
Dataset | Download path| Dataset | Download path
:---: | :---:|:---: | :---:
THINGS-EEG1 |  [Download](https://openneuro.org/datasets/ds003825/versions/1.1.0) | THINGS-EEG2 | [Download](https://osf.io/3jk45/)
THINGS-MEG |  [Download](https://openneuro.org/datasets/ds004212/versions/2.0.0)| THINGS-fMRI  |  [Download](https://openneuro.org/datasets/ds004192/versions/1.0.7)
THINGS-Images |  [Download](https://osf.io/rdxy2)

<!-- We will release the processed data (such as THINGS-EEG1, THINGS-EEG2, THINGS-MEG, THINGS-fMRI) on [Huggingface], which can be directly used for training.
 -->


<!-- ## Quick training and test  -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Quick training and test</h2>


#### 1. Visual Retrieval

##### Train with `train.sh`

Run [Retrieval/train.sh](Retrieval/train.sh) from the repository root. Choose one command per run. Omitting the mode starts single-modality fMRI training.

**Single-modality training** uses data from multiple subjects. Pass `--data_path` to override the default dataset directory.

```bash
cd Retrieval/
bash train.sh eeg
bash train.sh meg
bash train.sh fmri
```

**Stage 1** trains a joint model on visual concepts shared across EEG, MEG, and fMRI.

```bash
bash Retrieval/train.sh joint
```

**Stage 2** fine-tunes the joint model on one modality. Replace the placeholder with the absolute path to your Stage 1 checkpoint.

```bash
bash Retrieval/train.sh stage2-eeg  --ckpt_path /path/to/stage_1_checkpoint.pth
bash Retrieval/train.sh stage2-meg  --ckpt_path /path/to/stage_1_checkpoint.pth
bash Retrieval/train.sh stage2-fmri --ckpt_path /path/to/stage_1_checkpoint.pth
```

The script forwards additional options such as `--gpu cuda:1` and `--epochs 20` to Python. For both stages, use `--eeg_data_path`, `--meg_data_path`, or `--fmri_data_path` to override dataset directories. Relative paths resolve from `Retrieval/`.

##### Run the Python scripts directly

To run the commands below, first change into the training directory.

```bash
cd Retrieval/
```
For stage 1, please modify your data set path and run:
```
python -u retrieval_joint_train_EEG_TSSAR_fMRI_rerank_roi_patch_MEG_rerank_concept_matching_hier_align.py \
--logger --gpu cuda:0 --output_dir ./outputs/contrast --modalities eeg meg fmri --eval_modalities eeg meg fmri \
--name BrainStrata_eeg_meg_fMRI_retrieval_concept_matching_b128_joint_train --batch_size 128 \
--encoder_type Unified_TSSAR_ROI_Patch \
--fusion_branch --fusion_mode gating_uni_dim \
--fmri_shared \
--eeg_data_path /path/to/eeg_data \
--meg_data_path /path/to/meg_data \
--fmri_data_path /path/to/fmri_data
```
For stage 2, you can finetune the BrainStrata on THINGS-EEG dataset.
```
python -u retrieval_joint_train_EEG_MEG_TSSAR_fMRI_rerank_roi_patch_hier_align.py --logger --gpu cuda:0 --output_dir ./outputs/contrast --modalities eeg --eval_modalities eeg \
--name BrainStrata_eeg_meg_fMRI_retrieval_b256_joint_train_eeg_finetuning --batch_size 256 \
--encoder_type Unified_TSSAR_ROI_Patch \
--fusion_branch --fusion_mode gating_uni_dim \
--freeze_semantic_decoder \
--load_prototypes \
--ema_update_prototypes \
--wo_loss_hierarchical_align \
--eeg_data_path /path/to/eeg_data \
--ckpt_path /path/to/stage_1_checkpoint.pth
```
Similarily, you can finetune the BrainStrata on THINGS-MEG dataset.
```
python -u retrieval_joint_train_EEG_MEG_TSSAR_fMRI_rerank_roi_patch_hier_align.py --logger --gpu cuda:0 --output_dir ./outputs/contrast --modalities meg --eval_modalities meg \
--name BrainStrata_eeg_meg_fMRI_retrieval_b128_joint_train_meg_finetuning --batch_size 128 \
--encoder_type Unified_TSSAR_ROI_Patch \
--fusion_branch --fusion_mode gating_uni_dim \
--freeze_semantic_decoder \
--load_prototypes \
--ema_update_prototypes \
--wo_loss_hierarchical_align \
--meg_data_path /path/to/meg_data \
--ckpt_path /path/to/stage_1_checkpoint.pth
```
Similarily, you can finetune the BrainStrata on THINGS-fMRI dataset.
```
python -u retrieval_joint_train_EEG_MEG_TSSAR_fMRI_rerank_roi_patch_hier_align.py --logger --gpu cuda:0 --output_dir ./outputs/contrast --modalities fmri --eval_modalities fmri \
--name FLORA_eeg_meg_fMRI_retrieval_b256_joint_train_fmri_finetuning --batch_size 256 \
--encoder_type Unified_TSSAR_ROI_Patch \
--fusion_branch --fusion_mode gating_uni_dim \
--freeze_semantic_decoder \
--ema_update_prototypes \
--wo_loss_hierarchical_align \
--fmri_data_path /path/to/fmri_data \
--ckpt_path /path/to/stage_1_checkpoint.pth
```

We provide the script to evaluate the model:
```
python -u retrieval_joint_train_EEG_MEG_TSSAR_fMRI_rerank_roi_patch_hier_align.py --gpu cuda:0 --output_dir ./outputs/contrast --modalities eeg meg fmri --eval_modalities [eeg/meg/fmri] \
--batch_size 256 \
--encoder_type Unified_TSSAR_ROI_Patch \
--fusion_branch --fusion_mode gating_uni_dim \
--eval --ckpt_path /path/to/stage_2_checkpoint.pth
```

#### 2. Visual Reconstruction
We provide training and evaluation procedure in `Retrieval/Generation_metrics_eeg_unified_model.ipynb` and `Retrieval/Reconstruction_Metrics_EEG.ipynb`, respectively.

#### 3. Visual Captioning

We provide training procedure in `Retrieval/Caption_metrics_eeg.ipynb`. You can run the following script to evaluate the predicted captions.
```
python eval_caption.py --candidates_path path/to/predicted_captions \
--image_dir path/to/images --references_path path/to/target_captions
```