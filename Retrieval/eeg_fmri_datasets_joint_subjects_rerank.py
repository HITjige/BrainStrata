import random
import numpy as np


class EEGfMRIDataset():
    def __init__(self, eeg_dataset=None, fmri_dataset=None, one_stage=False, train=True, no_ave=False):
        self.eeg_dataset = eeg_dataset
        self.fmri_dataset = fmri_dataset
        self.one_stage = one_stage
        self.train = train
        self.no_ave = no_ave

        self.eeg_data = eeg_dataset.data  # 633 * 10 * 4 * eeg_subjects
        self.eeg_n_sub = eeg_dataset.n_sub  # Number of EEG subjects
        self.eeg_index_n_sub = eeg_dataset.n_cls * 10 * 4 if train else eeg_dataset.n_cls
        self.eeg_subjects = eeg_dataset.subjects  # List of EEG subjects
        self.eeg_adap_subject = eeg_dataset.adap_subject
        self.eeg_image_features = eeg_dataset.img_features  # EEG image features
        self.eeg_text_features = eeg_dataset.text_features  # EEG text features
        self.shared_index = eeg_dataset.shared_index  # Shared concept index for EEG and fMRI dataset

        self.fmri_data = fmri_dataset.data  # 633 * 12 * 1 * fmri_subjects
        self.fmri_n_sub = fmri_dataset.n_sub  # Number of fMRI subjects
        self.fmri_subjects = fmri_dataset.subjects  # List of fMRI subjects
        self.fmri_image_features = fmri_dataset.img_features  # fMRI image features
        self.fmri_text_features = fmri_dataset.text_features  # fMRI text features
        self.fmri_masks = fmri_dataset.masks

    def __getitem__(self, index):
        # Get the index of the concept in the EEG dataset
        eeg_concept_id = (index % self.eeg_index_n_sub) // (10 * 4) if self.train else (index % self.eeg_index_n_sub)
        # eeg_true_concept_id = self.shared_index[eeg_concept_id]
        eeg_sub_id = index // self.eeg_index_n_sub
        eeg_image_idx = (index % self.eeg_index_n_sub) // (4) if self.train else (index % self.eeg_index_n_sub)
        eeg_data = self.eeg_data[index]
        eeg_sub_id = self.eeg_subjects[eeg_sub_id] if self.train or self.eeg_adap_subject is None else self.eeg_adap_subject
        eeg_image_features = self.eeg_image_features[eeg_image_idx]
        eeg_text_features = self.eeg_text_features[eeg_concept_id]

        if self.one_stage:
            if eeg_concept_id in self.shared_index:
                fmri_concept_id = self.shared_index.index(eeg_concept_id)  # Get the index of the concept in the fMRI dataset
                match_mask = np.ones((), dtype=bool)  # EEG-fMRI matching mask
            else:
                fmri_concept_id = 0
                match_mask = np.zeros((), dtype=bool)
        else:
            fmri_concept_id = eeg_concept_id
            match_mask = np.ones((), dtype=bool)  # EEG-fMRI matching mask

        fmri_sub_id = random.randint(0, self.fmri_n_sub - 1)  # Randomly select an fMRI subject
        fmri_image_id = random.randint(0, 11)  # Randomly select an image of the concept
        fmri_image_idx = fmri_concept_id * 12 + fmri_image_id
        if self.train or self.no_ave:
            fmri_data = self.fmri_data[fmri_sub_id][fmri_image_idx]
        else:
            fmri_data = self.fmri_data[fmri_sub_id][fmri_concept_id]
        fmri_mask = self.fmri_masks[fmri_sub_id]
        fmri_sub_id = self.fmri_subjects[fmri_sub_id]
        fmri_image_features = self.fmri_image_features[fmri_image_idx]
        fmri_text_features = self.fmri_text_features[fmri_concept_id]

        return eeg_data, eeg_sub_id, eeg_image_features, eeg_text_features, eeg_concept_id, fmri_concept_id, fmri_data, fmri_sub_id, fmri_image_features, fmri_text_features, fmri_mask, match_mask

    def __len__(self):
        return len(self.eeg_dataset)  # EEG dataset length > fmri dataset length


class EEGfMRIDataset2():
    def __init__(self, eeg_dataset=None, fmri_dataset=None, one_stage=False, train=True, no_ave=False):
        # EEG and fMRI unified dataset leading to fMRI samples
        self.eeg_dataset = eeg_dataset
        self.fmri_dataset = fmri_dataset
        self.one_stage = one_stage
        self.train = train
        self.no_ave = no_ave

        self.eeg_data = eeg_dataset.data  # 633 * 10 * 4 * eeg_subjects
        self.eeg_n_sub = eeg_dataset.n_sub  # Number of EEG subjects
        self.eeg_index_n_sub = eeg_dataset.n_cls * 10 * 4 if train else eeg_dataset.n_cls
        self.eeg_subjects = eeg_dataset.subjects  # List of EEG subjects
        self.eeg_adap_subject = eeg_dataset.adap_subject
        self.eeg_image_features = eeg_dataset.img_features  # EEG image features
        self.eeg_text_features = eeg_dataset.text_features  # EEG text features
        self.shared_index = eeg_dataset.shared_index  # Shared concept index for EEG and fMRI dataset

        self.fmri_data = fmri_dataset.data  # 633 * 12 * 1 * fmri_subjects
        self.fmri_n_sub = fmri_dataset.n_sub  # Number of fMRI subjects
        self.fmri_subjects = fmri_dataset.subjects  # List of fMRI subjects
        self.fmri_image_features = fmri_dataset.img_features  # fMRI image features
        self.fmri_text_features = fmri_dataset.text_features  # fMRI text features
        self.fmri_masks = fmri_dataset.masks

    def __getitem__(self, index):
        fmri_sub_id = None
        for i, cum_len in enumerate(self.fmri_dataset.cumulative_data_lens[1:]):
            if index < cum_len:
                fmri_sub_id = i
                break
        fmri_mask = self.fmri_masks[fmri_sub_id]
        fmri_image_idx = fmri_subject_offset = index - self.fmri_dataset.cumulative_data_lens[fmri_sub_id]
        fmri_data = self.fmri_data[fmri_sub_id][fmri_subject_offset]
        fmri_sub_id = self.fmri_subjects[fmri_sub_id]  # 获取被试标识符
        fmri_concept_id = fmri_subject_offset // 12
        fmri_image_id = fmri_subject_offset % 12
        fmri_image_features = self.fmri_image_features[fmri_subject_offset]
        fmri_text_features = self.fmri_text_features[fmri_concept_id]

        if self.one_stage:
            eeg_concept_id = self.shared_index[fmri_concept_id]
            match_mask = np.ones((), dtype=bool)  # EEG-fMRI matching mask
        else:
            eeg_concept_id = fmri_concept_id
            match_mask = np.ones((), dtype=bool)  # EEG-fMRI matching mask
        # eeg_concept_id = self.shared_index[fmri_concept_id]
        eeg_sub_id = random.randint(0, self.eeg_n_sub - 1)
        eeg_image_id = random.randint(0, 9)
        eeg_image_idx = eeg_concept_id * 10 + eeg_image_id
        eeg_idx = eeg_sub_id * self.eeg_index_n_sub + eeg_image_idx * 4
        eeg_data = self.eeg_data[eeg_idx:eeg_idx + 4].mean(0)
        eeg_sub_id = self.eeg_subjects[eeg_sub_id] if self.train or self.eeg_adap_subject is None else self.eeg_adap_subject
        eeg_image_features = self.eeg_image_features[eeg_image_idx]
        eeg_text_features = self.eeg_text_features[eeg_concept_id]

        # print(f"eeg_sub_id: {eeg_sub_id}, fmri_sub_id: {fmri_sub_id}, eeg_concept_id: {eeg_concept_id}, fmri_concept_id: {fmri_concept_id}, eeg_image_id: {eeg_image_id}, fmri_image_id: {fmri_image_id}, eeg_image_idx: {eeg_image_idx}, fmri_image_idx: {fmri_image_idx}")

        return eeg_data, eeg_sub_id, eeg_image_features, eeg_text_features, eeg_concept_id, fmri_concept_id, fmri_data, fmri_sub_id, fmri_image_features, fmri_text_features, fmri_mask, match_mask

    def __len__(self):
        return len(self.fmri_dataset)  # EEG dataset length > fmri dataset length


class EEGMEGfMRIDataset():
    def __init__(self, eeg_dataset=None, meg_dataset=None, fmri_dataset=None, one_stage=False, train=True, no_ave=False):
        self.eeg_dataset = eeg_dataset
        self.meg_dataset = meg_dataset
        self.fmri_dataset = fmri_dataset
        self.one_stage = one_stage
        self.train = train
        self.no_ave = no_ave

        self.eeg_data = eeg_dataset.data  # 633 * 10 * 4 * eeg_subjects
        self.eeg_n_sub = eeg_dataset.n_sub  # Number of EEG subjects
        self.eeg_index_n_sub = eeg_dataset.n_cls * 10 * 4 if train else eeg_dataset.n_cls
        self.eeg_subjects = eeg_dataset.subjects  # List of EEG subjects
        self.eeg_adap_subject = eeg_dataset.adap_subject
        self.eeg_image_features = eeg_dataset.img_features  # EEG image features
        self.eeg_text_features = eeg_dataset.text_features  # EEG text features
        self.eeg_low_img_features = eeg_dataset.low_img_features  # EEG low-level image features
        self.eeg_high_img_features = eeg_dataset.high_img_features  # EEG high-level image features
        self.shared_index = eeg_dataset.shared_index  # Shared concept index for EEG and fMRI dataset

        if meg_dataset:
            self.meg_data = meg_dataset.data  # 633 * 12 * meg_subjects
            self.meg_n_sub = meg_dataset.n_sub  # Number of MEG subjects
            self.meg_index_n_sub = meg_dataset.n_cls * 12 if train else meg_dataset.n_cls
            self.meg_subjects = meg_dataset.subjects  # List of MEG subjects
            self.meg_adap_subject = meg_dataset.adap_subject
            self.meg_image_features = meg_dataset.img_features  # EEG image features
            self.meg_text_features = meg_dataset.text_features  # EEG text features
            self.meg_low_img_features = meg_dataset.low_img_features  # MEG low-level image features
            self.meg_high_img_features = meg_dataset.high_img_features  # MEG high-level image features

        if fmri_dataset:
            self.fmri_data = fmri_dataset.data  # 633 * 12 * 1 * fmri_subjects
            self.fmri_n_sub = fmri_dataset.n_sub  # Number of fMRI subjects
            self.fmri_subjects = fmri_dataset.subjects  # List of fMRI subjects
            self.fmri_image_features = fmri_dataset.img_features  # fMRI image features
            self.fmri_text_features = fmri_dataset.text_features  # fMRI text features
            self.fmri_low_img_features = fmri_dataset.low_img_features  # fMRI low-level image features
            self.fmri_high_img_features = fmri_dataset.high_img_features  # fMRI high-level image features
            self.fmri_masks = fmri_dataset.masks

    def __getitem__(self, index):
        # Get the index of the concept in the EEG dataset
        eeg_concept_id = (index % self.eeg_index_n_sub) // (10 * 4) if self.train else (index % self.eeg_index_n_sub)
        # eeg_true_concept_id = self.shared_index[eeg_concept_id]
        eeg_sub_id = index // self.eeg_index_n_sub
        eeg_image_idx = (index % self.eeg_index_n_sub) // (4) if self.train else (index % self.eeg_index_n_sub)
        eeg_data = self.eeg_data[index]
        eeg_sub_id = self.eeg_subjects[eeg_sub_id] if self.train or self.eeg_adap_subject is None else self.eeg_adap_subject
        eeg_image_features = self.eeg_image_features[eeg_image_idx]
        eeg_text_features = self.eeg_text_features[eeg_concept_id]
        eeg_low_img_features = self.eeg_low_img_features[eeg_image_idx]
        eeg_high_img_features = self.eeg_high_img_features[eeg_image_idx]

        meg_concept_id = eeg_concept_id

        if self.one_stage and self.fmri_dataset:
            if eeg_concept_id in self.shared_index:
                fmri_concept_id = self.shared_index.index(eeg_concept_id)  # Get the index of the concept in the fMRI dataset
                match_mask = np.ones((), dtype=bool)  # EEG-fMRI matching mask
            else:
                fmri_concept_id = 0
                match_mask = np.zeros((), dtype=bool)
        else:
            fmri_concept_id = eeg_concept_id
            match_mask = np.ones((), dtype=bool)  # EEG-fMRI matching mask

        if self.meg_dataset:
            meg_sub_id = random.randint(0, self.meg_n_sub - 1)  # Randomly select an MEG subject
            meg_image_id = random.randint(0, 11)  # Randomly select an image of the concept
            meg_image_idx = meg_concept_id * 12 + meg_image_id
            if self.train or self.no_ave:
                meg_data = self.meg_data[meg_sub_id * self.meg_index_n_sub + meg_image_idx]
            else:
                meg_data = self.meg_data[meg_sub_id * self.meg_index_n_sub + meg_concept_id]
            meg_sub_id = self.meg_subjects[meg_sub_id]
            meg_image_features = self.meg_image_features[meg_image_idx] if self.train else self.meg_image_features[::12][meg_concept_id]
            meg_text_features = self.meg_text_features[meg_concept_id]
            meg_low_img_features = self.meg_low_img_features[meg_image_idx]
            meg_high_img_features = self.meg_high_img_features[meg_image_idx]

        if self.fmri_dataset:
            fmri_sub_id = random.randint(0, self.fmri_n_sub - 1)  # Randomly select an fMRI subject
            fmri_image_id = random.randint(0, 11)  # Randomly select an image of the concept
            fmri_image_idx = fmri_concept_id * 12 + fmri_image_id
            if self.train or self.no_ave:
                fmri_data = self.fmri_data[fmri_sub_id][fmri_image_idx]
            else:
                fmri_data = self.fmri_data[fmri_sub_id][fmri_concept_id]
            fmri_mask = self.fmri_masks[fmri_sub_id]
            fmri_sub_id = self.fmri_subjects[fmri_sub_id]
            fmri_image_features = self.fmri_image_features[fmri_image_idx] if self.train else self.fmri_image_features[::12][fmri_concept_id]
            fmri_text_features = self.fmri_text_features[fmri_concept_id]
            fmri_low_img_features = self.fmri_low_img_features[fmri_image_idx]
            fmri_high_img_features = self.fmri_high_img_features[fmri_image_idx]

        data = {}
        data["eeg"] = (eeg_data, eeg_sub_id, eeg_image_features, eeg_text_features, eeg_concept_id, eeg_low_img_features, eeg_high_img_features)
        if self.meg_dataset:
            data["meg"] = (meg_data, meg_sub_id, meg_image_features, meg_text_features, meg_concept_id, meg_low_img_features, meg_high_img_features)
        if self.fmri_dataset:
            data["fmri"] = (fmri_data, fmri_sub_id, fmri_image_features, fmri_text_features, fmri_concept_id, fmri_mask, match_mask, fmri_low_img_features, fmri_high_img_features)

        return data

    def __len__(self):
        return len(self.eeg_dataset)  # EEG dataset length > MEG dataset length > fmri dataset length