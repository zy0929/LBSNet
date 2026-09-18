import os
import numpy as np
from scipy.io import loadmat

'''
Dataset: SADT
Subjects: 11
Channels: 30
Trial: 3s
Sample Rate: 128Hz
Label: 0 (Alert) 1 (Fatigue)
'''

def data_extract(data, index):
    index = index.squeeze(1)

    all_subject_data = []
    for subject in np.unique(index):
        subject_data = data[index == subject]
        all_subject_data.append(subject_data)
    return all_subject_data

def label_extract(labels, index):
    labels = labels.squeeze(1).astype(np.int64)
    index = index.squeeze(1)

    all_subject_label = []
    for subject in np.unique(index):
        subject_label = labels[index == subject]
        all_subject_label.append(subject_label)
    return all_subject_label

def load_SADT():
    root_dir = "/mnt/data2/mazhiyuan/SADT"
    data_name = "dataset.mat"

    data_path = os.path.join(root_dir, data_name)
    data = loadmat(data_path)["EEGsample"]
    labels = loadmat(data_path)["substate"]
    index = loadmat(data_path)["subindex"]

    all_subject_data = data_extract(data, index)
    all_subject_label = label_extract(labels, index)

    return all_subject_data, all_subject_label