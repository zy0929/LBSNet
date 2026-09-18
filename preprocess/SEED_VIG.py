import os
import numpy as np
from scipy.io import loadmat

'''
Dataset: SEED-VIG
Subjects: 23
Channels: 17
Trial: 8 s
Sample Rate: 200 Hz
Label: 0 (Alert) 1 (Fatigue)
'''


def data_extract(data, fs=200, window_sec=8):
    samples, channels = data.shape
    window_samples = fs * window_sec
    epochs = samples // window_samples

    subject_data = np.zeros((epochs, channels, window_samples))
    for epoch in range(epochs):
        start_index = epoch * window_samples
        end_index = start_index + window_samples
        subject_data[epoch, :, :] = data[start_index:end_index, :].T
    return subject_data

def label_extract(labels):
    labels = labels.squeeze(1)

    subject_label = np.zeros(labels.shape[0], dtype=np.int64)
    subject_label[labels > 0.35] = 1
    return subject_label

def load_SEED_VIG():
    root_dir = "/mnt/data2/mazhiyuan/SEED_VIG"
    data_names = [
        '1_20151124_noon_2.mat', '2_20151106_noon.mat', '3_20151024_noon.mat', '4_20151105_noon.mat',
        '4_20151107_noon.mat', '5_20141108_noon.mat', '5_20151012_night.mat', '6_20151121_noon.mat',
        '7_20151015_night.mat', '8_20151022_noon.mat', '9_20151017_night.mat', '10_20151125_noon.mat',
        '11_20151024_night.mat', '12_20150928_noon.mat', '13_20150929_noon.mat', '14_20151014_night.mat',
        '15_20151126_night.mat', '16_20151128_night.mat', '17_20150925_noon.mat', '18_20150926_noon.mat',
        '19_20151114_noon.mat', '20_20151129_night.mat', '21_20151016_noon.mat'
    ]

    all_subject_data = []
    all_subject_label = []
    for data_name in data_names:
        data_path = os.path.join(root_dir, "Raw_Data", data_name)
        label_path = os.path.join(root_dir, "perclos_labels", data_name)
        data = loadmat(data_path)["EEG"]["data"][0, 0]
        labels = loadmat(label_path)["perclos"]
        all_subject_data.append(data_extract(data))
        all_subject_label.append(label_extract(labels))

    return all_subject_data, all_subject_label
