from preprocess.SEED_VIG import load_SEED_VIG
from preprocess.SADT import load_SADT

def load_data(dataset_name):
    # SEED_VIG
    if dataset_name == 'SEED_VIG':
        data, labels = load_SEED_VIG()
        n_class = 2
        n_channels = 17
        n_times = 1600

    elif dataset_name == 'SADT':
        data, labels = load_SADT()
        n_class = 2
        n_channels = 30
        n_times = 384

    return data, labels, n_class, n_channels, n_times