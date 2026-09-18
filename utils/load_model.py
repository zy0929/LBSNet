import torch
import torch.nn as nn


def load_model(model_params, config, n_class, n_channels, n_times, logger, device):
    # LBSNet
    if model_params['name'] == 'LBSNet':
        from model.LBSNet import LBSNet

        sampling_rates = {(30, 384): 128, (17, 1600): 200}
        params = {k: v for k, v in model_params.items() if k != 'name'}

        dataset_params = params.pop('dataset_params', None)
        if dataset_params is not None:
            dataset_names = {(30, 384): 'SADT', (17, 1600): 'SEED_VIG'}
            data_shape = (n_channels, n_times)
            if data_shape not in dataset_names:
                raise ValueError(
                    f"Unsupported LBSNet input shape for dataset-specific "
                    f"parameters: {data_shape}")
            dataset_name = dataset_names[data_shape]
            params.update(dataset_params[dataset_name])

        model = LBSNet(
            n_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            sampling_rate=sampling_rates[(n_channels, n_times)],
            **params
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'],
                                     weight_decay=config['train']['weight_decay'])
        return model, criterion, optimizer

    # EEGNet
    if model_params['name'] == 'EEGNet':
        from model.EEGNet import EEGNet
        model = EEGNet(
            n_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            kernLenght=model_params['kernLenght'],
            F1=model_params['F1'],
            D=model_params['D'],
            F2=model_params['F2'],
            dropoutRate=model_params['dropoutRate'],
            norm_rate=model_params['norm_rate']
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)

    # Conformer
    elif model_params['name'] == 'Conformer':
        from model.Conformer import Conformer
        model = Conformer(
            n_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            emb_size=model_params['emb_size'],
            depth=model_params['depth'],
            num_heads=model_params['num_heads'],
            forward_expansion=model_params['forward_expansion'],
            dropout=model_params['dropout'],
            drop_p=model_params['drop_p'],
            forward_drop_p=model_params['forward_drop_p'],
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)
    
    # Deformer
    elif model_params['name'] == 'Deformer':
        from model.Deformer import Deformer
        model = Deformer(
            num_chan=n_channels,
            num_time=n_times,
            temporal_kernel=model_params['temporal_kernel'],
            num_kernel=model_params['num_kernel'],
            num_classes=n_class,
            depth=model_params['depth'],
            heads=model_params['heads'],
            mlp_dim=model_params['mlp_dim'],
            dim_head=model_params['dim_head'],
            dropout=model_params['dropoutRate']
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)

    # DSAINet
    elif model_params['name'] == 'DSAINet':
        from model.DSAINet import DSAINet
        model = DSAINet(
            n_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            emb_size=model_params['emb_size'],
            heads=model_params['heads'],
            attn_depth=model_params['attn_depth'],
            attn_dropout=model_params['attn_dropout'],
            eeg1_f1=model_params['eeg1_f1'],
            eeg1_kernel_size=model_params['eeg1_kernel_size'],
            eeg1_D=model_params['eeg1_D'],
            eeg1_pooling_size1=model_params['eeg1_pooling_size1'],
            eeg1_pooling_size2=model_params['eeg1_pooling_size2'],
            eeg1_dropout_rate=model_params['eeg1_dropout_rate'],
            branch_1_kernels=model_params['branch_1_kernels'],
            branch_2_kernels=model_params['branch_2_kernels'],
            conv_expansion=model_params['conv_expansion'],
            conv_dropout=model_params['conv_dropout'],
            intra_ffn_expansion=model_params['intra_ffn_expansion'],
            inter_ffn_expansion=model_params['inter_ffn_expansion'],
            big_residual=model_params['big_residual'],
            big_residual_learnable=model_params['big_residual_learnable'],
            cls_dropout=model_params['cls_dropout']
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)

    # TCNet
    elif model_params['name'] == 'TCNet':
        from model.TCNet import TCNet
        model = TCNet(
            nb_classes=n_class,
            Chans=n_channels,
            Samples=n_times,
            layers=model_params['layers'],
            kernel_s=model_params['kernel_s'],
            filt=model_params['filt'],
            dropout=model_params['dropout'],
            F1=model_params['F1'],
            D=model_params['D'],
            kernLength=model_params['kernLength'],
            dropout_eeg=model_params['dropout_eeg'],
            dropoutType=model_params['dropoutType']
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)

    # MBSTFormer
    elif model_params['name'] == 'MBSTFormer':
        from model.MBSTFormer import MBSTFormer
        model = MBSTFormer(
            in_planes=n_channels,
            out_planes=model_params['out_planes'],
            radix=model_params['radix'],
            time_points=n_times,
            num_classes=n_class,
            power_windows=model_params['power_windows']
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)

    # BiConformer
    elif model_params['name'] == 'BiConformer':
        from model.BiConformer import BiConformer
        model = BiConformer(
            num_channels=n_channels,
            num_classes=n_class,
            num_samples=n_times
        ).to(device)
        weight_decay = config['train']['weight_decay']
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'], weight_decay=weight_decay)

    return model, criterion, optimizer
