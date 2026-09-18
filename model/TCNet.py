import torch
import torch.nn as nn
import torch.nn.functional as F


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        padding = (self.kernel_size - 1) * self.dilation
        x = self.conv1(F.pad(x, (padding, 0)))
        x = self.dropout(self.relu(self.bn1(x)))
        x = self.conv2(F.pad(x, (padding, 0)))
        x = self.dropout(self.relu(self.bn2(x)))
        shortcut = self.shortcut(residual)
        if x.size(2) != shortcut.size(2):
            min_len = min(x.size(2), shortcut.size(2))
            x = x[:, :, -min_len:]
            shortcut = shortcut[:, :, -min_len:]
        return x + shortcut


class TCNet(nn.Module):
    def __init__(
        self,
        nb_classes,
        Chans=17,
        Samples=1600,
        layers=3,
        kernel_s=10,
        filt=10,
        dropout=0.2,
        F1=8,
        D=2,
        kernLength=64,
        dropout_eeg=0.1,
        dropoutType="Dropout",
    ):
        super().__init__()
        F2 = F1 * D
        self.temporal_dim = Samples // 16
        self.eegnet_conv1 = nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength // 2), bias=False)
        self.eegnet_bn1 = nn.BatchNorm2d(F1)
        self.eegnet_depthwiseconv = nn.Conv2d(F1, F2, (Chans, 1), groups=F1, bias=False)
        self.eegnet_bn2 = nn.BatchNorm2d(F2)
        self.eegnet_elu = nn.ELU()
        self.eegnet_avgpool1 = nn.AvgPool2d((1, 4))
        if dropoutType == "SpatialDropout2D":
            self.eegnet_dropout1 = nn.Dropout2d(dropout_eeg)
            self.eegnet_dropout2 = nn.Dropout2d(dropout_eeg)
        else:
            self.eegnet_dropout1 = nn.Dropout(dropout_eeg)
            self.eegnet_dropout2 = nn.Dropout(dropout_eeg)
        self.eegnet_separableconv = nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), bias=False)
        self.eegnet_bn3 = nn.BatchNorm2d(F2)
        self.eegnet_avgpool2 = nn.AvgPool2d((1, 4))
        tcn_layers = []
        for i in range(layers):
            in_channels = F2 if i == 0 else filt
            tcn_layers.append(TCNBlock(in_channels, filt, kernel_s, dilation=2 ** i, dropout=dropout))
        self.tcn_layers = nn.ModuleList(tcn_layers)
        self.classifier = nn.Linear(filt, nb_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.eegnet_conv1(x)
        x = self.eegnet_bn1(x)
        x = self.eegnet_depthwiseconv(x)
        x = self.eegnet_bn2(x)
        x = self.eegnet_dropout1(self.eegnet_avgpool1(self.eegnet_elu(x)))
        x = self.eegnet_separableconv(x)
        x = self.eegnet_bn3(x)
        x = self.eegnet_dropout2(self.eegnet_avgpool2(self.eegnet_elu(x)))
        x = x.squeeze(2)
        if x.size(2) != self.temporal_dim:
            x = F.interpolate(x, size=self.temporal_dim, mode="linear", align_corners=False)
        for tcn_layer in self.tcn_layers:
            x = tcn_layer(x)
        return self.classifier(x[:, :, -1])
