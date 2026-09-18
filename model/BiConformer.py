import torch
import torch.nn as nn
import torch.nn.functional as F


class CSAMLayer(nn.Module):
    def __init__(self, channel, reduction=4, spatial_kernel=7):
        super().__init__()
        reduced = max(1, channel // reduction)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channel, 1, bias=False),
        )
        self.conv_new = nn.Conv2d(channel, channel, (3, 1))
        self.conv_pointwise = nn.Conv2d(channel, channel, 1, groups=channel, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.batch_norm = nn.BatchNorm2d(channel)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.permute(0, 2, 1, 3)
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        out = torch.cat((max_out, avg_out, max_out + avg_out), dim=2)
        out = self.conv_new(out)
        out = self.relu(out)
        out = self.batch_norm(out)
        out = self.conv_pointwise(out)
        x = self.sigmoid(out) * x
        return x.permute(0, 2, 1, 3)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.encoding = nn.Parameter(torch.zeros(max_len, d_model))

    def forward(self, x):
        pos_encoding = self.encoding[:x.size(0), :].unsqueeze(1).expand_as(x)
        return x + pos_encoding


class BiConformer(nn.Module):
    def __init__(self, num_channels=17, num_classes=3, num_samples=1600):
        super().__init__()
        self.conv1_fwd = nn.Conv2d(1, 10, kernel_size=(1, 15), stride=1, bias=False)
        self.conv1_bwd = nn.Conv2d(1, 10, kernel_size=(1, 15), stride=1, bias=False)
        self.conv1_fwd_1 = nn.Conv2d(10, 10, kernel_size=(1, 15), stride=1, bias=False, padding=(0, 7))
        self.conv1_bwd_1 = nn.Conv2d(10, 10, kernel_size=(1, 15), stride=1, bias=False, padding=(0, 7))
        self.conv2 = nn.Conv2d(30, 30, kernel_size=(num_channels, 1), stride=1, bias=False)
        self.pointwise_conv = nn.Conv2d(30, 30, kernel_size=1)
        self.pooling = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15), padding=0)
        self.dropout = nn.Dropout(p=0.5)
        self.csam = CSAMLayer(num_channels)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=30, nhead=2, dim_feedforward=64, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=3)
        self.bn1 = nn.BatchNorm2d(10)
        self.bn2 = nn.BatchNorm2d(10)
        self.bn3 = nn.BatchNorm2d(10)
        self.bn4 = nn.BatchNorm2d(10)
        self.bn5 = nn.BatchNorm2d(10)
        self.conv_c = nn.Conv2d(10, 10, 1)
        conv_time = num_samples - 14
        pooled_time = max(1, ((conv_time - 75) // 15) + 1)
        self.positional_encoding = PositionalEncoding(d_model=30, max_len=pooled_time)
        self.fc = nn.Linear(30 * pooled_time, num_classes)

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"BiConformer expects input shape (B, 1, C, T) or (B, C, T), got {tuple(x.shape)}")
        x_f = self.bn1(F.elu(self.conv1_fwd(x)))
        x_f_res = x_f
        x_b = self.bn2(F.elu(self.conv1_bwd(x.flip(dims=[3]))))
        x_b_res = x_b
        x_c = self.bn5(F.elu(self.conv_c(x_f + x_b)))
        x_f = self.bn3(F.elu(self.conv1_fwd_1(x_f))) + x_f_res
        x_b = self.bn4(F.elu(self.conv1_bwd_1(x_b))) + x_b_res
        x = torch.cat((x_f, x_b, x_c), dim=1)
        x = self.csam(x)
        x = self.pointwise_conv(self.conv2(x))
        x = self.pooling(x.pow(2))
        x = torch.log(torch.clamp(x, min=1e-4))
        x = self.dropout(x)
        x = x.squeeze(dim=2).permute(2, 0, 1)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        x = x.permute(1, 2, 0)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)
