import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal


class MBSTFormer(nn.Module):

    def __init__(self, in_planes, out_planes, radix, time_points, num_classes, power_windows):
        super(MBSTFormer, self).__init__()

        self.in_planes = in_planes
        self.out_planes = out_planes
        self.radix = radix
        self.time_points = time_points
        self.num_classes = num_classes
        self.power_windows = power_windows
        self.num_bands = 5
        self.scale_factor = out_planes ** -0.5
        self.fft_size = 1 << (2 * self.time_points - 1).bit_length()

        sampling_rates = {
            384: 128,
            500: 500,
            1600: 200,
            2400: 300,
        }
        if self.time_points not in sampling_rates:
            raise ValueError(
                "MBSTFormer supports 384-, 500-, 1600-, or "
                "2400-point trials"
            )
        sampling_rate = sampling_rates[self.time_points]
        bands = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 51))

        impulse = np.zeros(self.time_points, dtype=np.float64)
        impulse[0] = 1.0
        impulse_responses = []

        for low, high in bands:
            b, a = signal.butter(N=5, Wn=[low, high], btype="bandpass", fs=sampling_rate)
            impulse_response = signal.lfilter(b, a, impulse).astype(np.float32)
            impulse_responses.append(impulse_response)

        impulse_responses = torch.from_numpy(np.stack(impulse_responses, axis=0))

        frequency_response = torch.fft.rfft(impulse_responses, n=self.fft_size, dim=-1)

        self.register_buffer(
            "frequency_response",
            frequency_response,
        )

        self.block1 = nn.Sequential(
            nn.Conv1d(
                in_channels=self.in_planes * self.radix,
                out_channels=self.out_planes * self.radix,
                kernel_size=1,
                groups=self.radix,
                bias=False,
            ),
            nn.BatchNorm1d(self.out_planes * self.radix),
        )

        self.block2 = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    in_channels=self.out_planes,
                    out_channels=self.out_planes,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    groups=self.out_planes,
                    bias=False,
                ),
                nn.BatchNorm1d(self.out_planes),
            )
            for kernel_size in [125, 63, 31, 15, 7]
        ])

        self.to_query = nn.Linear(
            in_features=self.out_planes,
            out_features=self.out_planes,
        )

        self.to_key = nn.Linear(
            in_features=self.out_planes,
            out_features=self.out_planes,
        )

        self.global_weight = nn.Parameter(
            torch.randn(self.out_planes, 1)
        )

        self.projection = nn.Linear(
            in_features=self.out_planes,
            out_features=self.out_planes,
        )

        self.final = nn.Linear(
            in_features=self.out_planes,
            out_features=self.out_planes,
        )

        self.block3 = nn.Sequential(
            nn.Linear(
                in_features=self.out_planes,
                out_features=self.out_planes * 4,
            ),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(
                in_features=self.out_planes * 4,
                out_features=self.out_planes,
            ),
            nn.Dropout(0.3),
        )

        self.block4 = nn.Dropout(0.5)

        self.classifier_block = nn.Sequential(
            nn.Linear(
                in_features=self.out_planes * self.power_windows,
                out_features=self.num_classes,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, channels, time_points = x.shape
        original_dtype = x.dtype

        output = x[:, 0].float()

        output = torch.fft.rfft(output, n=self.fft_size, dim=-1)

        output = (output[:, None, :, :] * self.frequency_response[None, :, None, :])

        output = torch.fft.irfft(output, n=self.fft_size, dim=-1,)[..., :time_points]

        output = output.reshape(batch_size, self.num_bands * channels, time_points,).to(dtype=original_dtype)

        output = self.block1(output)

        branches = torch.split(output, self.out_planes, dim=1,)

        output = sum(
            temporal_conv(branch)
            for branch, temporal_conv in zip(
                branches,
                self.block2,
            )
        )

        output = F.gelu(output)
        output = output.transpose(1, 2)

        query = F.normalize(
            self.to_query(output),
            dim=-1,
        )

        key = F.normalize(
            self.to_key(output),
            dim=-1,
        )

        weights = F.normalize(
            (query @ self.global_weight) * self.scale_factor,
            dim=1,
        )

        global_token = torch.sum(
            weights * query,
            dim=1,
            keepdim=True,
        )

        attention = (
            self.projection(
                global_token.expand_as(key) * key
            )
            + query
        )

        attention = self.final(attention)
        attention = attention + output
        attention = attention + self.block3(attention)
        output = attention.transpose(1, 2)

        output = output.reshape(
            batch_size,
            self.out_planes,
            self.power_windows,
            time_points // self.power_windows,
        )

        output = torch.log(
            torch.clamp(
                torch.mean(output.pow(2), dim=3),
                min=1e-4,
                max=1e4,
            )
        )

        output = self.block4(output)
        output = output.reshape(output.size(0), -1)
        output = self.classifier_block(output)

        return output
