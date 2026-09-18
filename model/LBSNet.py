import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal


class SpatiotemporalEncoder(nn.Module):

    def __init__(self, n_features, Chans, Samples, sampling_rate):
        super(SpatiotemporalEncoder, self).__init__()
        self.Samples = Samples
        self.fft_size = 1 << (2 * Samples - 1).bit_length()

        impulse = np.zeros(Samples, dtype=np.float64)
        impulse[0] = 1.0
        responses = []
        for low, high in ((1, 4), (4, 8), (8, 14), (14, 31), (31, 51)):
            sos = signal.butter(5, [low, high], btype="bandpass", fs=sampling_rate, output="sos")
            responses.append(signal.sosfilt(sos, impulse).astype(np.float32))
        self.register_buffer(
            "frequency_response",
            torch.fft.rfft(torch.from_numpy(np.stack(responses)), n=self.fft_size))

        self.temporal = nn.ModuleList()
        for kernel in (125, 63, 31, 15, 7):
            length = max(1, 2 * round((kernel * sampling_rate / 128 - 1) / 2) + 1)
            conv = nn.Conv1d(
                in_channels=1, out_channels=1, kernel_size=length,
                padding=length // 2, bias=False)
            nn.init.dirac_(conv.weight)
            self.temporal.append(conv)
        self.spatial_maps = nn.Parameter(torch.empty(n_features, Chans))
        nn.init.orthogonal_(self.spatial_maps)

    def forward(self, x):
        spectrum = torch.fft.rfft(x[:, 0].float(), n=self.fft_size, dim=-1)
        bands = torch.fft.irfft(spectrum[:, None] * self.frequency_response[None, :, None], n=self.fft_size, dim=-1)
        bands = bands[..., :self.Samples].to(dtype=x.dtype)
        batch, _, channels, samples = bands.shape
        bands = torch.stack([
            conv(band.reshape(batch * channels, 1, samples)).reshape(batch, channels, samples)
            for conv, band in zip(self.temporal, bands.unbind(1))], dim=1)
        bands = bands - bands.mean(2, keepdim=True)
        maps = self.spatial_maps - self.spatial_maps.mean(1, keepdim=True)
        maps = F.normalize(maps, dim=1, eps=1e-6)
        features = F.conv1d(bands.flatten(0, 1), maps.unsqueeze(-1))
        features = features.reshape(batch, 5, len(maps), samples)
        return features


class CrossBandRecalibration(nn.Module):

    def __init__(self, attention_hidden):
        super(CrossBandRecalibration, self).__init__()
        self.score = nn.Sequential(
            nn.Linear(in_features=5, out_features=attention_hidden),
            nn.ReLU(),
            nn.Linear(in_features=attention_hidden, out_features=5))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, features):
        descriptor = features.square().mean((2, 3)).clamp(1e-4, 1e4).log()
        band_weights = self.score(descriptor).softmax(1)
        features = features * band_weights.sqrt()[:, :, None, None]
        return features


class StateGuidedTemporalAggregation(nn.Module):

    def __init__(self, n_prototypes, window_samples, temperature, time_temperature):
        super(StateGuidedTemporalAggregation, self).__init__()
        self.window_samples = window_samples
        self.temperature = temperature
        self.time_temperature = float(time_temperature)
        self.prototypes = nn.Parameter(torch.empty(n_prototypes, 5))
        nn.init.normal_(self.prototypes, std=0.1)
        self.importance = nn.Parameter(torch.zeros(n_prototypes))

    def forward(self, features):
        samples = features.shape[-1]
        spectrum = torch.fft.rfft(features, dim=-1)
        factor = torch.full((samples // 2 + 1,), -1j, dtype=spectrum.dtype, device=features.device)
        factor[0] = 0
        factor[-1] = factor[-1] * (samples % 2)
        quadrature = torch.fft.irfft(spectrum * factor, n=samples, dim=-1)
        envelope = (features.square() + quadrature.square()) / 2
        activity = envelope.mean(2).reshape(features.shape[0], 5, -1, self.window_samples).mean(-1)
        windows = activity.clamp_min(1e-8).log().transpose(1, 2)
        windows = windows - windows.mean(-1, keepdim=True)
        windows = windows / (windows.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        templates = self.prototypes - self.prototypes.mean(-1, keepdim=True)
        templates = F.normalize(templates, dim=1, eps=1e-6)
        scores = torch.einsum("btd,rd->brt", windows, templates)
        assignments = (scores / self.temperature).softmax(dim=1)
        scores = (assignments * self.importance[None, :, None]).sum(1)
        window_weights = (scores / self.time_temperature).softmax(-1)
        power = features.square().reshape(*features.shape[:3], -1, self.window_samples).mean(-1)
        pooled = (power * window_weights[:, None, None]).sum(-1)
        pooled = pooled / features.shape[2]
        output = pooled.clamp(1e-8, 1e4).log().flatten(1)
        return output


class LBSNet(nn.Module):

    # Final settings: R = n_prototypes, Delta = window_seconds, M = n_features.
    # We used R=4, Delta=0.5 s, and M=2 for SADT,
    # and R=2, Delta=0.5 s, and M=4 for SEED-VIG.

    def __init__(self, n_classes: int, Chans: int, Samples: int, sampling_rate: float,
                 n_features: int = 4, n_prototypes: int = 4, window_seconds: float = 0.5,
                 temperature: float = 0.2,
                 time_temperature: float = 0.2, attention_hidden: int = 5,
                 dropout: float = 0.5, hidden_dims: tuple = (32, 16)):
        super(LBSNet, self).__init__()

        self.n_classes = n_classes
        self.Chans = Chans
        self.Samples = Samples
        self.fft_size = 1 << (2 * Samples - 1).bit_length()
        self.window_samples = round(sampling_rate * window_seconds)
        self.temperature = temperature
        self.time_temperature = float(time_temperature)

        self.blocks = nn.Sequential(
            SpatiotemporalEncoder(n_features, Chans, Samples, sampling_rate),
            CrossBandRecalibration(attention_hidden),
            StateGuidedTemporalAggregation(n_prototypes, self.window_samples,
                                           temperature, time_temperature))
        self.classifier = nn.Sequential(
            nn.Linear(in_features=5 * n_features, out_features=hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=hidden_dims[0], out_features=hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=hidden_dims[1], out_features=self.n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks(x)
        output = self.classifier(features)
        return output
