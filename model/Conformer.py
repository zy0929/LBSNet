'''
@article{song2022eeg,
  title={EEG conformer: Convolutional transformer for EEG decoding and visualization},
  author={Song, Yonghao and Zheng, Qingqing and Liu, Bingchuan and Gao, Xiaorong},
  journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  volume={31},
  pages={710--719},
  year={2022},
  publisher={IEEE}
}
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

# EEG Input: (B, 1, C, T)
class Conformer(nn.Module):
    def __init__(self, n_classes: int, Chans: int, Samples: int, emb_size: int, depth: int, num_heads: int, forward_expansion: int, dropout: float, drop_p: float, forward_drop_p: float):
        super(Conformer, self).__init__()

        self.n_classes = n_classes
        self.Chans = Chans
        self.Samples = Samples
        self.emb_size = emb_size
        self.depth = depth
        self.num_heads = num_heads
        self.forward_expansion = forward_expansion
        self.dropout = dropout
        self.drop_p = drop_p
        self.forward_drop_p = forward_drop_p
        self.scaling = self.emb_size ** 0.5
        self.num_tokens = (self.Samples - 84) // 15

        self.patch_embedding = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=40, kernel_size=(1, 25), stride=(1, 1)),
            nn.Conv2d(in_channels=40, out_channels=40, kernel_size=(self.Chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(num_features=40),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15)),
            nn.Dropout(p=self.dropout),
            nn.Conv2d(in_channels=40, out_channels=self.emb_size, kernel_size=(1, 1), stride=(1, 1)),
            Rearrange('b e h w -> b (h w) e'))

        self.transformer_blocks = nn.ModuleList()

        for _ in range(self.depth):
            self.transformer_blocks.append(nn.ModuleDict({
                "attention_norm": nn.LayerNorm(normalized_shape=self.emb_size),
                "keys": nn.Linear(in_features=self.emb_size, out_features=self.emb_size),
                "queries": nn.Linear(in_features=self.emb_size, out_features=self.emb_size),
                "values": nn.Linear(in_features=self.emb_size, out_features=self.emb_size),
                "attention_dropout": nn.Dropout(p=self.drop_p),
                "attention_projection": nn.Linear(in_features=self.emb_size, out_features=self.emb_size),
                "attention_output_dropout": nn.Dropout(p=self.drop_p),
                "feed_forward_norm": nn.LayerNorm(normalized_shape=self.emb_size),
                "feed_forward": nn.Sequential(
                    nn.Linear(in_features=self.emb_size, out_features=self.forward_expansion * self.emb_size),
                    nn.GELU(),
                    nn.Dropout(p=self.forward_drop_p),
                    nn.Linear(in_features=self.forward_expansion * self.emb_size, out_features=self.emb_size)),
                "feed_forward_output_dropout": nn.Dropout(p=self.drop_p)}))

        self.classifier_block = nn.Sequential(
            nn.Linear(in_features=self.num_tokens * self.emb_size, out_features=256),
            nn.ELU(),
            nn.Dropout(p=self.dropout),
            nn.Linear(in_features=256, out_features=32),
            nn.ELU(),
            nn.Dropout(p=0.25),
            nn.Linear(in_features=32, out_features=self.n_classes))

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        output = self.patch_embedding(eeg)

        for block in self.transformer_blocks:
            residual = output
            attention_input = block["attention_norm"](output)

            queries = rearrange(block["queries"](attention_input), 'b n (h d) -> b h n d', h=self.num_heads)
            keys = rearrange(block["keys"](attention_input), 'b n (h d) -> b h n d', h=self.num_heads)
            values = rearrange(block["values"](attention_input), 'b n (h d) -> b h n d', h=self.num_heads)

            energy = torch.einsum('bhqd,bhkd->bhqk', queries, keys)
            attention = F.softmax(energy / self.scaling, dim=-1)
            attention = block["attention_dropout"](attention)

            attention_output = torch.einsum('bhal,bhlv->bhav', attention, values)
            attention_output = rearrange(attention_output, 'b h n d -> b n (h d)')
            attention_output = block["attention_projection"](attention_output)
            attention_output = block["attention_output_dropout"](attention_output)
            output = attention_output + residual

            residual = output
            output = block["feed_forward_norm"](output)
            output = block["feed_forward"](output)
            output = block["feed_forward_output_dropout"](output)
            output = output + residual

        output = output.reshape(output.size(0), -1)
        output = self.classifier_block(output)
        return output
