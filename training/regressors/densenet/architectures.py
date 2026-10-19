"""Scratch-trained backbones for the Phase 1 comparison.

Design references and deliberate lensing adaptations: docs/architecture_sweep.md.
No pretrained parameters or external model library are required.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURES = ('resnet18', 'densenet_compact', 'densenet_g32', 'densenet_g64',
                 'convnextv2_atto', 'vit_conv', 'vit_patch')


class GaussianRegressor(nn.Module):
    """Mean/std pooling with a diagonal or Cholesky Gaussian head."""
    def __init__(self, backbone, channels, n_params=2, loss='gauss'):
        super().__init__()
        if loss not in ('gauss', 'gauss_full'): raise ValueError('Require a Gaussian likelihood')
        self.backbone = backbone
        self.n_params = n_params
        self.loss = loss
        outputs = 2 * n_params if loss == 'gauss' else n_params + n_params * (n_params + 1) // 2
        self.head = nn.Sequential(nn.Linear(2 * channels, 512), nn.SiLU(), nn.Dropout(0.1),
                                  nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, outputs))

    def forward(self, x):
        features, valid = self.backbone(x)
        # FP32 moment reduction avoids cancellation under BF16 autocast.
        features = features.float().flatten(2)
        if valid is None:
            mean, std = features.mean(-1), features.std(-1)
        else:
            weights = valid.flatten(1).float().unsqueeze(1)
            count = weights.sum(-1).clamp_min(1)
            mean = (features * weights).sum(-1) / count
            var = ((features - mean.unsqueeze(-1)).square() * weights).sum(-1)
            std = torch.sqrt((var / (count - 1).clamp_min(1)).clamp_min(1e-12))
        output = self.head(torch.cat((mean, std), dim=1)).float()
        if self.loss == 'gauss_full':
            indices = torch.tril_indices(self.n_params, self.n_params, device=output.device)
            chol = output.new_zeros(len(output), self.n_params, self.n_params)
            chol[:, indices[0], indices[1]] = output[:, self.n_params:]
            diagonal = torch.diagonal(chol, dim1=-2, dim2=-1)
            chol = chol - torch.diag_embed(diagonal) + torch.diag_embed(diagonal.clamp(-7, 5).exp())
            means = output[:, :self.n_params]
            return dict(summary=means, logits=output.new_zeros(len(output), 1),
                        mix_means=means[:, None], chol=chol[:, None])
        return output[:, :self.n_params], output[:, self.n_params:].clamp(-7, 5).exp()


class DenseLayer(nn.Module):
    def __init__(self, channels, growth=16):
        super().__init__()
        self.update = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(),
                                    nn.Conv2d(channels, 4 * growth, 1, bias=False),
                                    nn.BatchNorm2d(4 * growth), nn.ReLU(),
                                    nn.Conv2d(4 * growth, growth, 3, padding=1, bias=False))

    def forward(self, x):
        return torch.cat((x, self.update(x)), dim=1)


class CompactDenseNet(nn.Module):
    def __init__(self, growth=16):
        super().__init__()
        channels = 2 * growth
        layers = [nn.Conv2d(2, channels, 5, stride=2, padding=2, bias=False),
                  nn.BatchNorm2d(channels), nn.ReLU(), nn.AvgPool2d(2)]
        for stage, count in enumerate((6, 8)):
            for _ in range(count):
                layers.append(DenseLayer(channels, growth)); channels += growth
            if stage == 0:
                layers.extend((nn.BatchNorm2d(channels), nn.ReLU(),
                               nn.Conv2d(channels, channels // 2, 1, bias=False), nn.AvgPool2d(2)))
                channels //= 2
        layers.extend((nn.BatchNorm2d(channels), nn.ReLU()))
        self.features = nn.Sequential(*layers)
        self.channels = channels

    def forward(self, x):
        return self.features(x), None


class SpatialLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GlobalResponseNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        response = torch.linalg.vector_norm(x.float(), dim=(1, 2), keepdim=True)
        relative = response / (response.mean(-1, keepdim=True) + 1e-6)
        return x + self.scale * x * relative.to(x.dtype) + self.bias


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.channel = nn.Sequential(nn.LayerNorm(channels, eps=1e-6),
                                     nn.Linear(channels, 4 * channels), nn.GELU(),
                                     GlobalResponseNorm(4 * channels), nn.Linear(4 * channels, channels))

    def forward(self, x):
        update = self.channel(self.spatial(x).permute(0, 2, 3, 1))
        return x + update.permute(0, 3, 1, 2)


class ConvNeXtAtto(nn.Module):
    def __init__(self):
        super().__init__()
        widths, depths = (40, 80, 160, 320), (2, 2, 6, 2)
        self.stem = nn.Sequential(nn.Conv2d(2, widths[0], 4, stride=4), SpatialLayerNorm(widths[0]))
        self.down = nn.ModuleList([nn.Sequential(SpatialLayerNorm(a), nn.Conv2d(a, b, 2, stride=2))
                                   for a, b in zip(widths, widths[1:])])
        self.stages = nn.ModuleList([nn.Sequential(*[ConvNeXtBlock(w) for _ in range(d)])
                                     for w, d in zip(widths, depths)])
        self.final_norm = SpatialLayerNorm(widths[-1])
        self.channels = widths[-1]
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None: nn.init.zeros_(layer.bias)

    def forward(self, x):
        # Preserve partial boundary cells instead of dropping the last row/column.
        x = F.pad(x, (0, (-x.shape[-1]) % 4, 0, (-x.shape[-2]) % 4))
        x = self.stages[0](self.stem(x))
        for down, stage in zip(self.down, self.stages[1:]):
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2))
            x = stage(down(x))
        return self.final_norm(x), None


def position_encoding(height, width, channels, device):
    """Fixed 2-D sine/cosine positions on the native rectangular token grid."""
    frequency = torch.exp(-math.log(10000) * torch.arange(channels // 4, device=device) / (channels // 4))
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    y, x = y.flatten()[:, None] * frequency, x.flatten()[:, None] * frequency
    return torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), dim=-1)


class AttentionBlock(nn.Module):
    def __init__(self, width=192, heads=3):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.projection = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, valid):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :], dropout_p=0.)
        x = x + self.projection(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class SmallVisionTransformer(nn.Module):
    def __init__(self, convolutional_stem=True, width=192, depth=8):
        super().__init__()
        self.convolutional_stem = convolutional_stem
        self.channels = width
        if convolutional_stem:
            layers, cin = [], 2
            for cout in (24, 48, 96, width):
                layers.extend((nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                               nn.BatchNorm2d(cout), nn.GELU()))
                cin = cout
            self.stem = nn.Sequential(*layers)
        else:
            self.stem = nn.Conv2d(2, width, 16, stride=16)
        self.blocks = nn.ModuleList([AttentionBlock(width) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        x = F.pad(x, (0, (-x.shape[-1]) % 16, 0, (-x.shape[-2]) % 16))
        mask = x[:, 1:2] > 0.5
        if self.convolutional_stem:
            # Match the stem receptive field, including observations near token boundaries.
            valid = mask.float()
            for _ in range(4): valid = F.max_pool2d(valid, 3, stride=2, padding=1)
        else:
            valid = F.max_pool2d(mask.float(), 16, stride=16)
        valid = valid[:, 0].bool()
        if not valid.flatten(1).any(-1).all():
            raise ValueError('Every map must contain observed pixels')
        feature = self.stem(x)
        height, width = feature.shape[-2:]
        tokens = feature.flatten(2).transpose(1, 2)
        tokens = tokens + position_encoding(height, width, self.channels, x.device).to(tokens.dtype)
        for block in self.blocks: tokens = block(tokens, valid.flatten(1))
        feature = self.norm(tokens).transpose(1, 2).reshape(len(x), self.channels, height, width)
        return feature, valid


def build_alternative(name, n_params=2, loss='gauss'):
    if name == 'densenet_compact': backbone = CompactDenseNet()
    elif name == 'densenet_g32': backbone = CompactDenseNet(growth=32)
    elif name == 'densenet_g64': backbone = CompactDenseNet(growth=64)
    elif name == 'convnextv2_atto': backbone = ConvNeXtAtto()
    elif name in ('vit_conv', 'vit_patch'): backbone = SmallVisionTransformer(name == 'vit_conv')
    else: raise ValueError(f'Unknown alternative architecture: {name}')
    return GaussianRegressor(backbone, backbone.channels, n_params, loss=loss)
