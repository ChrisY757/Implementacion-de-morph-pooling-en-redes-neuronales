import torch
import torch.nn as nn
from morph_pool_layer import (
    AdaptiveMorphPooling2d,
    SoftPool2d,
    MaxBlurPool2d,
    MixedPool2d,
    GatedPool2d,
    TreePool2d,
    DetailPreservingPool2d,
    StochasticPool2d,
)
import torchvision.models as models


def _make_pool_layer(
    pool_type='max',
    use_morph=False,
    metric='SMO',
    stat_window=None,
    partition='W0',
    blur_size=3,
    in_channels=3,
    lexicographical=False,
):
    if use_morph:
        return AdaptiveMorphPooling2d(
            2, 2, metric=metric, stat_window=stat_window,
            partition=partition, lexicographical=lexicographical,
        )
    if pool_type == 'soft':
        return SoftPool2d(2, 2)
    if pool_type == 'maxblur':
        return MaxBlurPool2d(2, 2, filt_size=blur_size)
    if pool_type == 'mixed':
        return MixedPool2d(2, 2)
    if pool_type == 'gated':
        return GatedPool2d(2, 2)
    if pool_type == 'tree2':
        return TreePool2d(2, 2, levels=2)
    if pool_type == 'tree3':
        return TreePool2d(2, 2, levels=3)
    if pool_type in ('dpp_sym', 'dpp'):
        return DetailPreservingPool2d(2, 2, in_channels=in_channels, variant='sym')
    if pool_type == 'dpp_asym':
        return DetailPreservingPool2d(2, 2, in_channels=in_channels, variant='asym')
    if pool_type == 'stochastic':
        return StochasticPool2d(2, 2)
    if pool_type == 'morph':
        return AdaptiveMorphPooling2d(
            2, 2, metric=metric, stat_window=stat_window,
            partition=partition, lexicographical=lexicographical,
        )
    if pool_type == 'avg':
        return nn.AvgPool2d(2, 2)
    return nn.MaxPool2d(2, 2)


class CNNClassifier(nn.Module):
    def __init__(
        self,
        use_morph_pool=False,
        metric='SMO',
        stat_window=None,
        pool_type='max',
        partition='W0',
        blur_size=3,
        pool_scope='first',
        lexicographical=False,
    ):
        super().__init__()
        self.use_morph_pool = use_morph_pool
        self.pool_scope = pool_scope

        # Instanciar capas convolucionales y lineales ANTES de los operadores de pooling
        # para garantizar exactamente los mismos pesos iniciales entre Baseline y MorphPool
        # incluso cuando el pooling consume RNG (Gated, Tree, DPP).
        conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        bn1 = nn.BatchNorm2d(32)
        conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        bn2 = nn.BatchNorm2d(64)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        self.pool = _make_pool_layer(
            pool_type=pool_type, use_morph=use_morph_pool, metric=metric,
            stat_window=stat_window, partition=partition, blur_size=blur_size,
            in_channels=3, lexicographical=lexicographical,
        )
        self.morph_pool = self.pool
        self.max_pool_rgb = self.pool

        if pool_scope == 'all':
            pool_int_1 = _make_pool_layer(
                pool_type=pool_type, use_morph=use_morph_pool, metric=metric,
                stat_window=stat_window, partition=partition, blur_size=blur_size,
                in_channels=32, lexicographical=lexicographical,
            )
            pool_int_2 = _make_pool_layer(
                pool_type=pool_type, use_morph=use_morph_pool, metric=metric,
                stat_window=stat_window, partition=partition, blur_size=blur_size,
                in_channels=64, lexicographical=lexicographical,
            )
        elif pool_scope == 'hybrid':
            pool_int_1 = _make_pool_layer(
                pool_type=pool_type, use_morph=False, metric=metric,
                stat_window=stat_window, partition=partition, blur_size=blur_size,
                in_channels=32,
            )
            pool_int_2 = _make_pool_layer(
                pool_type=pool_type, use_morph=False, metric=metric,
                stat_window=stat_window, partition=partition, blur_size=blur_size,
                in_channels=64,
            )
        else:
            pool_int_1 = nn.MaxPool2d(2, 2)
            pool_int_2 = nn.MaxPool2d(2, 2)

        self._pool_layers = [self.pool, pool_int_1, pool_int_2]

        self.features = nn.Sequential(
            conv1, bn1, nn.ReLU(), pool_int_1,
            conv2, bn2, nn.ReLU(), pool_int_2,
        )

    def pooling_parameters(self):
        params = []
        for layer in self._pool_layers:
            for p in layer.parameters():
                if p.requires_grad:
                    params.append(p)
        return params

    def forward(self, x):
        x = self.pool(x)
        x = self.features(x)
        return self.classifier(x)


class PretrainedWithPool(nn.Module):
    def __init__(
        self,
        backbone_name='resnet18',
        use_morph=False,
        metric='SMO',
        stat_window=None,
        pool_type='max',
        partition='W0',
        blur_size=3,
        lexicographical=False,
    ):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == 'vgg16':
            bb = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            for p in bb.parameters(): p.requires_grad = False
            for i in range(17, len(bb.features)):
                for p in bb.features[i].parameters(): p.requires_grad = True
            self.frozen_features = bb.features[:17].eval()
            self.trainable_features = bb.features[17:]
            self.features = bb.features
            self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
            self.classifier = nn.Sequential(nn.Linear(512*7*7, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1))
        elif backbone_name == 'resnet18':
            bb = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            for p in bb.parameters(): p.requires_grad = False
            for p in bb.layer3.parameters(): p.requires_grad = True
            for p in bb.layer4.parameters(): p.requires_grad = True
            self.frozen_features = nn.Sequential(
                bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2
            ).eval()
            self.trainable_features = nn.Sequential(bb.layer3, bb.layer4)
            self.features = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool,
                                          bb.layer1, bb.layer2, bb.layer3, bb.layer4)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Linear(512, 1)

        # Instanciar self.pool DESPUÉS del clasificador para preservar idéntica inicialización RNG
        self.pool = _make_pool_layer(
            pool_type=pool_type, use_morph=use_morph, metric=metric,
            stat_window=stat_window, partition=partition, blur_size=blur_size,
            in_channels=3, lexicographical=lexicographical,
        )

    def pooling_parameters(self):
        return [p for p in self.pool.parameters() if p.requires_grad]

    def train(self, mode=True):
        super().train(mode)
        self.frozen_features.eval()
        return self

    @torch.inference_mode()
    def extract_frozen(self, x):
        return self.frozen_features(self.pool(x))

    def forward_trainable(self, z):
        return self.classifier(torch.flatten(self.avgpool(self.trainable_features(z)), 1))

    def forward(self, x):
        if any(p.requires_grad for p in self.pool.parameters()):
            z = self.frozen_features(self.pool(x))
        else:
            with torch.no_grad():
                z = self.frozen_features(self.pool(x))
        return self.forward_trainable(z)