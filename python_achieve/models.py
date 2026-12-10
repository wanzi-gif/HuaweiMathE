# -*- coding: utf-8 -*-
"""
网络结构模块（问题二 / 问题三 / 问题四共用）

包含：
  * GradientReverseLayer：梯度反转层（GRL）
  * CNNFeature：1D-CNN 特征提取器（结构见论文 4.2.4 / 图 4.15）
  * OneDCNN：源域诊断用的 1D-CNN（问题二）
  * DANN1DCNN：域对抗迁移网络（问题三）
"""
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42):
    """固定随机种子，便于复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# 梯度反转层
# ----------------------------------------------------------------------------
class GradientReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class GradientReverseLayer(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReverseFunction.apply(x, self.alpha)


# ----------------------------------------------------------------------------
# 1D-CNN 特征提取器（输入长度 15，输出 128 维）
# ----------------------------------------------------------------------------
class CNNFeature(nn.Module):
    def __init__(self, input_length: int = 15, dropout: float = 0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2, stride=1)

        with torch.no_grad():
            dummy = torch.randn(1, 1, input_length)
            dummy = self.pool(self.relu(self.conv1(dummy)))
            dummy = self.pool(self.relu(self.conv2(dummy)))
            flat = dummy.view(1, -1).size(1)

        self.fc1 = nn.Linear(flat, 128)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim() == 2:                     # (B, T) -> (B, 1, T)
            x = x.unsqueeze(1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.dropout(self.relu(self.fc1(x)))


# ----------------------------------------------------------------------------
# 源域诊断模型
# ----------------------------------------------------------------------------
class OneDCNN(nn.Module):
    def __init__(self, num_classes: int = 4, input_length: int = 15):
        super().__init__()
        self.feature_extractor = CNNFeature(input_length)
        self.label_classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        feat = self.feature_extractor(x)
        return self.label_classifier(feat)


# ----------------------------------------------------------------------------
# DANN 迁移诊断模型
# ----------------------------------------------------------------------------
class DANN1DCNN(nn.Module):
    def __init__(self, num_classes: int = 4, input_length: int = 15):
        super().__init__()
        self.feature_extractor = CNNFeature(input_length)
        self.label_classifier = nn.Linear(128, num_classes)
        self.domain_classifier = nn.Sequential(
            nn.Linear(128, 100),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(100, 2),
        )
        self.grl = GradientReverseLayer(alpha=1.0)

    def forward(self, x, alpha=None):
        feat = self.feature_extractor(x)
        class_logits = self.label_classifier(feat)
        if alpha is not None:
            self.grl.alpha = alpha
        domain_logits = self.domain_classifier(self.grl(feat))
        return class_logits, domain_logits, feat


def infinite_loader(dataloader):
    """无限循环迭代器，用于域对抗训练中每个 epoch 只取一个批次。"""
    while True:
        for data in dataloader:
            yield data
