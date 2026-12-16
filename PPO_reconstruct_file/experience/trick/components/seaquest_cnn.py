"""Seaquest 的图像编码器。Actor 和 Critic 各自创建一份，沿用 P4 的独立 MLP 头。"""
import torch
from torch import nn

from PPO2_utils import mlp


class SeaquestCNN(nn.Module):
    def __init__(self, config, output_dim: int):
        super().__init__()
        if (config['id'] != 'ALE/Seaquest-v5' or not config['discrete']
                or config.get('seaquest_frame_size') != 84 or config['s_dim'] != 4 * 84 * 84):
            raise ValueError('SeaquestCNN requires discrete ALE/Seaquest-v5 with 4 × 84 × 84 frames')

        # 保留 Atari 常用的三层卷积步幅，通道数减半以便单线程训练。空间边长 84 → 20 → 9 → 7。
        ppo = config['PPO']
        activation = getattr(nn, ppo['activation'])
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=8, stride=4), activation(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2), activation(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1), activation(),
            nn.Flatten(),
        ).to(memory_format=torch.channels_last)
        self.backbone = mlp(32 * 7 * 7, [ppo['policy_mlp_dim']] * 2, output_dim,
                            act=activation(), dropout=ppo['dropout'], layernorm=ppo['layernorm'])

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # benchmark_envs 已经除以 255 并按帧展平。时间截断的单条末状态没有 batch 维。
        frames = state.reshape(-1, 4, 84, 84)
        output = self.backbone(self.encoder(frames))
        return output.squeeze(0) if state.ndim == 1 else output
