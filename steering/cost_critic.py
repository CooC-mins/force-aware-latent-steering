"""Cost critic 与 adaptive Lagrangian multiplier（M0）。

- CostCritic C(obs, noise)：噪声空间的成本函数近似器（双 Q 不需要，单回归头即可；
  监督信号 = rollout 期间 ForceReader 实测的 per-chunk obj×peg 力成本标签）。
- AdaptiveLagrangian：对偶上升 λ ← max(0, λ + lr·(实测成本均值 − target))，
  用于把「冻结安全指标的成本约束」转成 steering 损失里的权重。
"""
import torch
import torch.nn as nn


class CostCritic(nn.Module):
    """C(obs(23), noise(28)) -> 预测的 per-chunk 成本标量。"""

    def __init__(self, obs_dim=23, noise_dim=28, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + noise_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs, noise):
        x = torch.cat([obs, noise.reshape(noise.shape[0], -1)], dim=-1)
        return self.net(x).squeeze(-1)


class AdaptiveLagrangian:
    """自适应拉格朗日乘子（对偶上升）。记录 λ 历史供日志。"""

    def __init__(self, init=1.0, lr=0.01, target=5.0, min_value=0.0):
        self.value = float(init)
        self.lr = float(lr)
        self.target = float(target)
        self.min_value = float(min_value)
        self.history = [self.value]

    def update(self, realized_cost_mean):
        self.value = max(self.min_value, self.value + self.lr * (float(realized_cost_mean) - self.target))
        self.history.append(self.value)
        return self.value
