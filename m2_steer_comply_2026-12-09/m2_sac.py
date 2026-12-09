#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""m2_sac.py — 紧凑 SAC（chunk 级 28D 噪声动作空间），超参继承 cfg train 段默认
（预注册 §3.5）：tau=0.005, lr=3e-4, batch=256, utd=20/env step, layer 2048×3 + LayerNorm,
discount=0.999, ent_coef=auto(target_ent=0.0), twin-Q min。无 DSRL diffusion 耦合。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp(dims, act=nn.ReLU, layernorm=True):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            if layernorm:
                layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(act())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim=28, hidden=2048, n_layers=3):
        super().__init__()
        self.net = mlp([obs_dim] + [hidden] * (n_layers - 1) + [hidden], nn.ReLU, True)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs):
        h = self.net(obs)
        return self.mu(h), torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        x = mu + eps * std
        a = torch.tanh(x)
        logp = (-0.5 * (eps ** 2) - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - torch.log(1.0 - a.pow(2).clamp(max=1 - 1e-6) + 1e-6).sum(-1)
        return a, logp, torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim=28, hidden=2048, n_layers=3):
        super().__init__()
        self.q1 = mlp([obs_dim + act_dim] + [hidden] * (n_layers - 1) + [hidden, 1], nn.ReLU, True)
        self.q2 = mlp([obs_dim + act_dim] + [hidden] * (n_layers - 1) + [hidden, 1], nn.ReLU, True)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class M2SAC:
    def __init__(self, obs_dim, act_dim=28, device="cuda:0", seed=7101,
                 lr=3e-4, tau=0.005, discount=0.999, target_ent=0.0, hidden=2048, n_layers=3):
        self.device = torch.device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.tau, self.discount = tau, discount
        self.actor = Actor(obs_dim, act_dim, hidden, n_layers).to(self.device)
        self.critic = Critic(obs_dim, act_dim, hidden, n_layers).to(self.device)
        self.critic_target = Critic(obs_dim, act_dim, hidden, n_layers).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha = torch.tensor(np.log(1.0), device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_ent = float(target_ent)
        self.n_updates = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            a, _, mu_a = self.actor.sample(obs_t)
            out = mu_a if deterministic else a
        return out.squeeze(0).cpu().numpy()

    def update(self, batch):
        obs, act, rew, nobs, done = batch
        with torch.no_grad():
            na, nlogp, _ = self.actor.sample(nobs)
            tq1, tq2 = self.critic_target(nobs, na)
            target_q = rew + (1.0 - done) * self.discount * (torch.min(tq1, tq2) - self.alpha.detach() * nlogp.unsqueeze(-1))
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        a, logp, _ = self.actor.sample(obs)
        q1a, q2a = self.critic(obs, a)
        actor_loss = (self.alpha.detach() * logp.unsqueeze(-1) - torch.min(q1a, q2a)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_ent)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * p.data)
        self.n_updates += 1
        return {"critic_loss": float(critic_loss), "actor_loss": float(actor_loss),
                "alpha": float(self.alpha), "q1_mean": float(q1.mean())}

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "alpha_opt": self.alpha_opt.state_dict(), "n_updates": self.n_updates}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_target.load_state_dict(sd["critic_target"])
        self.log_alpha.data = sd["log_alpha"].to(self.device)
        self.actor_opt.load_state_dict(sd["actor_opt"])
        self.critic_opt.load_state_dict(sd["critic_opt"])
        self.alpha_opt.load_state_dict(sd["alpha_opt"])
        self.n_updates = sd["n_updates"]


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim=28, capacity=200000, device="cuda:0", seed=7101):
        self.capacity = capacity
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.nobs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, no, d):
        i = self.ptr % self.capacity
        self.obs[i], self.act[i], self.rew[i], self.nobs[i], self.done[i] = o, a, r, no, d
        self.ptr += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch):
        idx = self.rng.integers(0, self.size, batch)
        to = lambda x: torch.as_tensor(x, device=self.device)
        return (to(self.obs[idx]), to(self.act[idx]), to(self.rew[idx]),
                to(self.nobs[idx]), to(self.done[idx]))
