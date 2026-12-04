"""SteeringNoiseWrapper：在 DSRL 的噪声输入处挂载 residual steering，替换 DPPOBasePolicyWrapper。

接口契约（与 utils.DPPOBasePolicyWrapper 一致，DSRL.predict_diffused 直接调用）：
    __call__(obs: torch.Tensor (B,23), initial_noise: torch.Tensor (B,4,7),
             return_numpy: bool) -> diffused actions (B,4,7)

关键保证：
- 只把 Δ 加到 DDIM 初始噪声上（noise space steering），扩散采样器输出即执行动作，
  不修改动作本身、不读力做触发——不是 action filter；
- 构造时冻结 base_policy（预训练 DiffusionEval）全部参数，禁止 fine-tune；
- 记录最后一次调用的 base noise / Δ，供训练闭环取配对数据。
"""
import torch


class SteeringNoiseWrapper:
    def __init__(self, base_policy_wrapper, steering, act_steps=4, action_dim=7):
        self.base_policy = base_policy_wrapper.base_policy   # DiffusionEval
        self.steering = steering
        self.act_steps = int(act_steps)
        self.action_dim = int(action_dim)
        self.noise_dim = self.act_steps * self.action_dim
        # 冻结扩散策略全部参数（禁止 fine-tune）
        for p in self.base_policy.parameters():
            p.requires_grad_(False)
        self.base_policy.eval()
        # 最近一次调用缓存（B=1 eval 场景）
        self.last_obs = None
        self.last_base_noise = None
        self.last_delta = None

    def steered_noise(self, obs, initial_noise):
        """返回 base_noise + trust-region 投影后的 Δ（训练侧可微路径）。"""
        B = initial_noise.shape[0]
        delta = self.steering(obs)                            # (B, noise_dim)
        delta = delta.reshape(B, self.act_steps, self.action_dim)
        return initial_noise + delta, delta

    def __call__(self, obs, initial_noise, return_numpy=True):
        with torch.no_grad():
            noise, delta = self.steered_noise(obs, initial_noise)
            cond = {"state": obs, "noise_action": noise}
            samples = self.base_policy(cond=cond, deterministic=True)
            out = samples.trajectories.detach()
            # 缓存供训练闭环使用（detach）
            self.last_obs = obs.detach()
            self.last_base_noise = initial_noise.detach()
            self.last_delta = delta.detach()
        if return_numpy:
            return out.cpu().numpy()
        return out
