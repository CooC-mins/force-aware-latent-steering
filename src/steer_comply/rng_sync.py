"""EpisodeRNGSync：确保同一 (policy_seed, eval_ep_seed) 下 baseline 与任意
滤波/导纳臂在无干预发生前拥有逐位一致的初始状态与策略/DDIM 采样随机数。

RNG 分流说明（预注册附录 A2/B4 要求记录）：
- 本同步器只播种 python random / numpy / torch / torch.cuda 全局流，且在
  env.reset(seed=eval_ep_seed) 之前播种，保证 reset 内部采样也被同步；
- 力提取器诊断噪声（如使用）必须使用独立 np.random.default_rng 流，
  不得消耗全局流；
- 底层 DP 使用 DDIM eta=0（确定性去噪，无内部采样）；策略动作噪声由
  SAC actor 的 torch 全局流采样，正是本同步器要同步的对象。
"""
import random
import hashlib
import numpy as np
import torch


class EpisodeRNGSync:
    DEFAULT_SALT = "m1_phase0_v1"

    @staticmethod
    def derive_seed(policy_seed: int, eval_ep_seed: int, salt: str = DEFAULT_SALT) -> int:
        raw = f"{salt}:{policy_seed}:{eval_ep_seed}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(raw).digest()[:4], byteorder="little")

    @classmethod
    def seed_all_for_episode(cls, env, policy_seed: int, eval_ep_seed: int,
                             salt: str = DEFAULT_SALT):
        ep_rng_seed = cls.derive_seed(policy_seed, eval_ep_seed, salt)
        random.seed(ep_rng_seed)
        np.random.seed(ep_rng_seed)
        torch.manual_seed(ep_rng_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(ep_rng_seed)
        obs = env.reset(seed=eval_ep_seed)
        return obs, ep_rng_seed
