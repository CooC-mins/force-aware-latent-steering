"""constraint-aware latent steering（M0 最小实现）。

设计红线：
- 只修改 DDIM 初始噪声（noise space steering），绝不修改执行动作或 env.step 语义（非 action filter）；
- 冻结预训练扩散策略全部参数（禁止 fine-tune）；SAC actor/critics 同样冻结；
- 安全指标沿用 obj×peg 口径（object_env_ms_peak / object_env_fti），不回退旧 gripper/cfrc 口径。
"""
