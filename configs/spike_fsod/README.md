# Spike FSOD Configs

本目录用于存放你们自己的 SNN few-shot detection 方法配置。

## Expected Role

- 指向 `third_party/SpikeYOLO` 的 few-shot head skeleton
- 记录 temporal loss、support/query 构造、few-shot stage 开关
- 不把实验约定硬编码在第三方仓原始 `train.py` 里
