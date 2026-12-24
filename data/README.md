# data/ 数据目录

> 本目录下的原始/中间/处理后数据**不入 Git**，由 DVC 管理（P0 阶段先用 .gitignore 隔离，DVC 在后续步骤接入）。

```
data/
├── raw/          # 原始数据（只读快照，采集脚本产出）
├── interim/      # 中间数据
├── processed/    # 建模就绪数据
└── external/     # 第三方数据
```

- `raw/` 由 `src/reslab/ingest.py` 产出
- `processed/` 由 `src/reslab/process.py` 产出
