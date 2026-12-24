---
title: 主张与证据链
description: 每条主张附证据指针（run / figure / 数据版本），用于论文写作的证据门控。
---

# 主张与证据链

> 本文件由 `src/reslab/claims.py` 生成。每条主张必须能回溯到具体的 run、图与数据版本。
> 证据强度等级决定措辞上限：**用词的强弱跟着证据的强弱走**。

## 证据强度等级

| 等级 | 含义 | 允许措辞上限 |
|---|---|---|
| `L0_qualitative` | 仅定性观察，不可量化 | suggests |
| `L1_single_run` | 单次实验，无重复 | indicates |
| `L2_cv` | 交叉验证，报告均值±标准差 | demonstrates |
| `L3_cv_ablation` | 交叉验证 + 消融，成分贡献已验证 | establishes |
| `L4_multi_dataset` | 多数据集/多来源交叉印证 | strongly establishes |

## 主张清单

### C1

**主张**：在 5 折分层交叉验证下，logistic 取得最优 ROC-AUC（0.9953），优于其余 5 个候选模型。

- 证据等级：`L2_cv`（措辞上限：demonstrates）
- 量化证据：`roc_auc`=0.9953，`f1`=0.9794
- 实验引用：`f7a8757583574a788cbc00368ca7ed3b`
- 图引用：`C:\工作目录\Trae\research-platform\reports\paper_figures\fig01_model_comparison.png`
- 数据版本：raw=`f7d10f2039fb26a1752a3314bb89b345.dir`，interim=`1f1bef851a23029b9edea5bd76d98c2e.dir`，processed=`51ad645a336065aa263808a09cd0d0f0.dir`

### C2

**主张**：移除 scaler 组件后 ROC-AUC 下降 0.0050（0.9910 vs 0.9960），表明该组件对模型性能有实质影响。

- 证据等级：`L3_cv_ablation`（措辞上限：establishes）
- 量化证据：`roc_auc_full`=0.9960，`roc_auc_ablated`=0.9910，`delta_roc_auc`=-0.0050
- 实验引用：`f7a8757583574a788cbc00368ca7ed3b`
- 图引用：`C:\工作目录\Trae\research-platform\reports\paper_figures\fig02_ablation.png`
- 数据版本：raw=`f7d10f2039fb26a1752a3314bb89b345.dir`，interim=`1f1bef851a23029b9edea5bd76d98c2e.dir`，processed=`51ad645a336065aa263808a09cd0d0f0.dir`

### C3

**主张**：基线管线在固定随机种子下达到 accuracy=0.9825、F1=0.9861、ROC-AUC=0.9954，结果可跨机器复现。

- 证据等级：`L1_single_run`（措辞上限：indicates）
- 量化证据：`accuracy`=0.9825，`f1`=0.9861，`roc_auc`=0.9954
- 实验引用：`0bae5e1c33854b529179c5a55d80f784`
- 图引用：`C:\工作目录\Trae\research-platform\reports\figures\confusion_matrix.png`
- 数据版本：raw=`f7d10f2039fb26a1752a3314bb89b345.dir`，interim=`1f1bef851a23029b9edea5bd76d98c2e.dir`，processed=`51ad645a336065aa263808a09cd0d0f0.dir`
