"""阶段 1：数据采集。

把数据源落到 data/raw/，要求幂等、可重跑、可溯源。
真实项目里这里换成数据库 / API / 爬虫 / HuggingFace datasets / OpenAlex 等采集器。
"""

from pathlib import Path

from sklearn.datasets import load_breast_cancer

from .paths import DATA_RAW


def ingest(dataset_name: str = "breast_cancer") -> Path:
    """采集示例数据集并落盘为 raw CSV，返回输出路径。

    幂等：重复执行覆盖同一份快照，产出字节一致。
    """
    raw_dir = DATA_RAW / dataset_name
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 示例数据源：sklearn 内置乳腺癌数据集（无需联网，保证可复现）
    data = load_breast_cancer(as_frame=True)
    df = data.frame  # 30 个数值特征 + target(0/1)

    out_path = raw_dir / "breast_cancer.csv"
    df.to_csv(out_path, index=False)
    print(f"[ingest] 采集完成 -> {out_path} ({len(df)} 行 × {len(df.columns)} 列)")
    return out_path
