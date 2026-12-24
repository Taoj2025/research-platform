"""阶段 6：特征建模。

构造可序列化的特征管道。关键原则：训练与推理使用**同一条 Pipeline**，
随模型一起打包（MLflow log_model），杜绝训练/推理特征漂移（train/serve skew）。
"""

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_feature_pipeline(feature_cols: List[str]) -> Pipeline:
    """构造特征管道：对数值特征做标准化。"""
    preprocessor = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), feature_cols)],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocess", preprocessor)])
