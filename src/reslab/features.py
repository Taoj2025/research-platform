"""阶段 6：特征建模。

构造可序列化的特征管道。关键原则：训练与推理使用**同一条 Pipeline**，
随模型一起打包（MLflow log_model），杜绝训练/推理特征漂移（train/serve skew）。
"""

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_feature_pipeline(feature_cols: List[str], use_column_names: bool = True) -> Pipeline:
    """构造特征管道：对数值特征做标准化。

    use_column_names=False 时改用列索引选择，等价但可被 skl2onnx 转换
    （ONNX 导出要求输入为张量，无法按 DataFrame 列名寻址）。
    """
    selector: object = feature_cols if use_column_names else list(range(len(feature_cols)))
    preprocessor = ColumnTransformer(
        transformers=[("scaler", StandardScaler(), selector)],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocess", preprocessor)])
