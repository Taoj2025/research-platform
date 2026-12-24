"""项目路径常量 —— 全部以仓库根目录为锚点，避免 Hydra 改 cwd 导致相对路径失效。"""

from pathlib import Path

# src/reslab/paths.py -> parents[0]=reslab, [1]=src, [2]=项目根目录
ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_EXTERNAL = ROOT / "data" / "external"

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
PAPER_FIGURES = REPORTS / "paper_figures"  # 论文级图（编号绑定）

DOCS = ROOT / "docs"
CLAIMS = DOCS / "claims.md"

MODELS = ROOT / "models"  # 导出模型产物
ONNX = MODELS / "onnx"
SERVE = ROOT / "serve"  # 推理服务

MLRUNS = ROOT / "mlruns"
MLFLOW_DB = ROOT / "mlflow.db"  # MLflow 3.x 推荐 SQLite 后端

CONFIGS = ROOT / "configs"


def file_uri(path: Path) -> str:
    """把本地路径转成 MLflow 可识别的 file:// URI（Windows 兼容）。"""
    return "file:///" + path.resolve().as_posix()
