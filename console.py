"""ResLab 交互式操作台（Streamlit Web 控制台）。

把科研全流程的 11 个阶段做成可点击、可选参数的操作界面：
每个阶段一张卡片 + 「运行」按钮 + 结果内联展示。

用法：
    uv run streamlit run console.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import streamlit as st
from hydra import compose, initialize

from reslab.paths import (
    CLAIMS,
    CONFIGS,
    DATA_PROCESSED,
    FIGURES,
    MODELS,
    PAPER_FIGURES,
    REPORTS,
    ROOT,
)
from reslab.model import available_models

st.set_page_config(page_title="ResLab 科研操作台", page_icon="🧪", layout="wide")

DATASET = "breast_cancer"
TARGET = "target"


# ---------------------------------------------------------------- 配置构建
def _compose(config_name: str, model: str | None = None):
    overrides = [f"model={model}"] if model else []
    with initialize(version_base=None, config_path=str(CONFIGS)):
        return compose(config_name=config_name, overrides=overrides)


def _baseline_cfg(model: str, seed: int, test_size: float):
    cfg = _compose("config", model=model)
    cfg.seed = int(seed)
    cfg.dataset.split.test_size = float(test_size)
    return cfg


def _experiment_cfg(seed: int, n_splits: int, n_trials: int, tune_model: str):
    cfg = _compose("experiment")
    cfg.seed = int(seed)
    cfg.cv.n_splits = int(n_splits)
    cfg.tuning.n_trials = int(n_trials)
    cfg.tuning.model = tune_model
    return cfg


def _deploy_cfg(model: str, seed: int, test_size: float):
    cfg = _compose("deploy", model=model)
    cfg.seed = int(seed)
    cfg.dataset.split.test_size = float(test_size)
    return cfg


# ---------------------------------------------------------------- 展示辅助
def _show_image(path, caption: str = "", width=None):
    p = Path(path)
    if p.exists():
        st.image(str(p), caption=caption, width=width)
    else:
        st.info(f"图尚未生成：{p.name}")


def _show_metrics(metrics: Dict[str, float]):
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        col.metric(k, f"{v:.4f}")


def _require_data():
    """确保 processed 数据存在，否则抛错提示先运行采集/处理。"""
    p = DATA_PROCESSED / DATASET / "breast_cancer.parquet"
    if not p.exists():
        raise FileNotFoundError("processed 数据不存在，请先运行「阶段 1 采集」和「阶段 2 处理」。")
    return p


# ---------------------------------------------------------------- 各阶段
def stage_0_idea():
    st.header("阶段 0 · 选题与立项")
    st.caption("把模糊想法打磨成有贡献、可判别的研究问题。")
    idea = st.text_area(
        "研究想法 / 选题",
        value=st.session_state.get("idea", ""),
        height=160,
        placeholder="例如：乳腺癌数据上，哪些特征对恶性预测最有判别力？能否用更少的特征达到同等精度？",
    )
    st.session_state["idea"] = idea
    c1, c2 = st.columns([1, 2])
    if c1.button("💾 保存选题到 docs/idea.md"):
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs" / "idea.md").write_text(idea, encoding="utf-8")
        st.success("已保存到 docs/idea.md")
    c2.info("💡 后续可接入 supervisor-skills 的 idea-evaluator，对选题做 5 维框架（更高/更快/更强/更省/更广）评估打分。")


def stage_1_ingest():
    st.header("阶段 1 · 数据采集")
    st.caption("把数据源落到 data/raw/，幂等、可重跑、可溯源。")
    if st.button("▶ 运行数据采集", type="primary"):
        with st.spinner("采集中…"):
            from reslab.ingest import ingest

            out = ingest(DATASET)
            st.session_state["ingest_path"] = str(out)
    p = st.session_state.get("ingest_path")
    if p and Path(p).exists():
        import pandas as pd

        df = pd.read_csv(p)
        st.success(f"已采集：{p}")
        st.write(f"**{len(df)} 行 × {len(df.columns)} 列**")
        st.dataframe(df.head(8), use_container_width=True)


def stage_2_process():
    st.header("阶段 2 · 数据处理")
    st.caption("raw → interim → processed，入口/出口各做一次 pandera 契约强校验。")
    if st.button("▶ 运行数据处理", type="primary"):
        try:
            with st.spinner("清洗与契约校验中…"):
                from reslab.contract import load_contract
                from reslab.process import process

                cfg = _baseline_cfg(
                    st.session_state["model"], st.session_state["seed"], st.session_state["test_size"]
                )
                contract = load_contract(cfg)
                out, meta = process(contract, DATASET, TARGET)
                st.session_state["processed_meta"] = meta
                st.session_state["processed_path"] = str(out)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    if st.session_state.get("processed_path"):
        import pandas as pd

        st.success(f"已处理：{st.session_state['processed_path']}")
        df = pd.read_parquet(st.session_state["processed_path"])
        st.dataframe(df.head(8), use_container_width=True)
        quality = REPORTS / f"quality_{DATASET}.json"
        if quality.exists():
            with st.expander("查看数据质量报告"):
                st.json(quality.read_text(encoding="utf-8"))


def stage_3_eda():
    st.header("阶段 3 · 数据分析 EDA")
    st.caption("统计画像 + 特征-目标关联 + HTML 报告。")
    if st.button("▶ 运行 EDA", type="primary"):
        try:
            with st.spinner("分析中…"):
                from reslab.analysis import run_eda

                stats = run_eda(_require_data(), DATASET, TARGET)
                st.session_state["eda_stats"] = stats
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    s = st.session_state.get("eda_stats")
    if s:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("样本数", s["n_rows"])
        c2.metric("特征数", s["n_features"])
        c3.metric("目标正类率", f"{s['target_positive_rate']:.4f}")
        c4.metric("契约版本", s.get("contract_version", "—"))
        _show_image(FIGURES / "eda_target_distribution.png", "目标变量分布")
        _show_image(FIGURES / "eda_target_correlation.png", "特征与目标相关性")
        html = REPORTS / f"eda_{DATASET}.html"
        if html.exists():
            st.caption(f"完整 HTML 报告：{html}")


def stage_4_viz():
    st.header("阶段 4 · 数据可视化")
    st.caption("相关性热图（静态 + 交互）与特征分布。")
    if st.button("▶ 生成可视化", type="primary"):
        try:
            with st.spinner("绘图…"):
                import pandas as pd

                from reslab import viz

                df = pd.read_parquet(_require_data())
                feature_cols = [c for c in df.columns if c != TARGET]
                corr = df[feature_cols].corr(numeric_only=True)
                viz.plot_correlation_heatmap(corr, FIGURES / "correlation_heatmap.png")
                viz.plot_correlation_heatmap_html(corr, FIGURES / "correlation_heatmap.html")
                viz.plot_distributions(df, feature_cols, FIGURES / "distributions.png")
                st.session_state["viz_done"] = True
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    if st.session_state.get("viz_done"):
        _show_image(FIGURES / "correlation_heatmap.png", "特征相关性矩阵（30×30）")
        _show_image(FIGURES / "distributions.png", "特征分布直方图")
        html = FIGURES / "correlation_heatmap.html"
        if html.exists():
            st.caption(f"交互式热图（Plotly）：{html}")


def stage_5_mining():
    st.header("阶段 5 · 数据挖掘")
    st.caption("KMeans 聚类 + IsolationForest 异常检测 + PCA/t-SNE 降维。")
    c1, c2 = st.columns(2)
    n_clusters = c1.number_input("聚类数 k", 2, 10, 2)
    dim = c2.selectbox("降维方法", ["pca", "tsne"])
    if st.button("▶ 运行数据挖掘", type="primary"):
        try:
            with st.spinner("挖掘中…"):
                import pandas as pd

                from reslab import mining, viz

                df = pd.read_parquet(_require_data())
                X = df.drop(columns=[TARGET])
                labels, sil = mining.cluster_analysis(X, n_clusters=int(n_clusters), seed=st.session_state["seed"])
                emb = mining.reduce_dimensions(X, method=dim, seed=st.session_state["seed"])
                viz.plot_embedding(emb, df[TARGET].values, labels, FIGURES / "embedding.png", dim)
                anom, _ = mining.detect_anomalies(X, contamination=0.05, seed=st.session_state["seed"])
                st.session_state["mining"] = {
                    "silhouette": float(sil),
                    "n_anomalies": int((anom == -1).sum()),
                    "n_rows": int(len(df)),
                }
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    m = st.session_state.get("mining")
    if m:
        c1, c2, c3 = st.columns(3)
        c1.metric("轮廓系数", f"{m['silhouette']:.4f}")
        c2.metric("异常样本", f"{m['n_anomalies']} / {m['n_rows']}")
        c3.metric("降维方法", dim.upper())
        _show_image(FIGURES / "embedding.png", "降维散点（左：真实类别，右：聚类）")


def stage_6_features():
    st.header("阶段 6 · 特征建模")
    st.caption("特征管道与模型序列化一体，训练/推理同构，杜绝线上线下漂移。")
    if st.button("▶ 查看特征管道", type="primary"):
        try:
            import pandas as pd

            from reslab.features import build_feature_pipeline

            df = pd.read_parquet(_require_data())
            feature_cols = [c for c in df.columns if c != TARGET]
            pipe = build_feature_pipeline(feature_cols)
            st.session_state["feat_pipe"] = str(pipe)
            st.session_state["feat_cols"] = feature_cols
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    if st.session_state.get("feat_pipe"):
        st.code(st.session_state["feat_pipe"], language="text")
        st.write(f"**{len(st.session_state['feat_cols'])} 个数值特征**，标准化后进入模型。")


def stage_7_model():
    st.header("阶段 7 · 建模（基线）")
    st.caption("单模型、固定切分的可复现锚点实验，写入 MLflow。")
    if st.button("▶ 训练基线模型", type="primary"):
        try:
            with st.spinner("训练中…"):
                from reslab.run import run_experiment

                cfg = _baseline_cfg(
                    st.session_state["model"], st.session_state["seed"], st.session_state["test_size"]
                )
                result = run_experiment(cfg)
                st.session_state["baseline"] = result
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    b = st.session_state.get("baseline")
    if b:
        _show_metrics({k: b[k] for k in ("accuracy", "f1", "roc_auc")})
        st.caption(f"模型 {b['model']} · run {b['run_id']}")
        _show_image(FIGURES / "confusion_matrix.png", "混淆矩阵")


def stage_8_experiment():
    st.header("阶段 8 · 实验结果（方法学）")
    st.caption("交叉验证 → Optuna 超参搜索 → 消融 → 多模型对比。")
    c1, c2, c3 = st.columns(3)
    n_splits = c1.number_input("CV 折数", 3, 10, 5)
    n_trials = c2.number_input("Optuna trial 数", 5, 100, 20)
    tune_model = c3.selectbox("调优模型", available_models())
    if st.button("▶ 运行方法学实验", type="primary"):
        try:
            with st.spinner("交叉验证 + 超参搜索 + 消融中（约 1–3 分钟）…"):
                from reslab.experiment_runner import run_methodology_experiment

                cfg = _experiment_cfg(
                    st.session_state["seed"], int(n_splits), int(n_trials), tune_model
                )
                summary = run_methodology_experiment(cfg)
                st.session_state["methodology"] = summary
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    s = st.session_state.get("methodology")
    if s:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最优模型", s["best_model"])
        c2.metric("最优 CV ROC-AUC", f"{s['best_cv_roc_auc']:.4f}")
        c3.metric("调优 CV ROC-AUC", f"{s['tuned_cv_roc_auc']:.4f}")
        c4.metric("候选模型数", s["n_candidates"])
        st.subheader("多模型对比（5 折 CV）")
        st.dataframe(s["comparison"], use_container_width=True)
        st.subheader("消融实验")
        st.dataframe(s["ablation"], use_container_width=True)
        with st.expander("最优超参"):
            st.json(s["tuned_best_params"])
        _show_image(PAPER_FIGURES / "fig01_model_comparison.png", "多模型 CV 对比")
        _show_image(PAPER_FIGURES / "fig02_ablation.png", "消融实验")


def stage_9_deploy():
    st.header("阶段 9 · 模型部署")
    st.caption("ONNX 导出 → 数值一致性校验 → MLflow Registry 注册。")
    if st.button("▶ 部署模型", type="primary"):
        try:
            with st.spinner("导出 ONNX 并校验一致性…"):
                from reslab.deploy_runner import run_deploy

                cfg = _deploy_cfg(
                    st.session_state["model"], st.session_state["seed"], st.session_state["test_size"]
                )
                manifest = run_deploy(cfg)
                st.session_state["deploy"] = manifest
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    m = st.session_state.get("deploy")
    if m:
        c1, c2, c3 = st.columns(3)
        c1.metric("模型", f"{m['model_name']} v{m['version']}")
        c2.metric("ONNX 最大误差", f"{m['consistency']['onnx_max_abs_diff']:.2e}")
        c3.metric("预测一致率", f"{m['consistency']['onnx_prediction_agreement']:.4f}")
        st.caption(f"run {m['run_id']} · {m['n_features']} 个特征")
        st.info("部署完成后可用 `uv run uvicorn serve.app:app --port 8000` 启动推理服务（/health、/predict）。")


def stage_10_claims():
    st.header("阶段 10 · 论文写作（主张-证据链）")
    st.caption("把实验结果收敛成可审阅、可门控校验的主张-证据链。")
    if st.button("▶ 生成主张-证据链", type="primary"):
        try:
            with st.spinner("生成中…"):
                from reslab.claims_runner import build_claims_report

                result = build_claims_report()
                st.session_state["claims"] = result
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    c = st.session_state.get("claims")
    if c:
        if c["gate_problems"]:
            st.warning(f"门控校验发现问题：{c['gate_problems']}")
        else:
            st.success(f"✅ 门控校验通过 · {c['n_claims']} 条主张，证据指针完整")
        if CLAIMS.exists():
            st.markdown(CLAIMS.read_text(encoding="utf-8"))


STAGES = [
    ("0 选题与立项", stage_0_idea),
    ("1 数据采集", stage_1_ingest),
    ("2 数据处理", stage_2_process),
    ("3 数据分析 EDA", stage_3_eda),
    ("4 数据可视化", stage_4_viz),
    ("5 数据挖掘", stage_5_mining),
    ("6 特征建模", stage_6_features),
    ("7 建模（基线）", stage_7_model),
    ("8 实验结果（方法学）", stage_8_experiment),
    ("9 模型部署", stage_9_deploy),
    ("10 论文（主张-证据）", stage_10_claims),
]


def _run_all():
    """一键按依赖顺序跑通主链：采集→处理→建模→方法学→部署→主张。"""
    from reslab.run import run_experiment

    steps = [
        ("1 采集", lambda: __import__("reslab.ingest", fromlist=["ingest"]).ingest(DATASET)),
        ("2 处理", lambda: __import__("reslab.process", fromlist=["process"]).process(
            __import__("reslab.contract", fromlist=["load_contract"]).load_contract(
                _baseline_cfg(st.session_state["model"], st.session_state["seed"], st.session_state["test_size"])
            ),
            DATASET, TARGET,
        )),
        ("7 建模基线", lambda: run_experiment(
            _baseline_cfg(st.session_state["model"], st.session_state["seed"], st.session_state["test_size"])
        )),
        ("8 方法学", lambda: __import__("reslab.experiment_runner", fromlist=["run_methodology_experiment"])
             .run_methodology_experiment(_experiment_cfg(st.session_state["seed"], 5, 20, "logistic"))),
        ("9 部署", lambda: __import__("reslab.deploy_runner", fromlist=["run_deploy"])
             .run_deploy(_deploy_cfg(st.session_state["model"], st.session_state["seed"], st.session_state["test_size"]))),
        ("10 主张", lambda: __import__("reslab.claims_runner", fromlist=["build_claims_report"])
             .build_claims_report()),
    ]
    for label, fn in steps:
        st.write(f"⏳ 运行阶段 {label}…")
        try:
            fn()
            st.write(f"✅ 阶段 {label} 完成")
        except Exception as e:  # noqa: BLE001
            st.error(f"阶段 {label} 失败：{e}")
            break


# ---------------------------------------------------------------- 侧边栏
st.sidebar.title("🧪 ResLab 科研操作台")
st.sidebar.caption("覆盖科研全流程的交互式平台")

st.session_state.setdefault("model", available_models()[0])
st.session_state.setdefault("seed", 42)
st.session_state.setdefault("test_size", 0.2)

st.sidebar.subheader("全局配置")
st.session_state["model"] = st.sidebar.selectbox("模型", available_models())
st.session_state["seed"] = st.sidebar.number_input("随机种子", value=42, step=1)
st.session_state["test_size"] = st.sidebar.slider("测试集比例", 0.1, 0.5, 0.2, 0.05)

st.sidebar.divider()
stage = st.sidebar.radio("选择阶段", [name for name, _ in STAGES])

st.sidebar.divider()
with st.sidebar.expander("🚀 一键全流程"):
    st.caption("按依赖顺序跑通：采集→处理→建模→方法学→部署→主张（约 2–5 分钟）。")
    if st.button("运行全流程"):
        _run_all()

# ---------------------------------------------------------------- 主区
st.title("ResLab 科研操作台")
st.caption("用 MLOps 纪律保证可复现，用主张-证据链保证科研判断。点击各阶段卡片独立运行。")

render = dict(STAGES)[stage]
render()
