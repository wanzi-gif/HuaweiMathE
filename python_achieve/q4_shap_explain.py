# -*- coding: utf-8 -*-
"""
问题四：基于 SHAP 的迁移诊断可解释性分析（事后可解释性）

运行方式：
    python q4_shap_explain.py       # 需先运行 q3_transfer_diagnosis.py

内容（对应论文第 6 章）：
    1. 加载问题三训练好的最优 DANN-1DCNN；
    2. 用 Kernel SHAP 解释目标域各文件样本，输出：
         - 全局特征重要度（平均 |SHAP|）条形图 + CSV
         - 分组（A~P）特征重要度 CSV
         - SHAP 摘要图（beeswarm）
         - 5 个代表性样本的瀑布图
    3. 训练“无对抗”的源域 1D-CNN，比较同一批样本在迁移前后 SHAP 归因的余弦相似度，
       定量刻画知识迁移对决策依据的改变。

输出（output/q4_shap/ 下）：
    shap_global_importance.csv / shap_global_bar.png
    shap_group_importance.csv / shap_summary_beeswarm.png
    waterfall_sample_{i}.png
    shap_migration_similarity.csv / shap_migration_similarity.png
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import shap
import joblib

from sklearn.cluster import MiniBatchKMeans

import common as C
from models import DANN1DCNN, OneDCNN, set_seed, get_device

SEED = 42
DEVICE = get_device()
OUT_DIR = os.path.join(C.OUTPUT_DIR, "q4_shap")
N_EACH_GROUP = 20      # 每个目标域文件抽取的解释样本数
SHAP_NSAMPLES = 100    # Kernel SHAP 采样次数


class ClassifierWrapper(nn.Module):
    """只保留特征提取器 + 标签分类器，便于 SHAP 解释。"""

    def __init__(self, backbone):
        super().__init__()
        self.feature_extractor = backbone.feature_extractor
        self.label_classifier = backbone.label_classifier

    def forward(self, x):
        return self.label_classifier(self.feature_extractor(x))


def build_background(X_source, X_target, scaler_src, scaler_tgt,
                     n_source=300, n_target=300, k=50):
    """源域 / 目标域各随机采样、分别标准化后用 KMeans 压缩为 K 个背景中心。"""
    rng = np.random.default_rng(SEED)
    src = rng.choice(len(X_source), min(n_source, len(X_source)), replace=False)
    tgt = rng.choice(len(X_target), min(n_target, len(X_target)), replace=False)
    bg = np.vstack([scaler_src.transform(X_source[src]),
                    scaler_tgt.transform(X_target[tgt])]).astype(np.float32)
    if len(bg) <= k:
        return bg
    km = MiniBatchKMeans(n_clusters=k, random_state=SEED, n_init=10,
                         batch_size=min(2048, len(bg))).fit(bg)
    return km.cluster_centers_.astype(np.float32)


def select_explain_samples(groups, X_target, scaler_tgt, n_each=N_EACH_GROUP):
    """每个目标域文件抽样 n_each 个样本段。"""
    rng = np.random.default_rng(0)
    X_list, gid = [], []
    for g in sorted(np.unique(groups)):
        Xg = X_target[groups == g]
        k = min(n_each, len(Xg))
        sel = rng.choice(len(Xg), k, replace=False)
        X_list.append(Xg[sel])
        gid += [g] * k
    X = np.vstack(X_list)
    return scaler_tgt.transform(X).astype(np.float32), np.array(gid)


def normalize_shap_values(sv, n_samples, n_features, n_classes):
    """兼容不同 shap 版本的多分类输出形状，统一为 list[C]，每个 (N, F)。"""
    if isinstance(sv, list) and len(sv) == n_classes:
        return [np.asarray(v) for v in sv]
    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        if sv.shape == (n_samples, n_features, n_classes):
            return [sv[:, :, c] for c in range(n_classes)]
        if sv.shape == (n_classes, n_samples, n_features):
            return [sv[c] for c in range(n_classes)]
        if sv.shape == (n_samples, n_classes, n_features):
            arr = np.transpose(sv, (0, 2, 1))
            return [arr[:, :, c] for c in range(n_classes)]
    if isinstance(sv, list) and len(sv) == n_samples:
        out = [np.zeros((n_samples, n_features)) for _ in range(n_classes)]
        for i, row in enumerate(sv):
            for c in range(n_classes):
                out[c][i] = np.asarray(row)[c]
        return out
    raise ValueError(f"无法识别的 SHAP 输出形状: {type(sv)}")


def compute_shap(model, X_bg, X_exp):
    """Kernel SHAP：返回 (各样本预测类 SHAP 矩阵, 各样本预测类, 预测概率)。"""
    model.eval()

    def f(x_np):
        with torch.no_grad():
            logits = model(torch.tensor(x_np, dtype=torch.float32).to(DEVICE))
            return torch.softmax(logits, 1).cpu().numpy()

    explainer = shap.KernelExplainer(f, X_bg)
    raw = explainer.shap_values(X_exp, nsamples=SHAP_NSAMPLES)
    n, d = X_exp.shape
    proba = f(X_exp)
    n_classes = proba.shape[1]
    sv = normalize_shap_values(raw, n, d, n_classes)
    expected = explainer.expected_value
    if not isinstance(expected, (list, tuple, np.ndarray)):
        expected = [float(expected)] * n_classes
    y_pred = proba.argmax(1)
    per_sample = np.stack([sv[int(c)][i] for i, c in enumerate(y_pred)])
    return per_sample, y_pred, proba, sv, np.asarray(expected)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)

    print("=" * 70)
    print("问题四：基于 SHAP 的可解释性分析")
    print(f"使用设备: {DEVICE}")
    print("=" * 70)

    df_src = pd.read_csv(os.path.join(C.OUTPUT_DIR, "source_features_legacy.csv"))
    df_tgt = pd.read_csv(os.path.join(C.OUTPUT_DIR, "target_features_legacy.csv"))

    # 加载问题三的最优模型（特征列以模型保存的为准）
    ckpt_path = os.path.join(C.OUTPUT_DIR, "q3_dann_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError("未找到 q3_dann_best.pt，请先运行 q3_transfer_diagnosis.py")
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    feat_names = ckpt.get("feature_names", C.FEATURE_NAMES)

    X_source = df_src[feat_names].values.astype(np.float32)
    y_source = df_src["label"].map(C.LABEL_ENCODE).values.astype(np.int64)
    groups = df_tgt["group"].values
    X_target = df_tgt[feat_names].values.astype(np.float32)

    dann = DANN1DCNN(num_classes=len(C.CLASS_NAMES),
                     input_length=ckpt["input_length"]).to(DEVICE)
    dann.load_state_dict(ckpt["state_dict"])
    scaler = joblib.load(os.path.join(C.OUTPUT_DIR, "q3_scaler.joblib"))
    scaler_tgt = joblib.load(os.path.join(C.OUTPUT_DIR, "q3_target_scaler.joblib"))
    sel_idx = np.load(os.path.join(C.OUTPUT_DIR, "q3_selected_indices.npy"))

    wrapper = ClassifierWrapper(dann).to(DEVICE)
    wrapper.eval()

    print("\n[1] 构造 SHAP 背景集与解释样本 ...")
    X_bg = build_background(X_source, X_target, scaler, scaler_tgt)
    X_exp, gid = select_explain_samples(groups, X_target, scaler_tgt)
    print(f"  背景集 {X_bg.shape}，解释样本 {X_exp.shape}")

    print("[2] 计算 DANN 模型的 SHAP 值 ...")
    per_sample, y_pred, proba, sv, expected = compute_shap(wrapper, X_bg, X_exp)

    feat_names_cn = [C.FEATURE_NAMES_CN[f] for f in feat_names]

    # ---------------- 全局重要度 ----------------
    global_imp = np.mean(np.abs(per_sample), axis=0)
    df_global = pd.DataFrame({"feature": feat_names,
                              "feature_cn": feat_names_cn,
                              "mean_abs_shap": global_imp})
    df_global = df_global.sort_values("mean_abs_shap", ascending=False)
    df_global.to_csv(os.path.join(OUT_DIR, "shap_global_importance.csv"),
                     index=False, encoding="utf-8-sig")

    plt = C.setup_matplotlib()
    # SHAP 内部会把负号转成 U+2212，SimHei 缺少该字形，改用微软雅黑避免出现方框
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    fig, ax = plt.subplots(figsize=(9, 7))
    top = df_global.head(15)[::-1]
    ax.barh(top["feature_cn"], top["mean_abs_shap"], color="#3b6ea5")
    ax.set_xlabel("平均 |SHAP| 值")
    ax.set_title("全局特征重要度（平均 |SHAP|）")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "shap_global_bar.png"), dpi=300)
    plt.close(fig)
    print("  已保存: shap_global_importance.csv / shap_global_bar.png")

    # ---------------- 分组重要度 ----------------
    rows = []
    for g in sorted(np.unique(gid)):
        m = gid == g
        imp = np.mean(np.abs(per_sample[m]), axis=0)
        for f, fc, v in zip(feat_names, feat_names_cn, imp):
            rows.append({"group": g, "feature": f, "feature_cn": fc, "mean_abs_shap": v})
    df_group = pd.DataFrame(rows)
    df_group.to_csv(os.path.join(OUT_DIR, "shap_group_importance.csv"),
                    index=False, encoding="utf-8-sig")

    # 各文件的首要特征汇总
    top1 = (df_group.sort_values(["group", "mean_abs_shap"], ascending=[True, False])
            .groupby("group").head(1)[["group", "feature_cn", "mean_abs_shap"]])
    top1.to_csv(os.path.join(OUT_DIR, "shap_group_top1.csv"),
                index=False, encoding="utf-8-sig")
    print("  已保存: shap_group_importance.csv / shap_group_top1.csv")

    # ---------------- SHAP 摘要图（beeswarm） ----------------
    try:
        shap.summary_plot(per_sample, X_exp, feature_names=feat_names_cn, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 7)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "shap_summary_beeswarm.png"), dpi=300)
        plt.close(fig)
        print("  已保存: shap_summary_beeswarm.png")
    except Exception as e:
        print(f"  摘要图绘制失败（可忽略）: {e}")

    # ---------------- 单样本瀑布图（A~E 各取第一个样本） ----------------
    shown = []
    for g in sorted(np.unique(gid)):
        if len(shown) >= 5:
            break
        idx = int(np.where(gid == g)[0][0])
        c = int(y_pred[idx])
        exp = shap.Explanation(
            values=sv[c][idx],
            base_values=float(expected[c]),
            data=X_exp[idx],
            feature_names=feat_names_cn,
        )
        shap.plots.waterfall(exp, show=False)
        fig = plt.gcf()
        fig.set_size_inches(9, 6)
        fig.tight_layout()
        path = os.path.join(OUT_DIR, f"waterfall_sample_{g}_{C.LABEL_DECODE[c]}.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        shown.append(g)
        print(f"  已保存: {os.path.basename(path)}  "
              f"（预测 {C.LABEL_DECODE[c]}，置信度 {proba[idx, c]:.3f}）")

    # ---------------- 迁移相似度：DANN vs 无对抗 ----------------
    print("\n[3] 训练无对抗源域模型并比较 SHAP 归因 ...")
    scaler_src = joblib.load(os.path.join(C.OUTPUT_DIR, "q3_scaler.joblib"))
    Xs = scaler_src.transform(X_source[sel_idx]).astype(np.float32)
    ys = y_source[sel_idx]

    set_seed(SEED)
    plain = OneDCNN(num_classes=len(C.CLASS_NAMES), input_length=Xs.shape[1]).to(DEVICE)
    loader = DataLoader(TensorDataset(torch.tensor(Xs), torch.tensor(ys)),
                        batch_size=128, shuffle=True)
    opt = optim.Adam(plain.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    plain.train()
    for epoch in range(1, 51):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = criterion(plain(xb), yb)
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            print(f"    源域模型训练 {epoch}/50: loss={loss.item():.4f}")

    plain.eval()
    X_bg_plain = build_background(X_source, X_target, scaler_src, scaler_tgt)
    _, _, _, sv_plain, _ = compute_shap(plain, X_bg_plain, X_exp)

    # 对齐到同一类别：以 DANN 的预测类为参照，比较两个模型对该类输出的归因
    shap_plain_aligned = np.stack([sv_plain[int(c)][i] for i, c in enumerate(y_pred)])

    num = np.sum(per_sample * shap_plain_aligned, axis=1)
    den = np.linalg.norm(per_sample, axis=1) * np.linalg.norm(shap_plain_aligned, axis=1) + 1e-9
    cos = num / den
    df_sim = pd.DataFrame({"group": gid, "cosine_similarity": cos})
    df_sim_grp = df_sim.groupby("group")["cosine_similarity"].mean().reset_index()
    df_sim_grp.to_csv(os.path.join(OUT_DIR, "shap_migration_similarity.csv"),
                      index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(df_sim_grp["group"], df_sim_grp["cosine_similarity"], color="#c0504d")
    ax.axhline(df_sim_grp["cosine_similarity"].mean(), color="k", linestyle="--",
               label=f"平均 {df_sim_grp['cosine_similarity'].mean():.3f}")
    ax.set_xlabel("目标域文件")
    ax.set_ylabel("SHAP 余弦相似度")
    ax.set_title("迁移前后 SHAP 归因相似度（DANN vs 无对抗模型）")
    ax.set_ylim(min(0.0, df_sim_grp["cosine_similarity"].min() - 0.05), 1.05)
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "shap_migration_similarity.png"), dpi=300)
    plt.close(fig)
    print("  已保存: shap_migration_similarity.csv / shap_migration_similarity.png")

    print("\n问题四完成，结果目录：output/q4_shap/")


if __name__ == "__main__":
    main()
