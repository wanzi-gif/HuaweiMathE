# -*- coding: utf-8 -*-
"""
问题三：基于 MMD 样本筛选 + DANN-1DCNN 的迁移诊断

运行方式：
    python q3_transfer_diagnosis.py      # 需在含 PyTorch 的环境中运行

流程（对应论文第 5 章）：
    1. 读取问题一输出的源域 / 目标域 15 维特征；
    2. 用“多核（RBF + 多项式）最大均值差异 MMD”逐类别挑选与目标域最相似的源域样本，
       采样比例在 {30,50,60,70,80,90}% 中搜索；
    3. 每个比例训练一个 DANN-1DCNN（两阶段：源域预训练 + 梯度反转对抗训练），
       以目标域整体预测置信度选择最优比例；
    4. 对目标域 A~P 每个文件内的 247 个样本段做多数投票，输出故障类型与置信度；
    5. 绘制训练曲线与迁移前后 t-SNE 对比图。

输出（output/ 下）：
    q3_percentile_search.csv        各采样比例对应的置信度
    q3_group_predictions.csv        A~P 每个文件的最终诊断标签与置信度
    q3_segment_predictions.csv      目标域每个样本段的预测标签
    q3_dann_best.pt / q3_scaler.joblib / q3_target_scaler.joblib / q3_selected_indices.npy   （供问题四使用）
    q3_figs/fig_q3_training_curves.png
    q3_figs/fig_q3_tsne.png
"""
import os
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel
from sklearn.manifold import TSNE

import common as C
from models import DANN1DCNN, set_seed, get_device, infinite_loader

SEED = 42
DEVICE = get_device()
PERCENTILES = [30, 50, 60, 70, 80, 90]
FREEZE_CONV = False       # 原提交代码冻结了卷积层；此处默认全参数微调，更利于域适应


# ----------------------------------------------------------------------------
# 多核 MMD 样本选择
# ----------------------------------------------------------------------------
def multi_kernel(A, B, alpha=0.7, gamma=1.0, degree=2, coef=1.0):
    """RBF 核与多项式核的线性组合。"""
    return (alpha * rbf_kernel(A, B, gamma=gamma)
            + (1 - alpha) * polynomial_kernel(A, B, degree=degree, coef0=coef))


def kernel_self_diag(X, alpha=0.7, gamma=1.0, degree=2, coef=1.0):
    """多核矩阵的对角线（解析计算，避免构造 n×n 大矩阵）。"""
    sq = np.sum(X ** 2, axis=1)
    return alpha * np.ones(len(X)) + (1 - alpha) * np.power(gamma * sq + coef, degree)


def compute_mmd_scores(X_source, y_source, X_target, chunk=1024):
    """
    逐类别计算每个源域样本到目标域分布的局部 MMD：
        MMD_i = k(x_i,x_i) - 2·mean_j k(x_i,t_j) + mean(diag(K_tt))
    返回 {类别: 按 MMD 升序排列的原始索引数组}。
    """
    scaler = StandardScaler().fit(X_target)
    Xt = scaler.transform(X_target).astype(np.float64)
    Xs = scaler.transform(X_source).astype(np.float64)

    alpha, degree, coef = 0.7, 2, 1.0
    gamma = 1.0 / X_target.shape[1]

    K_tt = multi_kernel(Xt, Xt, alpha, gamma, degree, coef)
    mean_diag_tt = float(np.mean(np.diag(K_tt)))
    del K_tt

    sorted_idx_by_class = {}
    for label in range(len(C.CLASS_NAMES)):
        mask = y_source == label
        X_sub = Xs[mask]
        orig_idx = np.where(mask)[0]
        if len(X_sub) == 0:
            continue

        scores = np.empty(len(X_sub))
        for start in range(0, len(X_sub), chunk):
            end = min(start + chunk, len(X_sub))
            K_st = multi_kernel(X_sub[start:end], Xt, alpha, gamma, degree, coef)
            scores[start:end] = (kernel_self_diag(X_sub[start:end], alpha, gamma, degree, coef)
                                 - 2 * K_st.mean(axis=1) + mean_diag_tt)
        sorted_idx_by_class[label] = orig_idx[np.argsort(scores)]
        print(f"  类别 {C.LABEL_DECODE[label]}: {len(X_sub)} 个源域样本完成 MMD 打分")
    return sorted_idx_by_class


def select_by_percentile(sorted_idx_by_class, percentile):
    """按比例从每类中取 MMD 最小的若干样本。"""
    selected = []
    for label, order in sorted_idx_by_class.items():
        n = min(max(80, int(len(order) * percentile / 100)), 4200)
        selected.append(order[:n])
    return np.sort(np.concatenate(selected))


# ----------------------------------------------------------------------------
# DANN 训练
# ----------------------------------------------------------------------------
def train_dann(X_source, y_source, X_target, epochs=150, pretrain_epochs=50,
               batch_size=32, target_norm=True):
    """两阶段训练 DANN，返回 (模型, 源域标准化器, 目标域标准化器, 训练曲线)。

    目标域单独做无监督标准化（AdaBN 思路），先消除源/目标传感器增益与工况
    造成的整体均值方差偏移，再由对抗层对齐剩余分布。
    """
    set_seed(SEED)
    scaler_src = StandardScaler().fit(X_source)
    scaler_tgt = StandardScaler().fit(X_target) if target_norm else scaler_src
    Xs = scaler_src.transform(X_source).astype(np.float32)
    Xt = scaler_tgt.transform(X_target).astype(np.float32)
    Xs = Xs + 0.01 * np.random.randn(*Xs.shape)      # 轻微高斯噪声增强

    Xs_t = torch.tensor(Xs, dtype=torch.float32).to(DEVICE)
    ys_t = torch.tensor(y_source, dtype=torch.long).to(DEVICE)
    Xt_t = torch.tensor(Xt, dtype=torch.float32).to(DEVICE)

    loader_s = DataLoader(TensorDataset(Xs_t, ys_t), batch_size=batch_size, shuffle=True)
    loader_t = DataLoader(TensorDataset(Xt_t, torch.zeros(len(Xt_t)).long().to(DEVICE)),
                          batch_size=batch_size, shuffle=True)
    iter_s, iter_t = infinite_loader(loader_s), infinite_loader(loader_t)

    model = DANN1DCNN(num_classes=len(C.CLASS_NAMES),
                      input_length=X_source.shape[1]).to(DEVICE)
    if FREEZE_CONV:
        for p in model.feature_extractor.conv1.parameters():
            p.requires_grad = False
        for p in model.feature_extractor.conv2.parameters():
            p.requires_grad = False

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    curves = {"pretrain_loss": [], "pretrain_acc": [],
              "domain_loss": [], "class_loss": [], "train_acc": []}

    # 阶段 1：源域预训练
    model.train()
    for epoch in range(1, pretrain_epochs + 1):
        loss_sum, correct, total = 0.0, 0, 0
        for xb, yb in loader_s:
            optimizer.zero_grad()
            logits = model.label_classifier(model.feature_extractor(xb))
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
        curves["pretrain_loss"].append(loss_sum / total)
        curves["pretrain_acc"].append(correct / total)
        if epoch % 10 == 0:
            print(f"    预训练 {epoch}/{pretrain_epochs}: loss={loss_sum/total:.4f}, "
                  f"acc={correct/total:.4f}")

    # 阶段 2：域对抗训练（每个 epoch 只取一个批次，与论文代码一致）
    for epoch in range(1, epochs + 1):
        p = epoch / epochs
        alpha = 2.0 / (1.0 + np.exp(-10 * p)) - 1
        xs, ys = next(iter_s)
        xt, _ = next(iter_t)
        combined = torch.cat([xs, xt], dim=0)

        optimizer.zero_grad()
        class_logits, domain_logits, _ = model(combined, alpha=alpha)
        loss_s = criterion(class_logits[:len(xs)], ys)

        domain_labels = torch.zeros(len(combined), dtype=torch.long).to(DEVICE)
        domain_labels[len(xs):] = 1
        loss_d = criterion(domain_logits, domain_labels)

        (loss_s + loss_d).backward()
        optimizer.step()

        acc = (class_logits[:len(xs)].argmax(1) == ys).float().mean().item()
        curves["class_loss"].append(loss_s.item())
        curves["domain_loss"].append(loss_d.item())
        curves["train_acc"].append(acc)
        if epoch % 25 == 0:
            print(f"    对抗 {epoch}/{epochs}: 标签loss={loss_s.item():.4f}, "
                  f"域loss={loss_d.item():.4f}, 源域acc={acc:.4f}")

    return model, scaler_src, scaler_tgt, curves


def predict_proba(model, scaler, X):
    model.eval()
    Xs = scaler.transform(X).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(Xs).to(DEVICE), alpha=0.0)[0]
        return torch.softmax(logits, 1).cpu().numpy()


def confidence_of(proba):
    """整体置信度 = 得票最多类别的占比。"""
    votes = np.bincount(proba.argmax(1), minlength=len(C.CLASS_NAMES))
    return votes.max() / votes.sum(), votes


# ----------------------------------------------------------------------------
# 可视化
# ----------------------------------------------------------------------------
def plot_training_curves(plt, all_curves, percentiles):
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
    for pct in percentiles:
        cur = all_curves[pct]
        axes[0].plot(cur["pretrain_loss"] + cur["class_loss"], label=f"{pct}%")
        axes[1].plot(cur["domain_loss"], label=f"{pct}%")
        axes[2].plot(cur["class_loss"], label=f"{pct}%")
        axes[3].plot(cur["pretrain_acc"] + cur["train_acc"], label=f"{pct}%")
    titles = ["总损失曲线", "对抗阶段域分类损失", "对抗阶段标签分类损失", "训练准确率"]
    xlabels = ["训练轮次"] * 4
    for ax, title, xl in zip(axes, titles, xlabels):
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel("损失" if "损失" in title else "准确率")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[3].set_ylim(0, 1)
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q3_figs", "fig_q3_training_curves.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def _tsne_embedding(X):
    """兼容不同 sklearn 版本的 t-SNE 参数命名（n_iter / max_iter）。"""
    kwargs = dict(n_components=2, perplexity=30, init="pca", random_state=SEED)
    try:
        return TSNE(max_iter=1000, **kwargs).fit_transform(X)
    except TypeError:
        return TSNE(n_iter=1000, **kwargs).fit_transform(X)


def plot_tsne(plt, model, scaler_src, scaler_tgt, X_source, y_source, X_target, pred_target):
    """迁移前（原始特征）与迁移后（DANN 128 维特征）的 t-SNE 对比。"""
    print("  正在计算 t-SNE（可能需要 1~2 分钟）...")
    Ns, Nt = len(X_source), len(X_target)
    max_pts = 4000
    rng = np.random.default_rng(SEED)

    # 迁移前
    X_all = np.vstack([X_source, X_target])
    idx = rng.choice(len(X_all), min(max_pts, len(X_all)), replace=False)
    Z_before = _tsne_embedding(X_all[idx])
    dom_before = np.where(idx < Ns, "源域", "目标域")
    cls_all = np.array(list(y_source) + [-1] * Nt)[idx]

    # 迁移后（DANN 特征层）
    model.eval()
    with torch.no_grad():
        Fs = model.feature_extractor(
            torch.tensor(scaler_src.transform(X_source).astype(np.float32)).to(DEVICE)).cpu().numpy()
        Ft = model.feature_extractor(
            torch.tensor(scaler_tgt.transform(X_target).astype(np.float32)).to(DEVICE)).cpu().numpy()
    F_all = np.vstack([Fs, Ft])
    idx2 = rng.choice(len(F_all), min(max_pts, len(F_all)), replace=False)
    Z_after = _tsne_embedding(F_all[idx2])
    dom_after = np.where(idx2 < Ns, "源域", "目标域")
    cls_after = np.array(list(y_source) + list(pred_target))[idx2]

    palette = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    for k, cls in enumerate(C.CLASS_NAMES):
        m = (dom_before == "源域") & (cls_all == k)
        ax.scatter(Z_before[m, 0], Z_before[m, 1], facecolors="none",
                   edgecolors=palette(k), marker="o", s=45, alpha=0.7,
                   label=f"源域 {cls}")
    m = dom_before == "目标域"
    ax.scatter(Z_before[m, 0], Z_before[m, 1], c="gray", marker="x", s=45,
               alpha=0.7, label="目标域样本")
    ax.set_title("迁移前特征空间（原始特征）")
    ax.set_xlabel("t-SNE 维度 1")
    ax.set_ylabel("t-SNE 维度 2")
    ax.legend(fontsize=9)

    ax = axes[1]
    for k, cls in enumerate(C.CLASS_NAMES):
        m = (dom_after == "源域") & (cls_after == k)
        ax.scatter(Z_after[m, 0], Z_after[m, 1], facecolors="none",
                   edgecolors=palette(k), marker="o", s=45, alpha=0.7,
                   label=f"源域 {cls}")
        m = (dom_after == "目标域") & (cls_after == k)
        ax.scatter(Z_after[m, 0], Z_after[m, 1], c=[palette(k)], marker="x",
                   s=45, alpha=0.9, label=f"目标域预测 {cls}")
    ax.set_title("迁移后特征空间（DANN 特征，目标域按预测类别着色）")
    ax.set_xlabel("t-SNE 维度 1")
    ax.set_ylabel("t-SNE 维度 2")
    ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q3_figs", "fig_q3_tsne.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


# ----------------------------------------------------------------------------
def main():
    os.makedirs(os.path.join(C.OUTPUT_DIR, "q3_figs"), exist_ok=True)
    set_seed(SEED)
    t0 = time.time()

    print("=" * 70)
    print("问题三：迁移诊断（MMD 选样 + DANN-1DCNN）")
    print(f"使用设备: {DEVICE}")
    print("=" * 70)

    df_src = pd.read_csv(os.path.join(C.OUTPUT_DIR, "source_features_legacy.csv"))
    df_tgt = pd.read_csv(os.path.join(C.OUTPUT_DIR, "target_features_legacy.csv"))

    X_source = df_src[C.FEATURE_NAMES_LEGACY].values.astype(np.float32)
    y_source = df_src["label"].map(C.LABEL_ENCODE).values.astype(np.int64)
    groups = df_tgt["group"].values
    X_target = df_tgt[C.FEATURE_NAMES_LEGACY].values.astype(np.float32)
    print(f"源域 {X_source.shape}，目标域 {X_target.shape}")

    print("\n[1] 基于多核 MMD 的源域样本筛选 ...")
    sorted_idx_by_class = compute_mmd_scores(X_source, y_source, X_target)

    print("\n[2] 不同采样比例下训练 DANN ...")
    search_rows, models, scalers, all_curves = [], {}, {}, {}
    for pct in PERCENTILES:
        sel = select_by_percentile(sorted_idx_by_class, pct)
        print(f"\n  采样比例 {pct}%：选中 {len(sel)} 个源域样本，开始训练")
        model, scaler_src, scaler_tgt, curves = train_dann(
            X_source[sel], y_source[sel], X_target, target_norm=False)
        proba = predict_proba(model, scaler_tgt, X_target)
        conf, votes = confidence_of(proba)
        print(f"  → 目标域整体置信度 {conf:.4f}，投票分布 {votes.tolist()}")
        search_rows.append({"percentile": pct, "n_selected": len(sel),
                            "confidence": conf,
                            **{f"votes_{c}": int(v) for c, v in zip(C.CLASS_NAMES, votes)}})
        models[pct], scalers[pct], all_curves[pct] = model, (scaler_src, scaler_tgt), curves

    df_search = pd.DataFrame(search_rows)
    df_search.to_csv(os.path.join(C.OUTPUT_DIR, "q3_percentile_search.csv"),
                     index=False, encoding="utf-8-sig")
    best_pct = int(df_search.loc[df_search["confidence"].idxmax(), "percentile"])
    print(f"\n最优采样比例：{best_pct}%，置信度 "
          f"{df_search.loc[df_search['confidence'].idxmax(), 'confidence']:.4f}")

    best_model = models[best_pct]
    best_scaler_src, best_scaler_tgt = scalers[best_pct]
    best_sel = select_by_percentile(sorted_idx_by_class, best_pct)

    # ---------------- 目标域分组预测 ----------------
    print("\n[3] 目标域 A~P 分组多数投票 ...")
    proba = predict_proba(best_model, best_scaler_tgt, X_target)
    pred = proba.argmax(1)

    df_tgt_out = df_tgt.copy()
    df_tgt_out["predicted_label"] = [C.LABEL_DECODE[p] for p in pred]
    df_tgt_out["predicted_class"] = pred
    df_tgt_out.to_csv(os.path.join(C.OUTPUT_DIR, "q3_segment_predictions.csv"),
                      index=False, encoding="utf-8-sig")

    rows = []
    for g in sorted(np.unique(groups)):
        m = groups == g
        votes = np.bincount(pred[m], minlength=len(C.CLASS_NAMES))
        k = int(votes.argmax())
        rows.append({
            "group": g,
            "n_segments": int(m.sum()),
            "predicted_label": C.LABEL_DECODE[k],
            "confidence(%)": round(votes.max() / votes.sum() * 100, 1),
            **{f"votes_{c}": int(v) for c, v in zip(C.CLASS_NAMES, votes)},
        })
    df_group = pd.DataFrame(rows)
    df_group.to_csv(os.path.join(C.OUTPUT_DIR, "q3_group_predictions.csv"),
                    index=False, encoding="utf-8-sig")

    print("\n目标域诊断结果：")
    print(df_group.to_string(index=False))
    summary = df_group["predicted_label"].value_counts()
    print("\n故障类型统计：", dict(summary))

    # ---------------- 保存模型与选样索引 ----------------
    torch.save({
        "state_dict": best_model.state_dict(),
        "input_length": X_source.shape[1],
        "feature_names": C.FEATURE_NAMES_LEGACY,
        "num_classes": len(C.CLASS_NAMES),
        "percentile": best_pct,
    }, os.path.join(C.OUTPUT_DIR, "q3_dann_best.pt"))
    joblib.dump(best_scaler_src, os.path.join(C.OUTPUT_DIR, "q3_scaler.joblib"))
    joblib.dump(best_scaler_tgt, os.path.join(C.OUTPUT_DIR, "q3_target_scaler.joblib"))
    np.save(os.path.join(C.OUTPUT_DIR, "q3_selected_indices.npy"), best_sel)
    with open(os.path.join(C.OUTPUT_DIR, "q3_best_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"best_percentile": best_pct, "n_selected": int(len(best_sel))},
                  f, ensure_ascii=False, indent=2)
    print("  模型与选样索引已保存（供问题四使用）")

    # ---------------- 可视化 ----------------
    print("\n[4] 生成可视化图表 ...")
    plt = C.setup_matplotlib()
    plot_training_curves(plt, all_curves, PERCENTILES)
    plot_tsne(plt, best_model, best_scaler_src, best_scaler_tgt,
              X_source, y_source, X_target, pred)

    print(f"\n问题三完成，用时 {time.time() - t0:.1f} s。"
          f"结果见 output/q3_group_predictions.csv")


if __name__ == "__main__":
    main()
