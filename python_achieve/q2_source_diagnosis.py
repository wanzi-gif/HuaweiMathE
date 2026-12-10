# -*- coding: utf-8 -*-
"""
问题二：源域故障诊断（多模型对比 + 模型优化）

运行方式：
    python q2_source_diagnosis.py        # 需在含 PyTorch 的环境中运行

流程（对应论文第 4 章）：
    1. 读取问题一输出的 15 维源域特征；
    2. 按 8:2 分层抽样划分训练集 / 测试集（stratify 保证类别比例一致）；
    3. 对训练集做 Z-score 标准化，并用 SMOTE 过采样使类别均衡；
    4. 训练 SVM、MLP、随机森林、1D-CNN（SGD）、1D-CNN（Adam）五个模型；
    5. 输出准确率 / 精确率 / 召回率 / F1、混淆矩阵、ROC-AUC 曲线。

输出（output/ 下）：
    q2_metrics.csv                 各模型总体指标
    q2_per_class_report.csv        各模型分类型指标
    q2_figs/fig_q2_confusion.png   混淆矩阵对比
    q2_figs/fig_q2_roc.png         ROC 曲线对比
    q2_figs/fig_q2_metrics.png     指标柱状图
    q2_figs/fig_q2_cnn_training.png  CNN 训练曲线（SGD vs Adam）
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc)
from imblearn.over_sampling import SMOTE

import common as C
from models import OneDCNN, set_seed, get_device

SEED = 42
DEVICE = get_device()


# ----------------------------------------------------------------------------
# 1D-CNN 训练与预测
# ----------------------------------------------------------------------------
def train_cnn(X_tr, y_tr, X_te, y_te, optimizer_name="adam", epochs=80,
              batch_size=128, patience=12):
    """训练 1D-CNN，返回 (模型, 训练历史, 测试集概率, 测试集预测)。"""
    set_seed(SEED)
    # 从训练集中再切出 10% 作验证集，用于早停
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=0.1, stratify=y_tr, random_state=SEED)

    def make_loader(X, y, shuffle):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    loader_fit = make_loader(X_fit, y_fit, True)
    loader_val = make_loader(X_val, y_val, False)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(DEVICE)

    model = OneDCNN(num_classes=len(C.CLASS_NAMES), input_length=X_tr.shape[1]).to(DEVICE)
    if optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
    else:
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
    best_val = np.inf
    best_state, best_epoch = None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader_fit:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
        history["loss"].append(total_loss / total)
        history["acc"].append(correct / total)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_acc = (val_logits.argmax(1) == y_val_t).float().mean().item()
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val - 1e-5:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            print(f"    {optimizer_name.upper()} 早停于第 {epoch} 轮（最佳 {best_epoch} 轮）")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits = model(torch.tensor(X_te, dtype=torch.float32).to(DEVICE))
        proba = torch.softmax(te_logits, 1).cpu().numpy()
    return model, history, proba, proba.argmax(1)


# ----------------------------------------------------------------------------
# 评价与绘图
# ----------------------------------------------------------------------------
def evaluate(name, y_true, y_pred):
    return {
        "模型": name,
        "准确率": accuracy_score(y_true, y_pred),
        "精确率(macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "召回率(macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1(macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def plot_confusions(plt, results, y_test):
    n = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, (name, y_pred, _) in zip(axes.ravel(), results):
        cm = confusion_matrix(y_test, y_pred)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_xticks(range(4))
        ax.set_xticklabels(C.CLASS_NAMES)
        ax.set_yticks(range(4))
        ax.set_yticklabels(C.CLASS_NAMES)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q2_figs", "fig_q2_confusion.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def plot_rocs(plt, results, y_test):
    n = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, (name, _, proba) in zip(axes.ravel(), results):
        for i, cls in enumerate(C.CLASS_NAMES):
            fpr, tpr, _ = roc_curve((y_test == i).astype(int), proba[:, i])
            ax.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set_title(name)
        ax.set_xlabel("假正率")
        ax.set_ylabel("真正率")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q2_figs", "fig_q2_roc.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def plot_metrics(plt, df_metrics):
    metrics = ["准确率", "精确率(macro)", "召回率(macro)", "F1(macro)"]
    x = np.arange(len(df_metrics))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 6))
    for k, m in enumerate(metrics):
        ax.bar(x + (k - 1.5) * width, df_metrics[m], width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(df_metrics["模型"], rotation=15)
    ymin = max(0.0, df_metrics[metrics].values.min() - 0.03)
    ax.set_ylim(ymin, 1.005)
    ax.set_ylabel("指标值")
    ax.set_title("四种模型（含 CNN 优化）诊断性能对比")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q2_figs", "fig_q2_metrics.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def plot_cnn_training(plt, hist_sgd, hist_adam):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for hist, name in [(hist_sgd, "1D-CNN (SGD)"), (hist_adam, "1D-CNN (Adam)")]:
        axes[0].plot(hist["loss"], label=f"{name} 训练")
        axes[0].plot(hist["val_loss"], "--", label=f"{name} 验证")
        axes[1].plot(hist["acc"], label=f"{name} 训练")
        axes[1].plot(hist["val_acc"], "--", label=f"{name} 验证")
    axes[0].set_title("损失曲线")
    axes[0].set_xlabel("训练轮次")
    axes[0].set_ylabel("交叉熵损失")
    axes[1].set_title("准确率曲线")
    axes[1].set_xlabel("训练轮次")
    axes[1].set_ylabel("准确率")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q2_figs", "fig_q2_cnn_training.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


# ----------------------------------------------------------------------------
def main():
    os.makedirs(os.path.join(C.OUTPUT_DIR, "q2_figs"), exist_ok=True)
    set_seed(SEED)

    print("=" * 70)
    print("问题二：源域故障诊断")
    print(f"使用设备: {DEVICE}")
    print("=" * 70)

    df = pd.read_csv(os.path.join(C.OUTPUT_DIR, "source_features.csv"))
    X = df[C.FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].map(C.LABEL_ENCODE).values.astype(np.int64)

    # 8:2 分层抽样
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"训练集 {X_tr.shape}，测试集 {X_te.shape}")
    print("训练集类别分布:", dict(zip(*np.unique(y_tr, return_counts=True))))
    print("测试集类别分布:", dict(zip(*np.unique(y_te, return_counts=True))))

    # 标准化 + SMOTE（只在训练集上做）
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    smote = SMOTE(random_state=SEED)
    X_res, y_res = smote.fit_resample(X_tr_s, y_tr)
    print(f"SMOTE 后训练集 {X_res.shape}，类别分布:",
          dict(zip(*np.unique(y_res, return_counts=True))))

    results, reports = [], []

    print("\n[1/5] SVM (RBF, OvR) ...")
    svm = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True,
              decision_function_shape="ovr", random_state=SEED)
    svm.fit(X_res, y_res)
    proba_svm = svm.predict_proba(X_te_s)
    pred_svm = proba_svm.argmax(1)
    results.append(("SVM", pred_svm, proba_svm))

    print("[2/5] MLP (128-64, 早停) ...")
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                        solver="adam", early_stopping=True, max_iter=300,
                        random_state=SEED)
    mlp.fit(X_res, y_res)
    proba_mlp = mlp.predict_proba(X_te_s)
    pred_mlp = proba_mlp.argmax(1)
    results.append(("MLP", pred_mlp, proba_mlp))

    print("[3/5] 随机森林 ...")
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf.fit(X_res, y_res)
    proba_rf = rf.predict_proba(X_te_s)
    pred_rf = proba_rf.argmax(1)
    results.append(("随机森林", pred_rf, proba_rf))

    print("[4/5] 1D-CNN (SGD) ...")
    _, hist_sgd, proba_cnn_sgd, pred_cnn_sgd = train_cnn(
        X_res, y_res, X_te_s, y_te, optimizer_name="sgd")
    results.append(("1D-CNN (SGD)", pred_cnn_sgd, proba_cnn_sgd))

    print("[5/5] 1D-CNN (Adam) ...")
    _, hist_adam, proba_cnn_adam, pred_cnn_adam = train_cnn(
        X_res, y_res, X_te_s, y_te, optimizer_name="adam")
    results.append(("1D-CNN (Adam)", pred_cnn_adam, proba_cnn_adam))

    # ---------------- 指标汇总 ----------------
    for name, pred, _ in results:
        results_metrics = evaluate(name, y_te, pred)
        acc = results_metrics["准确率"]
        print(f"  {name:<14s} Acc={acc:.4f}  "
              f"Precision={results_metrics['精确率(macro)']:.4f}  "
              f"Recall={results_metrics['召回率(macro)']:.4f}  "
              f"F1={results_metrics['F1(macro)']:.4f}")
        reports.append(results_metrics)

    df_metrics = pd.DataFrame(reports)
    df_metrics.to_csv(os.path.join(C.OUTPUT_DIR, "q2_metrics.csv"),
                      index=False, encoding="utf-8-sig")

    # 分类型详细报告
    per_class = []
    for name, pred, _ in results:
        rep = classification_report(y_te, pred, labels=list(range(4)),
                                    target_names=C.CLASS_NAMES,
                                    output_dict=True, zero_division=0)
        for cls in C.CLASS_NAMES:
            per_class.append({"模型": name, "类别": cls,
                              "precision": rep[cls]["precision"],
                              "recall": rep[cls]["recall"],
                              "f1": rep[cls]["f1-score"],
                              "support": rep[cls]["support"]})
    pd.DataFrame(per_class).to_csv(
        os.path.join(C.OUTPUT_DIR, "q2_per_class_report.csv"),
        index=False, encoding="utf-8-sig")

    # ---------------- 绘图 ----------------
    print("\n生成问题二图表 ...")
    plt = C.setup_matplotlib()
    plot_confusions(plt, results, y_te)
    plot_rocs(plt, results, y_te)
    plot_metrics(plt, df_metrics)
    plot_cnn_training(plt, hist_sgd, hist_adam)

    print("\n问题二完成，指标表：output/q2_metrics.csv")


if __name__ == "__main__":
    main()
