# -*- coding: utf-8 -*-
"""
问题一：数据分析与故障特征提取

运行方式：
    python q1_feature_extraction.py

输出（均在 output/ 下）：
    source_features.csv    源域特征数据集（17004×15），首列为故障类型标签
    target_features.csv    目标域特征数据集（16 文件 × 247 段），首列为文件分组 A~P
    source_features_meta.csv  源域样本的来源文件 / 传感器 / 转速（便于追溯）
    q1_figs/*.png          时域波形、特征分布箱线图、特征相关性热力图

说明：筛选规则、重采样、去噪、分段与 15 维特征定义见 common.py 文件头注释，
      与论文 3.2、3.3 节一致；各类样本数与论文表 4.2 完全对应。
"""
import os
import numpy as np
import pandas as pd

import common as C


def plot_waveforms(plt):
    """图：四类状态的典型时域波形（预处理后第一个样本段）。"""
    reps = [
        ("B", os.path.join(C.SOURCE_ROOT, "12kHz_DE_data", "B", "0007", "B007_0.mat"), "DE", 12000),
        ("IR", os.path.join(C.SOURCE_ROOT, "12kHz_DE_data", "IR", "0007", "IR007_0.mat"), "DE", 12000),
        ("OR", os.path.join(C.SOURCE_ROOT, "12kHz_DE_data", "OR", "Centered", "0007", "OR007@6_0.mat"), "DE", 12000),
        ("N", os.path.join(C.SOURCE_ROOT, "48kHz_Normal_data", "N_0.mat"), "DE", 48000),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for ax, (label, path, sensor, sr) in zip(axes.ravel(), reps):
        raw, _, _ = C.load_source_signal(path, sensor)
        segs = C.preprocess_signal(raw, sr)
        x = segs[0][:2048]
        x = (x - x.mean()) / (x.std() + 1e-9)      # 仅用于绘图归一化
        ax.plot(x, linewidth=0.8)
        ax.set_title(f"{label} 状态典型时域波形")
        ax.set_xlabel("采样点")
        ax.set_ylabel("归一化幅值")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q1_figs", "fig_q1_waveforms.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def plot_feature_distributions(plt, df):
    """图：全部特征在四类状态下的箱线分布（19 个特征，4×5 网格）。"""
    n = len(C.FEATURE_NAMES)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3.7 * nrows))
    for ax, feat in zip(axes.ravel(), C.FEATURE_NAMES):
        data = [df.loc[df["label"] == c, feat].values for c in C.CLASS_NAMES]
        ax.boxplot(data, labels=C.CLASS_NAMES, showfliers=False)
        ax.set_title(C.FEATURE_NAMES_CN.get(feat, feat), fontsize=11)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q1_figs", "fig_q1_feature_distributions.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def plot_correlation(plt, df):
    """图：15 个特征之间的 Pearson 相关系数热力图。"""
    corr = df[C.FEATURE_NAMES].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(C.FEATURE_NAMES)))
    ax.set_xticklabels(C.FEATURE_NAMES, rotation=90, fontsize=9)
    ax.set_yticks(range(len(C.FEATURE_NAMES)))
    ax.set_yticklabels(C.FEATURE_NAMES, fontsize=9)
    for i in range(len(C.FEATURE_NAMES)):
        for j in range(len(C.FEATURE_NAMES)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson 相关系数")
    ax.set_title("特征相关性热力图")
    fig.tight_layout()
    out = os.path.join(C.OUTPUT_DIR, "q1_figs", "fig_q1_feature_correlation.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  已保存: {out}")


def main():
    os.makedirs(os.path.join(C.OUTPUT_DIR, "q1_figs"), exist_ok=True)

    print("=" * 70)
    print("问题一：源域数据筛选、预处理与特征提取")
    print("=" * 70)
    df_src = C.build_source_dataset(verbose=True)
    print("\n源域各类别样本数：")
    print(df_src["label"].value_counts().reindex(C.CLASS_NAMES).to_string())
    print(f"总样本数：{len(df_src)}")

    C.save_feature_csv(df_src, "label", "source_features.csv")
    df_src[["label", "source_file", "source_path", "sensor", "rpm"]].to_csv(
        os.path.join(C.OUTPUT_DIR, "source_features_meta.csv"),
        index=False, encoding="utf-8-sig")

    print("\n额外生成迁移诊断用的 15 维基线特征（逐段 Z-score，幅值不变）...")
    df_src_leg = C.build_source_dataset(verbose=False, zscore=True, legacy=True)
    C.save_feature_csv(df_src_leg, "label", "source_features_legacy.csv",
                       feature_names=C.FEATURE_NAMES_LEGACY)

    print("\n" + "=" * 70)
    print("目标域 A~P 预处理与特征提取")
    print("=" * 70)
    df_tgt = C.build_target_dataset(verbose=True)
    C.save_feature_csv(df_tgt, "group", "target_features.csv")
    df_tgt_leg = C.build_target_dataset(verbose=False, zscore=True, legacy=True)
    C.save_feature_csv(df_tgt_leg, "group", "target_features_legacy.csv",
                       feature_names=C.FEATURE_NAMES_LEGACY)

    print("\n生成问题一可视化图表 ...")
    plt = C.setup_matplotlib()
    plot_waveforms(plt)
    plot_feature_distributions(plt, df_src)
    plot_correlation(plt, df_src)
    print("\n问题一完成。")


if __name__ == "__main__":
    main()
