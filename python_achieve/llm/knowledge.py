# -*- coding: utf-8 -*-
"""
轴承故障机理知识与数值证据构造（不依赖 LLM 的部分）

核心思想：把“某类故障应在哪个特征频率上能量占优”这一机理，转成可计算的
谐波能量占比规则，并用源域真实标签标定阈值；LLM 只在此基础上做复核。
"""
import numpy as np
import pandas as pd

import common as C

FAULT_CLASSES = ["B", "IR", "OR"]
HARMONIC_GROUPS = {
    "B": ["A_BSF_1", "A_BSF_2", "A_BSF_3"],       # 滚动体故障 -> BSF
    "IR": ["A_BPFI_1", "A_BPFI_2", "A_BPFI_3"],   # 内圈故障 -> BPFI
    "OR": ["A_BPFO_1", "A_BPFO_2", "A_BPFO_3"],   # 外圈故障 -> BPFO
}
ALL_HARMONICS = sum(HARMONIC_GROUPS.values(), [])


def add_harmonic_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """统一谐波能量占比列（优先使用特征提取阶段算好的 R_*，避免对 log 能量重复求和）。"""
    df = df.copy()
    mapping = {"B": "R_BSF", "IR": "R_BPFI", "OR": "R_BPFO"}
    if all(col in df.columns for col in mapping.values()):
        for cls, col in mapping.items():
            df[f"ratio_{cls}"] = df[col].astype(float)
    else:
        total = df[ALL_HARMONICS].sum(axis=1) + 1e-12
        for cls, cols in HARMONIC_GROUPS.items():
            df[f"ratio_{cls}"] = df[cols].sum(axis=1) / total
    df["ratio_max_fault"] = df[[f"ratio_{c}" for c in FAULT_CLASSES]].max(axis=1)
    return df


def calibrate_thresholds(train_df: pd.DataFrame) -> dict:
    """
    用源域带标签数据标定规则阈值：
      * 故障类：本类谐波占比的 20% 分位数作为下限；
      * 正常类：故障谐波最大占比的 90% 分位数作为上限。
    """
    train_df = add_harmonic_ratios(train_df)
    th = {}
    for cls in FAULT_CLASSES:
        th[cls] = float(train_df.loc[train_df["label"] == cls, f"ratio_{cls}"].quantile(0.20))
    th["N"] = float(train_df.loc[train_df["label"] == "N", "ratio_max_fault"].quantile(0.90))
    return th


def rule_pass(row, pred_cls: str, th: dict) -> bool:
    """判断单个样本段的机理一致性。"""
    if pred_cls == "N":
        return bool(row["ratio_max_fault"] <= th["N"])
    return bool(row[f"ratio_{pred_cls}"] >= th[pred_cls])


def dominant_label(row) -> str:
    """按谐波占比给出机理上最可能的故障类型。"""
    ratios = {cls: float(row[f"ratio_{cls}"]) for cls in FAULT_CLASSES}
    return max(ratios, key=ratios.get)


def group_evidence(group_df: pd.DataFrame, pred: np.ndarray,
                   proba: np.ndarray) -> dict:
    """
    汇总一个文件（一组样本段）的结构化证据，供规则与 LLM 使用。
    group_df 已含 ratio_* 列。
    """
    votes = np.bincount(pred, minlength=len(C.CLASS_NAMES))
    top1 = int(votes.argmax())
    pred_label = C.LABEL_DECODE[top1]
    ranks = {C.LABEL_DECODE[i]: float(vote / votes.sum())
             for i, vote in enumerate(votes)}
    dominant = max(FAULT_CLASSES,
                   key=lambda c: float(group_df[f"ratio_{c}"].mean()))
    return {
        "n_segments": int(len(group_df)),
        "predicted_label": pred_label,
        "confidence": float(votes.max() / votes.sum()),
        "vote_distribution": {k: round(v, 4) for k, v in ranks.items()},
        "mean_probability": {C.LABEL_DECODE[i]: round(float(proba[:, i].mean()), 4)
                             for i in range(len(C.CLASS_NAMES))},
        "harmonic_ratio": {c: round(float(group_df[f"ratio_{c}"].mean()), 4)
                           for c in FAULT_CLASSES},
        "dominant_harmonic_label": dominant,
        "mean_kurtosis": round(float(group_df["Kurtosis"].mean()), 3),
        "mean_crest_factor": round(float(group_df["Crest_Factor"].mean()), 3),
        "rule_pass_rate": round(float(group_df["rule_pass"].mean()), 4),
    }


def bearing_knowledge_text(rpm: float = C.CFG["TARGET_RPM"]) -> str:
    """生成提示词中的轴承机理先验（频率由几何参数实时计算）。"""
    freqs = C.fault_frequencies(rpm, C.TARGET_BEARING)
    return (
        f"目标轴承按 SKF6205 几何参数近似（滚动体数 9、滚动体直径 0.3126 in、"
        f"节径 1.537 in），转速约 {rpm:.0f} r/min。"
        f"理论故障特征频率：BPFO≈{freqs['BPFO']:.2f} Hz，"
        f"BPFI≈{freqs['BPFI']:.2f} Hz，BSF≈{freqs['BSF']:.2f} Hz。\n"
        "故障机理先验：\n"
        "- 外圈故障（OR）：BPFO 及其 2、3 次谐波能量占比应明显突出；\n"
        "- 内圈故障（IR）：BPFI 及其谐波能量占比应明显突出；\n"
        "- 滚动体故障（B）：BSF 及其谐波能量占比应突出，常伴随 2×BSF；\n"
        "- 正常（N）：三类故障谐波能量占比都较低，峭度接近 3。\n"
        "注意：谐波占比 = 该类型 1~3 次谐波包络能量之和 / 9 个谐波能量总和；"
        "三类占比之和约为 1。当三者非常接近（极差小于 0.10）时，说明谐波证据本身较弱，"
        "不应仅凭“主导类型不同”否定模型预测，应更多参考置信度与规则达标率；"
        "只有占比差明显（不小于 0.10）时才考虑重标。"
    )


SYSTEM_PROMPT = (
    "你是高速列车轮对轴承故障诊断专家，熟悉滚动轴承故障机理与包络谱分析。"
    "你的任务是对一个文件（同一工况下 247 个样本段）的自动诊断结果做复核。"
    "只能依据用户给出的数值证据推理，禁止编造未提供的数值或事实。"
    "若证据不足以支持任何明确结论，应选择 reject，而不是猜测。"
)

USER_TEMPLATE = """{knowledge}

下面是待复核文件的证据（文件编号已匿名化）：
{evidence}

复核规则：
1) accept：置信度不低于 0.6，且满足以下之一：
   预测标签与谐波主导类型一致；或三类谐波占比极差小于 0.10（证据本身较弱）；
2) relabel：谐波主导类型与预测标签不同，两者占比差不小于 0.10，
   且置信度低于 0.95，此时把 label 改为谐波主导类型；
3) reject：置信度低于 0.5，或证据明显冲突且无法判断。
严格输出一个 JSON 对象，不要输出其他文字：
{{"decision": "accept|relabel|reject",
  "label": "B|IR|N|OR|null",
  "confidence": 0.0,
  "reason": "不超过60字的中文理由",
  "key_evidence": ["要点1", "要点2"]}}
"""


def build_llm_prompt(evidence: dict) -> str:
    import json
    return USER_TEMPLATE.format(
        knowledge=bearing_knowledge_text(),
        evidence=json.dumps(evidence, ensure_ascii=False, indent=2))
