# -*- coding: utf-8 -*-
"""
问题三增强：LLM 知识约束的伪标签筛选与自训练

运行：
    python q3b_llm_constrained_transfer.py              # 需要 .env 中配置 LLM_API_KEY
    python q3b_llm_constrained_transfer.py --skip-llm   # 先用规则版跑通全流程

为什么这样做：
  目标域 A~P 没有真实标签，无法直接证明“LLM 有用”。因此构造跨载荷代理任务：
  以 2 马力（rpm>=1745）为源域、3 马力（rpm<=1740）为带标签代理目标域，
  在代理域上比较四种伪标签策略，再把这套策略应用到真实目标域。

策略：
  S0 基线：只用源域训练 DANN
  S1 置信度：文件置信度≥0.9 才接收
  S2 机理规则：本类谐波能量占比达标率≥0.8 才接收
  S3 置信度+规则
  S4 置信度+规则+LLM 复核（LLM 可 accept / relabel / reject，代码负责校验）

输出（output/q3b_llm/）：
  proxy_split.csv             代理域文件划分（伪标签池 / 评估池）
  strategy_comparison.csv     各策略在评估池上的段级/文件级指标
  audit_log.csv               代理域每个文件的证据、规则结果与 LLM 决策
  audit_summary.csv           LLM 审核质量（接收精确率、重标正确率等）
  target_group_audit.csv      真实目标域 A~P 的复核结果与最终建议标签
  fig_strategy_comparison.png / fig_confusion.png
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import common as C
import q3_transfer_diagnosis as Q3
from llm import knowledge as K
from llm.client import LLMClient, LLMNotConfigured

OUT_DIR = os.path.join(C.OUTPUT_DIR, "q3b_llm")
FEATS = C.TRANSFER_FEATURES
LOAD2_MIN_RPM = 1745.0
LOAD3_MAX_RPM = 1740.0


# ----------------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------------
def load_source_with_meta() -> pd.DataFrame:
    feat = pd.read_csv(os.path.join(C.OUTPUT_DIR, "source_features.csv"))
    meta = pd.read_csv(os.path.join(C.OUTPUT_DIR, "source_features_meta.csv"))
    assert len(feat) == len(meta), "特征表与元数据表行数不一致，请重跑问题一"
    df = pd.concat([feat, meta[["source_file", "source_path", "sensor", "rpm"]]], axis=1)
    return K.add_harmonic_ratios(df)


def split_proxy(df: pd.DataFrame):
    """按转速划分源域（2 马力）与代理目标域（3 马力），再按文件交替划分两池。"""
    train = df[df["rpm"] >= LOAD2_MIN_RPM].reset_index(drop=True)
    proxy = df[df["rpm"] <= LOAD3_MAX_RPM].reset_index(drop=True)

    label_of = proxy.groupby("source_path")["label"].first().to_dict()
    pseudo_groups, eval_groups = [], []
    for cls in C.CLASS_NAMES:
        paths = sorted([p for p, lab in label_of.items() if lab == cls])
        if len(paths) <= 1:                      # 正常类只有一个文件，留给评估池
            eval_groups += paths
            continue
        for i, p in enumerate(paths):
            (pseudo_groups if i % 2 == 0 else eval_groups).append(p)

    proxy["split"] = np.where(proxy["source_path"].isin(pseudo_groups), "pseudo", "eval")
    print(f"  源域(2马力) {len(train)} 段；代理目标域(3马力) {len(proxy)} 段，"
          f"其中伪标签池 {len(pseudo_groups)} 个文件 / 评估池 {len(eval_groups)} 个文件")
    return train, proxy, sorted(pseudo_groups), sorted(eval_groups), label_of


# ----------------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------------
def evaluate(proba_all, proxy, eval_groups):
    """在评估池上计算段级、文件级指标。"""
    mask = proxy["source_path"].isin(eval_groups).values
    pred = proba_all.argmax(1)
    y_true = proxy["label"].map(C.LABEL_ENCODE).values

    seg_acc = accuracy_score(y_true[mask], pred[mask])
    grp_true, grp_pred = [], []
    for g in eval_groups:
        idx = np.where(proxy["source_path"].values == g)[0]
        votes = np.bincount(pred[idx], minlength=len(C.CLASS_NAMES))
        grp_true.append(C.LABEL_ENCODE[proxy["label"].iloc[idx[0]]])
        grp_pred.append(int(votes.argmax()))
    return {
        "segment_acc": float(seg_acc),
        "group_acc": float(accuracy_score(grp_true, grp_pred)),
        "group_f1_macro": float(f1_score(grp_true, grp_pred, average="macro", zero_division=0)),
        "_y_true": y_true[mask], "_pred": pred[mask],
        "_grp_true": grp_true, "_grp_pred": grp_pred,
    }, pred


def plot_confusion(plt, y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(C.CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(C.CLASS_NAMES)):
        for j in range(len(C.CLASS_NAMES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4)); ax.set_xticklabels(C.CLASS_NAMES)
    ax.set_yticks(range(4)); ax.set_yticklabels(C.CLASS_NAMES)
    ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------
# 规则 / LLM 审核
# ----------------------------------------------------------------------------
def sanitize_decision(obj, pred_label, ratios, conf):
    """校验 LLM 的 JSON 决策，防止非法标签或高风险重标。"""
    decision = str(obj.get("decision", "")).lower()
    label = obj.get("label")
    if label not in C.LABEL_ENCODE:
        label = None
    reason = str(obj.get("reason", ""))[:120]
    dominant = max(K.FAULT_CLASSES, key=lambda c: ratios[c])
    margin = ratios[dominant] - ratios.get(pred_label, 0)

    if decision == "accept":
        # 置信度过低时不允许直接接收，避免 LLM 盲目背书
        if conf >= 0.6:
            return "accept", pred_label, reason
        return "reject", None, "置信度不足，转为人工复核；" + reason
    if decision == "relabel":
        # 只允许把高置信预测之外、且谐波证据明确占优的样本重标
        if (label and label != pred_label and label in K.FAULT_CLASSES
                and conf < 0.95 and margin >= 0.10):
            return "relabel", label, reason
        return "reject", None, "重标证据不足，转为人工复核；" + reason
    return "reject", None, reason


def rule_fallback(pred_label, ratios, rule_rate, conf):
    """--skip-llm 时使用的纯规则决策（分置信度区间处理）。"""
    dominant = max(K.FAULT_CLASSES, key=lambda c: ratios[c])
    if conf >= 0.9:
        return "accept", pred_label, "规则：高置信，直接接收"
    if conf >= 0.6 and (rule_rate >= 0.6 or dominant == pred_label):
        return "accept", pred_label, "规则：中置信且谐波证据基本一致"
    if conf < 0.6:
        margin = ratios[dominant] - ratios.get(pred_label, 0)
        if pred_label != "N" and dominant != pred_label and margin >= 0.15 and rule_rate < 0.4:
            return "relabel", dominant, "规则：低置信且谐波主导类型明确不同"
    return "reject", None, "规则：置信度低或证据冲突"


def audit_group(evidence, pred_label, ratios, client, skip_llm, rule_rate, conf):
    if skip_llm or client is None:
        return rule_fallback(pred_label, ratios, rule_rate, conf)
    try:
        obj = client.ask_json(K.SYSTEM_PROMPT, K.build_llm_prompt(evidence))
        return sanitize_decision(obj, pred_label, ratios, conf)
    except (LLMNotConfigured, ValueError, RuntimeError) as e:
        print(f"    LLM 调用失败，回退规则：{e}")
        return rule_fallback(pred_label, ratios, rule_rate, conf)


def audit_one_group(group_df, proba_g, preds, thresholds, client, skip_llm):
    """对一个文件做证据构造 + 审核，返回 (evidence, decision, new_label, reason)。"""
    votes = np.bincount(preds, minlength=len(C.CLASS_NAMES))
    file_label = C.LABEL_DECODE[int(votes.argmax())]
    conf = float(votes.max() / votes.sum())
    gdf = group_df.copy()
    gdf["rule_pass"] = [K.rule_pass(row, file_label, thresholds)
                        for _, row in gdf.iterrows()]
    evidence = K.group_evidence(gdf, preds, proba_g)
    decision, new_label, reason = audit_group(
        evidence, file_label, evidence["harmonic_ratio"], client, skip_llm,
        evidence["rule_pass_rate"], conf)
    return evidence, file_label, conf, decision, new_label, reason


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true", help="不调用 LLM，用规则版跑通")
    parser.add_argument("--tau-file", type=float, default=0.9)
    parser.add_argument("--tau-seg", type=float, default=0.8)
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("问题三增强：LLM 知识约束伪标签 + 自训练")
    print("=" * 70)

    df = load_source_with_meta()
    train, proxy, pseudo_groups, eval_groups, label_of = split_proxy(df)

    # 机理阈值用源域（2 马力）标定
    thresholds = K.calibrate_thresholds(train)
    print("  谐波一致性阈值:", {k: round(v, 4) for k, v in thresholds.items()})

    X_train = train[FEATS].values.astype(np.float32)
    y_train = train["label"].map(C.LABEL_ENCODE).values.astype(np.int64)
    X_proxy = proxy[FEATS].values.astype(np.float32)

    # ---------------- 基线 DANN ----------------
    print("\n[1] 训练基线 DANN（2马力 -> 3马力）...")
    baseline_model, baseline_scaler, baseline_scaler_tgt, _ = Q3.train_dann(
        X_train, y_train, X_proxy)
    proba_base = Q3.predict_proba(baseline_model, baseline_scaler_tgt, X_proxy)
    base_metrics, pred_base = evaluate(proba_base, proxy, eval_groups)
    print(f"  基线：段级准确率 {base_metrics['segment_acc']:.4f}，"
          f"文件级准确率 {base_metrics['group_acc']:.4f}")

    proxy["pred_base"] = pred_base
    pd.DataFrame({
        "source_path": pseudo_groups + eval_groups,
        "label": [label_of[p] for p in pseudo_groups + eval_groups],
        "split": ["pseudo"] * len(pseudo_groups) + ["eval"] * len(eval_groups),
    }).to_csv(os.path.join(OUT_DIR, "proxy_split.csv"), index=False, encoding="utf-8-sig")

    # ---------------- 构造伪标签池证据 ----------------
    print("\n[2] 构造伪标签池文件级证据 ...")
    client = LLMClient()
    if not args.skip_llm and not client.available():
        raise LLMNotConfigured(
            "未检测到 LLM_API_KEY。请在 python_achieve/.env 中填写，或加 --skip-llm 运行规则版。")

    audit_rows = []
    for gi, g in enumerate(pseudo_groups, 1):
        idx = np.where(proxy["source_path"].values == g)[0]
        preds = proba_base[idx].argmax(1)
        evidence, file_label, conf, decision, new_label, reason = audit_one_group(
            proxy.iloc[idx], proba_base[idx], preds, thresholds, client, args.skip_llm)
        ratios = evidence["harmonic_ratio"]

        audit_rows.append({
            "group_id": f"G{gi:02d}",
            "source_path": g,
            "true_label": label_of[g],
            "pred_label": file_label,
            "confidence": round(conf, 4),
            "rule_pass_rate": evidence["rule_pass_rate"],
            **{f"ratio_{c}": ratios[c] for c in K.FAULT_CLASSES},
            "dominant_label": evidence["dominant_harmonic_label"],
            "decision": decision,
            "new_label": new_label,
            "reason": reason,
            "pred_correct": int(label_of[g] == file_label),
        })
        if gi % 5 == 0 or gi == len(pseudo_groups):
            print(f"  已审核 {gi}/{len(pseudo_groups)} 个文件")
        if not args.skip_llm:
            print(f"    {audit_rows[-1]['group_id']} 预测={file_label} "
                  f"真实={label_of[g]} -> {decision} {new_label or ''}")

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(os.path.join(OUT_DIR, "audit_log.csv"),
                    index=False, encoding="utf-8-sig")

    # LLM 审核质量（只在代理域上有真值）
    accepted = df_audit[df_audit["decision"] == "accept"]
    relabeled = df_audit[df_audit["decision"] == "relabel"]
    rejected = df_audit[df_audit["decision"] == "reject"]
    summary = pd.DataFrame([{
        "n_groups": len(df_audit),
        "pred_group_acc": round(float(df_audit["pred_correct"].mean()), 4),
        "accept_n": len(accepted),
        "accept_precision": round(float((accepted["pred_label"] == accepted["true_label"]).mean()), 4)
        if len(accepted) else np.nan,
        "relabel_n": len(relabeled),
        "relabel_correct": int((relabeled["new_label"] == relabeled["true_label"]).sum()),
        "reject_n": len(rejected),
        "reject_wrong_ratio": round(float((rejected["pred_correct"] == 0).mean()), 4)
        if len(rejected) else np.nan,
        "decision_accuracy": round(float(
            ((accepted["pred_label"] == accepted["true_label"]).sum()
             + (relabeled["new_label"] == relabeled["true_label"]).sum()) / max(1, len(df_audit))), 4),
    }])
    summary.to_csv(os.path.join(OUT_DIR, "audit_summary.csv"),
                   index=False, encoding="utf-8-sig")
    print("\n  LLM/规则审核质量：")
    print(summary.to_string(index=False))

    # ---------------- 评估池上的选择性诊断（覆盖率 vs 误诊率） ----------------
    print("\n[3] 在评估池上评估「选择性诊断」：接收的文件里还有多少错判 ...")
    sel_rows = []
    for g in eval_groups:
        idx = np.where(proxy["source_path"].values == g)[0]
        preds = proba_base[idx].argmax(1)
        evidence, file_label, conf, decision, new_label, reason = audit_one_group(
            proxy.iloc[idx], proba_base[idx], preds, thresholds, client, args.skip_llm)
        final_label = new_label if decision == "relabel" else (
            file_label if decision == "accept" else None)
        sel_rows.append({
            "source_path": g, "true_label": label_of[g], "dann_label": file_label,
            "confidence": round(conf, 4),
            "rule_pass_rate": evidence["rule_pass_rate"],
            "decision": decision, "final_label": final_label,
            "correct": int(final_label == label_of[g]) if final_label else np.nan,
        })
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(os.path.join(OUT_DIR, "selective_eval.csv"),
                  index=False, encoding="utf-8-sig")
    accepted_sel = df_sel[df_sel["final_label"].notna()]
    rejected_sel = df_sel[df_sel["final_label"].isna()]
    selective = {
        "n_files": len(df_sel),
        "coverage": round(len(accepted_sel) / max(1, len(df_sel)), 4),
        "selective_acc": round(float(accepted_sel["correct"].mean()), 4)
        if len(accepted_sel) else np.nan,
        "errors_in_accepted": int((accepted_sel["correct"] == 0).sum()),
        "rejected_n": len(rejected_sel),
        "dann_acc_all": round(float((df_sel["dann_label"] == df_sel["true_label"]).mean()), 4),
    }
    pd.DataFrame([selective]).to_csv(os.path.join(OUT_DIR, "selective_summary.csv"),
                                     index=False, encoding="utf-8-sig")
    print("  " + json.dumps(selective, ensure_ascii=False))

    # ---------------- 四种策略的伪标签与自训练 ----------------
    def build_pseudo(strategy):
        """按策略生成伪标签样本。"""
        rows = []
        for _, r in df_audit.iterrows():
            g = r["source_path"]
            idx = np.where(proxy["source_path"].values == g)[0]
            proba_g = proba_base[idx]
            pred_g = proba_g.argmax(1)
            file_label = r["pred_label"]

            if strategy == "S1":
                ok_file = r["confidence"] >= args.tau_file
                target_label = file_label
                seg_ok = (pred_g == C.LABEL_ENCODE[target_label]) & (proba_g.max(1) >= args.tau_seg)
            elif strategy == "S2":
                ok_file = r["rule_pass_rate"] >= 0.6
                target_label = file_label
                seg_ok = (pred_g == C.LABEL_ENCODE[target_label]) & (
                    proxy.iloc[idx]["rule_pass"].values if "rule_pass" in proxy.columns else True)
            elif strategy == "S3":
                ok_file = (r["confidence"] >= args.tau_file) and (r["rule_pass_rate"] >= 0.6)
                target_label = file_label
                seg_ok = (pred_g == C.LABEL_ENCODE[target_label]) & (proba_g.max(1) >= args.tau_seg)
            elif strategy == "S4":
                ok_file = r["decision"] in ("accept", "relabel")
                target_label = r["new_label"] if r["decision"] == "relabel" else file_label
                seg_ok = (proba_g.max(1) >= 0.6) if target_label == file_label else np.ones(len(idx), bool)
            else:
                ok_file, seg_ok, target_label = False, np.zeros(len(idx), bool), None

            if not ok_file or not seg_ok.any():
                continue
            sub = proxy.iloc[idx][seg_ok]
            rows.append(pd.DataFrame({
                "source_path": g, "pseudo_label": target_label,
                **{f: sub[f].values for f in FEATS},
            }))
        if not rows:
            return None, 0
        out = pd.concat(rows, ignore_index=True)
        return out, out["source_path"].nunique()

    # S2 需要每个伪标签池文件的 rule_pass（以文件预测标签为准）
    rule_flags = {}
    for _, r in df_audit.iterrows():
        idx = np.where(proxy["source_path"].values == r["source_path"])[0]
        rule_flags[r["source_path"]] = np.array(
            [K.rule_pass(proxy.iloc[i], r["pred_label"], thresholds) for i in idx])
    proxy["rule_pass"] = False
    for g, flags in rule_flags.items():
        proxy.loc[proxy["source_path"] == g, "rule_pass"] = flags

    results = [{"strategy": "S0 基线", "accepted_files": 0, "pseudo_segments": 0,
                "coverage": 0.0, **{k: base_metrics[k] for k in
                                    ("segment_acc", "group_acc", "group_f1_macro")}}]
    best = {"name": "S0 基线", "metrics": base_metrics, "pred": base_metrics["_pred"]}

    for strategy in ["S1", "S2", "S3", "S4"]:
        pseudo_df, n_files = build_pseudo(strategy)
        if pseudo_df is None:
            print(f"\n[{strategy}] 没有文件通过审核，跳过自训练")
            results.append({"strategy": strategy, "accepted_files": 0, "pseudo_segments": 0,
                            "coverage": 0.0, "segment_acc": np.nan,
                            "group_acc": np.nan, "group_f1_macro": np.nan})
            continue

        print(f"\n[{strategy}] 接收 {n_files} 个文件 / {len(pseudo_df)} 个伪标签样本，开始自训练 ...")
        X_aug = np.vstack([X_train, pseudo_df[FEATS].values.astype(np.float32)])
        y_aug = np.concatenate([
            y_train, pseudo_df["pseudo_label"].map(C.LABEL_ENCODE).values.astype(np.int64)])
        model, scaler, scaler_tgt, _ = Q3.train_dann(X_aug, y_aug, X_proxy)
        proba = Q3.predict_proba(model, scaler_tgt, X_proxy)
        metrics, _ = evaluate(proba, proxy, eval_groups)
        print(f"  {strategy}：段级 {metrics['segment_acc']:.4f}，"
              f"文件级 {metrics['group_acc']:.4f}")
        results.append({"strategy": strategy, "accepted_files": n_files,
                        "pseudo_segments": len(pseudo_df),
                        "coverage": round(n_files / max(1, len(pseudo_groups)), 4),
                        "segment_acc": metrics["segment_acc"],
                        "group_acc": metrics["group_acc"],
                        "group_f1_macro": metrics["group_f1_macro"]})
        if metrics["group_acc"] > best["metrics"]["group_acc"]:
            best = {"name": strategy, "metrics": metrics, "pred": metrics["_pred"]}

    df_result = pd.DataFrame(results)
    df_result.to_csv(os.path.join(OUT_DIR, "strategy_comparison.csv"),
                     index=False, encoding="utf-8-sig")
    print("\n策略对比：")
    print(df_result.round(4).to_string(index=False))

    # ---------------- 真实目标域 A~P 复核 ----------------
    print("\n[4] 对真实目标域 A~P 做规则/LLM 复核 ...")
    ckpt = torch.load(os.path.join(C.OUTPUT_DIR, "q3_dann_best.pt"), map_location=Q3.DEVICE)
    from models import DANN1DCNN
    import joblib
    model = DANN1DCNN(num_classes=4, input_length=ckpt["input_length"]).to(Q3.DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    scaler = joblib.load(os.path.join(C.OUTPUT_DIR, "q3_scaler.joblib"))
    scaler_tgt = joblib.load(os.path.join(C.OUTPUT_DIR, "q3_target_scaler.joblib"))

    df_tgt = pd.read_csv(os.path.join(C.OUTPUT_DIR, "target_features.csv"))
    df_tgt = K.add_harmonic_ratios(df_tgt)
    df_tgt_leg = pd.read_csv(os.path.join(C.OUTPUT_DIR, "target_features_legacy.csv"))
    feats_tgt = ckpt.get("feature_names", C.FEATURE_NAMES_LEGACY)
    X_tgt = df_tgt_leg[feats_tgt].values.astype(np.float32)
    proba_tgt = Q3.predict_proba(model, scaler_tgt, X_tgt)
    pred_tgt = proba_tgt.argmax(1)

    target_rows = []
    for gi, g in enumerate(sorted(df_tgt["group"].unique()), 1):
        idx = np.where(df_tgt["group"].values == g)[0]
        gdf = df_tgt.iloc[idx].copy()
        preds = pred_tgt[idx]
        votes = np.bincount(preds, minlength=4)
        file_label = C.LABEL_DECODE[int(votes.argmax())]
        conf = float(votes.max() / votes.sum())
        gdf["rule_pass"] = [K.rule_pass(row, file_label, thresholds)
                            for _, row in gdf.iterrows()]
        evidence = K.group_evidence(gdf, preds, proba_tgt[idx])
        ratios = evidence["harmonic_ratio"]
        decision, new_label, reason = audit_group(
            evidence, file_label, ratios, client, args.skip_llm,
            evidence["rule_pass_rate"], conf)
        final_label = new_label if decision == "relabel" else (
            file_label if decision == "accept" else "需人工复核")
        target_rows.append({
            "group": g, "dann_label": file_label, "confidence(%)": round(conf * 100, 1),
            **{f"ratio_{c}": ratios[c] for c in K.FAULT_CLASSES},
            "dominant_label": evidence["dominant_harmonic_label"],
            "rule_pass_rate": evidence["rule_pass_rate"],
            "decision": decision, "final_label": final_label, "reason": reason,
        })
        print(f"  {g}: DANN={file_label} ({conf*100:.1f}%) -> {decision} {final_label}")

    df_target = pd.DataFrame(target_rows)
    df_target.to_csv(os.path.join(OUT_DIR, "target_group_audit.csv"),
                     index=False, encoding="utf-8-sig")
    print("\n目标域最终建议标签分布：")
    print(df_target["final_label"].value_counts().to_string())

    # ---------------- 可视化 ----------------
    plt = C.setup_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df_result))
    ax.bar(x - 0.2, df_result["group_acc"], width=0.4, label="文件级准确率")
    ax.bar(x + 0.2, df_result["coverage"], width=0.4, label="伪标签覆盖率")
    ax.set_xticks(x); ax.set_xticklabels(df_result["strategy"], rotation=10)
    ax.set_ylim(0, 1.05); ax.set_ylabel("指标值")
    ax.set_title("代理域上各策略的文件级准确率与伪标签覆盖率")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_strategy_comparison.png"), dpi=300)
    plt.close(fig)

    plot_confusion(plt, base_metrics["_y_true"], base_metrics["_pred"],
                   "基线 DANN 混淆矩阵（代理域评估池）",
                   os.path.join(OUT_DIR, "fig_confusion_baseline.png"))
    plot_confusion(plt, best["metrics"]["_y_true"], best["metrics"]["_pred"],
                   f"最优策略 {best['name']} 混淆矩阵（代理域评估池）",
                   os.path.join(OUT_DIR, "fig_confusion_best.png"))

    print(f"\n完成。结果目录：{OUT_DIR}")


if __name__ == "__main__":
    main()
