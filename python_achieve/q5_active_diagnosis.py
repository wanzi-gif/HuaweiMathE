# -*- coding: utf-8 -*-
"""问题五：预算内主动诊断。LangChain 负责选工具，Python 循环负责执行。"""

import argparse
import itertools
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import signal
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

import common as C

LABELS = tuple(C.CLASS_NAMES)
FAULTS = {"B": "BSF", "IR": "BPFI", "OR": "BPFO"}
TOOLS = {
    "long_envelope": "长窗包络谱。比较 BSF、2×BSF、BPFI、BPFO 及其谐波的候选峰、频率偏差和局部峰噪比。",
    "sideband_check": "校验内圈的转频边带、滚动体的 2×BSF，并复查外圈的 BPFO 谐波。",
    "temporal_stability": "分割不重叠时间片，检查三类候选峰是否重复出现。",
}
TOOL_COST = 2
COST_WEIGHT = 0.05
SOURCE_LOAD = 2
PROXY_LOAD = 3
REVIEW = "REVIEW"
PROTOCOL = "grouped_load2_to_load3_v1"
DATA = Path(C.OUTPUT_DIR)
DEFAULT_OUTPUT = DATA / "q5_active"
KNOWLEDGE = (
    "B 对应滚动体，检查 BSF 及 2×BSF；IR 对应内圈，检查 BPFI 及转频边带；"
    "OR 对应外圈，检查 BPFO 及谐波。N 表示正常。相对谐波占比不能单独证明正常或故障。"
)


@dataclass
class Case:
    file_id: str
    path: Path
    votes: dict
    ratios: dict
    rpm: float
    fs: int
    sensor: str
    target: bool = False
    truth: str = ""

    @property
    def bearing(self):
        return C.TARGET_BEARING if self.target else C.BEARING[self.sensor]

    def load_signal(self):
        if self.target:
            return C.load_target_signal(str(self.path))
        return C.load_source_signal(str(self.path), self.sensor)[0]


def envelope_spectrum(x, fs):
    """带通、Hilbert 包络、去均值和加窗，使用实际采样率。"""
    sos = signal.butter(4, (2000, min(15000, 0.45 * fs)), fs=fs,
                        btype="bandpass", output="sos")
    envelope = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
    spectrum = np.abs(np.fft.rfft((envelope - envelope.mean()) * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / fs), spectrum


def local_peak(spectrum, expected_hz):
    freq, amp = spectrum
    width = max(1.1 * freq[1], 0.03 * expected_hz)
    distance = np.abs(freq - expected_hz)
    band = np.flatnonzero((distance <= width) & (freq > 0))
    background = amp[(distance > width) & (distance <= max(5 * width, 8 * freq[1])) & (freq > 0)]
    if not len(band) or not len(background):
        return None
    peak = band[np.argmax(amp[band])]
    noise = max(float(np.median(background)), float(np.max(amp)) * 1e-8, 1e-12)
    db = 20 * np.log10(max(float(amp[peak]), 1e-12) / noise)
    return {"expected_hz": round(expected_hz, 2), "peak_hz": round(float(freq[peak]), 2),
            "offset_hz": round(float(freq[peak] - expected_hz), 2), "peak_to_noise_db": round(float(db), 2)}


def compute_tool(tool, case, x):
    if not np.isfinite(case.rpm) or case.rpm <= 0:
        return {"available": False, "reason": "missing_rpm", "scores": {}}
    if not np.isfinite(x).all() or len(x) < case.fs or np.ptp(x) == 0:
        return {"available": False, "reason": "invalid_or_short_signal", "scores": {}}
    fc = C.fault_frequencies(case.rpm, case.bearing)
    # Q1/Q3 的 BSF 频率采用双倍口径。Q5 明确区分自旋基频和 2×BSF。
    fc["BSF"] /= 2.0
    fr = case.rpm / 60.0
    expected = {
        "B": [fc["BSF"], 2 * fc["BSF"]],
        "IR": [fc["BPFI"], 2 * fc["BPFI"]],
        "OR": [fc["BPFO"], 2 * fc["BPFO"]],
    }
    if tool == "temporal_stability":
        n_blocks = min(8, len(x) // (case.fs // 2))
        spectra = [envelope_spectrum(chunk, case.fs) for chunk in np.array_split(x, n_blocks)]
        hits = {label: [max((peak["peak_to_noise_db"] for hz in centers
                            if (peak := local_peak(spectrum, hz)) is not None), default=0) >= 8
                        for spectrum in spectra] for label, centers in expected.items()}
        return {"available": True, "scores": {label: float(np.mean(found)) for label, found in hits.items()},
                "details": {"blocks": n_blocks, "hits": {k: int(sum(v)) for k, v in hits.items()},
                            "minimum_peak_to_noise_db": 8}}

    size = min(len(x), (4 if tool == "sideband_check" else 2) * case.fs)
    offset = (len(x) - size) // 2
    spectrum = envelope_spectrum(x[offset:offset + size], case.fs)
    if tool == "sideband_check":
        df = spectrum[0][1]
        tolerance = lambda hz: max(1.1 * df, 0.03 * hz)
        bpf = fc["BPFI"]
        left, right = bpf - fr, bpf + fr
        if min(fr - tolerance(center) - tolerance(bpf) for center in (left, right)) <= 0:
            return {"available": False, "reason": "sidebands_unresolved", "scores": {}}
        expected = {"B": [2 * fc["BSF"]], "IR": [left, bpf, right], "OR": expected["OR"]}
    details = {label: [peak for hz in centers if (peak := local_peak(spectrum, hz)) is not None]
               for label, centers in expected.items()}
    if any(not peaks for peaks in details.values()):
        return {"available": False, "reason": "candidate_band_unresolved", "scores": {}}
    # IR 的边带分数要求三个峰均有支持，避免只靠中心峰确认边带。
    scores = {}
    for label, peaks in details.items():
        strengths = [p["peak_to_noise_db"] for p in peaks]
        strength = min(strengths) if tool == "sideband_check" and label == "IR" else max(strengths)
        scores[label] = float(np.clip(strength, 0, 30) / 30)
    return {"available": True, "scores": scores, "details": details,
            "resolution_hz": round(float(spectrum[0][1]), 4)}


def fusion_features(case, evidence):
    values = [case.votes[label] for label in LABELS] + [case.ratios[label] for label in FAULTS]
    for name in TOOLS:
        result = evidence.get(name, {})
        values.append(float(result.get("available", False)))
        values.extend(result.get("scores", {}).get(label, 0.0) for label in FAULTS)
    return values


def fit_fusion(cases):
    features, labels, weights = [], [], []
    for case in cases:
        x = case.load_signal()
        full = {tool: compute_tool(tool, case, x) for tool in TOOLS}
        subsets = [subset for n in range(len(TOOLS) + 1) for subset in itertools.combinations(TOOLS, n)]
        for subset in subsets:
            features.append(fusion_features(case, {k: full[k] for k in subset}))
            labels.append(case.truth)
            weights.append(1.0 / len(subsets))
    fitted = LogisticRegression(C=2.0, max_iter=1000).fit(features, labels, sample_weight=weights)
    return {"protocol": PROTOCOL, "classes": fitted.classes_.tolist(),
            "coefficients": fitted.coef_.tolist(), "intercept": fitted.intercept_.tolist()}


def class_probabilities(fusion, case, evidence):
    logits = np.asarray(fusion["coefficients"]) @ fusion_features(case, evidence) + fusion["intercept"]
    return dict(zip(fusion["classes"], map(float, softmax(logits))))


def loss(truth, prediction, review_cost):
    if prediction == REVIEW:
        return review_cost
    if prediction == truth:
        return 0.0
    if prediction == "N":
        return 5.0
    return 2.0 if truth == "N" else 1.0


def rule_tool(state):
    eligible = state["eligible_tools"]
    votes = state["initial_votes"]
    ratios = state["initial_harmonic_ratio"]
    mechanistic = max(ratios, key=ratios.get)
    initial_label = max(votes, key=votes.get)
    if "long_envelope" in eligible and not state["evidence"]:
        return "long_envelope"
    long_result = state["evidence"].get("long_envelope", {}).get("scores", {})
    strong = sum(score >= 8 / 30 for score in long_result.values())
    if strong >= 2 or (not long_result and initial_label != mechanistic):
        preference = ("sideband_check", "temporal_stability", "long_envelope")
    else:
        preference = ("temporal_stability", "sideband_check", "long_envelope")
    return next(name for name in preference if name in eligible)


def langchain_selector(chat_model=None):
    try:
        from langchain_core.output_parsers import JsonOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableLambda
    except ImportError as exc:
        raise RuntimeError("LLM 模式需要 Python 3.10+ 和 langchain-core。请运行 python -m pip install langchain-core。") from exc

    if chat_model is None:
        from llm.client import LLMClient, load_env

        load_env()
        client = LLMClient(model=os.getenv("LLM_MODEL") or "Qwen/Qwen3-8B", timeout=12)
        if not client.available():
            raise ValueError("请在 python_achieve/.env 中配置 LLM_API_KEY。")

        def call_qwen(prompt):
            messages = [{"role": "system" if item.type == "system" else "user", "content": item.content}
                        for item in prompt.messages]
            return client.chat(messages, temperature=0, max_tokens=256)

        chat_model = RunnableLambda(call_qwen)

    template = ChatPromptTemplate.from_messages([
        ("system", "你选择下一项轴承信号检验。" + KNOWLEDGE +
         '根据已有证据，从 eligible_tools 中选且只选一项，输出 JSON 对象 {{"tool":"工具名"}}。'),
        ("human", "{state}"),
    ])
    chain = template | chat_model | JsonOutputParser()

    def choose(state):
        obj = chain.invoke({"state": json.dumps(state, ensure_ascii=False, allow_nan=False)})
        if not isinstance(obj, dict) or set(obj) != {"tool"} or not isinstance(obj["tool"], str):
            raise ValueError("工具输出不符合约定。")
        return obj["tool"]

    return choose


def diagnose(case, fusion, budget, review_cost, selector, policy):
    evidence, trace = {}, []
    remaining = budget
    x = None
    while True:
        probabilities = class_probabilities(fusion, case, evidence)
        risks = {label: sum(p * loss(truth, label, review_cost) for truth, p in probabilities.items())
                 for label in LABELS}
        best = min(risks, key=risks.get)
        eligible = {tool: description for tool, description in TOOLS.items()
                    if tool not in evidence and remaining >= TOOL_COST}
        if risks[best] <= review_cost:
            decision, reason = best, "risk_within_review_cost"
            break
        if not eligible:
            decision = REVIEW
            reason = "budget_exhausted" if remaining < TOOL_COST else "all_tools_attempted"
            break
        state = {"initial_votes": case.votes, "initial_harmonic_ratio": case.ratios,
                 "rpm": round(case.rpm, 2) if np.isfinite(case.rpm) else None,
                 "rpm_and_geometry_assumed": case.target, "probabilities": probabilities,
                 "evidence": evidence, "eligible_tools": eligible, "remaining_budget": remaining}
        t0 = perf_counter()
        fallback = ""
        # 只有一项工具时，执行同一动作即可。LLM 调用仅发生在有选择的步骤。
        request = policy == "llm" and len(eligible) > 1
        if len(eligible) == 1:
            choice = next(iter(eligible))
        else:
            try:
                choice = selector(state)
                if choice not in eligible:
                    raise ValueError("工具不在可用范围。")
            except Exception as exc:
                if policy != "llm":
                    raise
                choice, fallback = rule_tool(state), type(exc).__name__
        policy_seconds = perf_counter() - t0
        t0 = perf_counter()
        if x is None:
            x = case.load_signal()
        result = compute_tool(choice, case, x)
        remaining -= TOOL_COST
        evidence[choice] = result
        trace.append({"tool": choice, "cost": TOOL_COST, "remaining_budget": remaining,
                      "policy_llm_requested": request, "fallback": fallback,
                      "policy_seconds": round(policy_seconds, 4), "tool_seconds": round(perf_counter() - t0, 4),
                      "evidence": result})
    row = {"file_id": case.file_id, "policy": policy, "budget": budget, "decision": decision,
           "initial_label": max(case.votes, key=case.votes.get), "min_diagnostic_risk": risks[best],
           "spent": budget - remaining, "n_tools": len(trace), "stop_reason": reason,
           "llm_requests": sum(step["policy_llm_requested"] for step in trace),
           "llm_fallbacks": sum(bool(step["fallback"]) for step in trace),
           **{f"p_{label}": probabilities[label] for label in LABELS}}
    if case.truth:
        row["truth"] = case.truth
        row["decision_loss"] = loss(case.truth, decision, review_cost)
        row["total_loss"] = row["decision_loss"] + COST_WEIGHT * row["spent"]
    return row, trace


def ratio_means(rows):
    return {label: float(rows[f"R_{frequency}"].mean()) for label, frequency in FAULTS.items()}


def target_cases():
    initial = pd.read_csv(DATA / "q3_group_predictions.csv").set_index("group", verify_integrity=True)
    features = pd.read_csv(DATA / "target_features.csv").groupby("group")
    paths = sorted(Path(C.TARGET_ROOT).glob("*.mat"))
    if not paths or set(initial.index) != {path.stem for path in paths} or set(features.groups) != set(initial.index):
        raise ValueError("目标文件、问题一特征和问题三预测分组不一致，请检查现有产物。")
    for path in paths:
        group = path.stem
        counts = initial.loc[group, [f"votes_{label}" for label in LABELS]].to_numpy(dtype=float)
        rows = features.get_group(group)
        if len(rows) != counts.sum() or (counts < 0).any() or not np.isfinite(counts).all():
            raise ValueError(f"目标文件 {group} 的得票数与特征窗口数不一致。")
        yield Case(group, path, dict(zip(LABELS, map(float, counts / counts.sum()))), ratio_means(rows),
                   C.CFG["TARGET_RPM"], C.CFG["TARGET_SR"], "DE", target=True)


def split_proxy(files):
    parsed = files["source_file"].str.extract(r"(?i)^(.+)_([0-3])(?:_?\(\d+(?:\.\d+)?rpm\))?\.mat$")
    if parsed.isna().any().any():
        raise ValueError("部分源文件名称无法解析配置和载荷。")
    files = files.copy()
    files["configuration"] = parsed[0].str.upper()
    files["load"] = parsed[1].astype(int)
    files["split"] = "unused"
    rng = np.random.default_rng(42)
    for label in FAULTS:
        subset = files[(files["label"] == label) & (files["load"] == PROXY_LOAD)]
        # 每类保留独立配置用于融合拟合和最终测试，允许相同配置有多个采样率或测点。
        eligible = sorted(subset["configuration"].value_counts().loc[lambda s: s >= 2].index)
        if len(eligible) < 2 or subset["configuration"].nunique() < 3:
            raise ValueError(f"类别 {label} 的独立配置不足。")
        calib, test = rng.permutation(eligible)[:2]
        training = (files["label"] == label) & ~files["configuration"].isin([calib, test])
        files.loc[training & (files["load"] == SOURCE_LOAD), "split"] = "dann_train"
        files.loc[training & (files["load"] == PROXY_LOAD), "split"] = "dann_adapt"
        files.loc[(files["configuration"] == calib) & (files["load"] == PROXY_LOAD), "split"] = "fusion_fit"
        files.loc[(files["configuration"] == test) & (files["load"] == PROXY_LOAD), "split"] = "test"
    # 每个正常载荷只有一份文件。N_1 用于拟合融合层，N_3 用于代理测试。
    normal = files["label"] == "N"
    files.loc[normal & files["load"].isin([0, SOURCE_LOAD]), "split"] = "dann_train"
    files.loc[normal & (files["load"] == 1), "split"] = "fusion_fit"
    files.loc[normal & (files["load"] == PROXY_LOAD), "split"] = "test"
    return files


def build_proxy():
    import torch
    import q3_transfer_diagnosis as Q3

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    meta = pd.read_csv(DATA / "source_features_meta.csv")
    legacy = pd.read_csv(DATA / "source_features_legacy.csv")
    current = pd.read_csv(DATA / "source_features.csv")
    # Skewness is invariant to Q1 window centering and scaling, up to numerical error.
    common_features = ["Skewness"]
    if (not meta["label"].equals(legacy["label"]) or not meta["label"].equals(current["label"])
            or not np.allclose(legacy[common_features], current[common_features], atol=1e-6)):
        raise ValueError("源域元数据及两份特征表的窗口顺序不一致，请重跑问题一。")
    files = split_proxy(meta.drop_duplicates("source_path").set_index("source_path"))
    split = meta["source_path"].map(files["split"])
    X = legacy[C.FEATURE_NAMES_LEGACY].to_numpy(dtype=np.float32)
    y = meta["label"].map(C.LABEL_ENCODE).to_numpy()
    fit = (split == "dann_train").to_numpy()
    adapt = (split == "dann_adapt").to_numpy()
    if set(y[fit]) != set(C.LABEL_ENCODE.values()) or not adapt.any():
        raise ValueError("DANN 源域训练缺少类别或无标签适应集为空。")
    # Q3 的 DANN 训练入口。拟合、适应阶段只看到指定训练组。
    model, _, scaler, _ = Q3.train_dann(X[fit], y[fit], X[adapt], epochs=60, pretrain_epochs=10,
                                       target_norm=False)
    cohorts = {"fusion_fit": [], "test": []}
    for partition in cohorts:
        groups = files[files["split"] == partition]
        for i, (source_path, row) in enumerate(groups.iterrows(), start=1):
            mask = meta["source_path"].eq(source_path).to_numpy()
            probs = Q3.predict_proba(model, scaler, X[mask])
            votes = np.bincount(probs.argmax(axis=1), minlength=len(LABELS)) / len(probs)
            path = Path(C.SOURCE_ROOT) / Path(source_path.replace("\\", "/"))
            fs = 48000 if "48khz" in source_path.lower() else 12000
            cohorts[partition].append(Case(f"{partition}_{i:02d}", path,
                                           dict(zip(LABELS, map(float, votes))), ratio_means(current[mask]),
                                           float(row["rpm"]), fs, row["sensor"], truth=row["label"]))
        files.loc[groups.index, "case_id"] = [case.file_id for case in cohorts[partition]]
    return fit_fusion(cohorts["fusion_fit"]), cohorts["test"], files


def summarize(frame):
    reports = []
    for (policy, budget), rows in frame.groupby(["policy", "budget"], sort=False):
        accepted = rows[rows["decision"] != REVIEW]
        report = {"policy": policy, "budget": budget, "files": len(rows),
                  "coverage": len(accepted) / len(rows), "reviewed": len(rows) - len(accepted),
                  "mean_tool_cost": rows["spent"].mean(), "llm_requests": int(rows["llm_requests"].sum()),
                  "llm_fallbacks": int(rows["llm_fallbacks"].sum())}
        if "truth" in rows:
            errors = int((accepted["decision"] != accepted["truth"]).sum())
            report.update(auto_errors=errors, auto_error_rate=errors / len(accepted) if len(accepted) else np.nan,
                          missed_faults=int(((rows["truth"] != "N") & (rows["decision"] == "N")).sum()),
                          mean_total_loss=rows["total_loss"].mean(),
                          **{f"support_{label}": int((rows["truth"] == label).sum()) for label in LABELS})
        reports.append(report)
    return pd.DataFrame(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("target", "proxy"), default="target")
    parser.add_argument("--policy", choices=("direct", "fixed", "rule", "llm", "compare"), default="rule",
                        help="compare 同时运行 direct、fixed、rule、llm，会调用在线模型。")
    parser.add_argument("--budget", type=int, nargs="+", default=[4], help="可输入多个预算，例如 --budget 0 2 4 6。")
    parser.add_argument("--review-cost", type=float, default=0.6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.budget) < 0 or not np.isfinite(args.review_cost) or args.review_cost < 0:
        parser.error("预算和人工复核损失必须是非负有限数。")
    policies = ("direct", "fixed", "rule", "llm") if args.policy == "compare" else (args.policy,)
    selectors = {"direct": rule_tool, "rule": rule_tool,
                 "fixed": lambda state: next(iter(state["eligible_tools"]))}
    if "llm" in policies and max(args.budget) >= TOOL_COST:
        try:
            selectors["llm"] = langchain_selector()
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    else:
        selectors["llm"] = rule_tool
    args.output.mkdir(parents=True, exist_ok=True)
    fusion_path = args.output / "proxy_fusion.json"
    if args.dataset == "proxy":
        fusion, cases, files = build_proxy()
        fusion_path.write_text(json.dumps(fusion, ensure_ascii=False, indent=2), encoding="utf-8")
        files.to_csv(args.output / "proxy_split.csv", encoding="utf-8-sig")
    else:
        if not fusion_path.is_file():
            parser.error("找不到融合模型，请先用相同 --output 和 --dataset proxy 运行一次。")
        fusion = json.loads(fusion_path.read_text(encoding="utf-8"))
        if fusion.get("protocol") != PROTOCOL or set(fusion["classes"]) != set(LABELS):
            parser.error("融合模型与当前流程不匹配，请先重新运行 --dataset proxy。")
        cases = list(target_cases())
    rows, traces = [], []
    for policy in policies:
        budgets = [0] if policy == "direct" else sorted(set(args.budget))
        for budget in budgets:
            for case in cases:
                row, trace = diagnose(case, fusion, budget, args.review_cost, selectors[policy], policy)
                rows.append(row)
                traces.append({"file_id": case.file_id, "policy": policy, "budget": budget, "steps": trace})
    stem = args.output / f"{args.dataset}_{args.policy}"
    frame = pd.DataFrame(rows)
    frame.to_csv(str(stem) + "_diagnoses.csv", index=False, encoding="utf-8-sig")
    summary = summarize(frame)
    summary.to_csv(str(stem) + "_summary.csv", index=False, encoding="utf-8-sig")
    with open(str(stem) + "_trace.jsonl", "w", encoding="utf-8") as f:
        for item in traces:
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    print(summary.to_string(index=False))
    print(f"输出目录 {args.output}")


if __name__ == "__main__":
    main()
