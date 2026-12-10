# -*- coding: utf-8 -*-
"""问题五：高熵目标文件的带标签案例检索与分析。"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent / "output"
CLASSES = {"B": "滚动体故障", "IR": "内圈故障", "N": "正常", "OR": "外圈故障"}
FEATURE_LABELS = {
    "RMS": "均方根", "Kurtosis": "时域峭度", "Crest_Factor": "峰值因子",
    "Skewness": "偏度", "Peak_to_Peak": "峰峰值", "WPE_Entropy": "小波包能量熵",
    **{f"A_{family}_{harmonic}": f"{harmonic}×{family}包络谱幅值"
       for family in ("BPFO", "BPFI", "BSF") for harmonic in (1, 2, 3)},
}
FEATURES = tuple(FEATURE_LABELS)
TIE_GAP = 0.25  # 两候选的逐项距离差小于等于 0.25 个源域 IQR 时记为难区分。
MECHANISM_KB = {
    "B": "滚动体局部缺陷常在滚动体自旋故障频率 BSF 附近及其倍频激发冲击；滚动体滑移和载荷调制会使峰位和幅值变化。",
    "IR": "内圈局部缺陷常在 BPFI 附近及其谐波激发冲击；内圈随轴旋转穿越载荷区，谱上可能出现以转频为间隔的边带。",
    "OR": "外圈局部缺陷常在 BPFO 附近及其谐波激发冲击；缺陷相对载荷区位置较固定，响应仍受载荷、结构共振和转速影响。",
    "N": "正常样本不应仅凭单个故障频率幅值判定；轴承结构、噪声和工况仍可在候选频带产生能量。",
    "general": "时域峭度和峰峰值描述冲击/幅值特性，小波包熵描述能量分布。频域特征对转速、轴承几何和目标/源域差异敏感。15维旧版特征中的频域量是按理论频率最近FFT频点取得的幅值，不是统计显著性。项目 common.py 的 BSF 公式包含标准滚动体自旋频率公式中的因子 2，因此不得把旧版 A_BSF_1 直接称作标准 BSF 自旋基频证据；报告保留原始特征名称并注明这一口径风险。SHAP文件若存在，仅提供跨窗口平均绝对贡献，不能给出特征推动某类别的正负方向。",
}


def vote_summary(q3, threshold):
    columns = [f"votes_{label}" for label in CLASSES]
    counts = q3[columns].to_numpy(dtype=float)
    totals = counts.sum(axis=1)
    if (not np.isfinite(counts).all() or (counts < 0).any() or not (counts == np.floor(counts)).all()
            or (totals <= 0).any() or not np.array_equal(totals, q3["n_segments"].to_numpy())):
        raise ValueError("问题三得票无效，请检查窗口数和四类得票数。")
    rows = []
    for i, (file_id, row) in enumerate(q3.iterrows()):
        p = counts[i] / totals[i]
        nonzero = p[p > 0]
        bits = float(-(nonzero * np.log2(nonzero)).sum())
        normalized = bits / np.log2(len(CLASSES))
        vote_counts = dict(zip(CLASSES, map(int, counts[i])))
        initial = row["predicted_label"]
        if initial not in vote_counts or vote_counts[initial] != max(vote_counts.values()):
            raise ValueError(f"{file_id} 的问题三初判与得票不一致。")
        ranked = sorted(CLASSES, key=lambda label: (-vote_counts[label], label != initial, label))
        rows.append({"file": file_id, "initial": initial, "counts": vote_counts, "total": int(totals[i]),
                     "entropy_bits": max(0.0, bits), "entropy_normalized": max(0.0, normalized),
                     "margin": float((sorted(p, reverse=True) + [0.0, 0.0])[0]
                                     - (sorted(p, reverse=True) + [0.0, 0.0])[1]),
                     "selected": bool(normalized >= threshold), "candidates": ranked[:2],
                     "runner_up_tied": vote_counts[ranked[1]] == vote_counts[ranked[2]]})
    return sorted(rows, key=lambda row: (-row["entropy_normalized"], row["file"]))


def load_tables():
    q3 = pd.read_csv(DATA / "q3_group_predictions.csv").set_index("group", verify_integrity=True)
    # Match the 15-feature representation actually used by the frozen Q3 DANN.
    columns = list(FEATURES)
    target = pd.read_csv(DATA / "target_features_legacy.csv")
    counts = target.groupby("group").size().sort_index()
    if not counts.equals(q3["n_segments"].sort_index()):
        raise ValueError("目标特征表与得票表的文件或窗口数不一致。")
    source = pd.read_csv(DATA / "source_features_legacy.csv")
    meta = pd.read_csv(DATA / "source_features_meta.csv")
    if not source["label"].equals(meta["label"]) or meta[["source_path", "source_file", "label"]].isna().any().any():
        raise ValueError("问题一的源域特征与元数据不一致。")
    if any(not np.isfinite(frame[columns].to_numpy()).all() for frame in (source, target)):
        raise ValueError("特征表出现缺失值或无穷值。")
    groups = source.assign(source_path=meta["source_path"]).groupby("source_path", sort=True)
    if (groups["label"].nunique() != 1).any():
        raise ValueError("同一个源域文件出现多个标签。")
    library = groups[columns].median()
    library["label"] = groups["label"].first()
    library["case"] = [f"S{i:03d}" for i in range(1, len(library) + 1)]
    shap_path = DATA / "q4_shap" / "shap_group_importance.csv"
    shap = pd.read_csv(shap_path) if shap_path.is_file() else None
    if shap is not None and not {"group", "feature", "mean_abs_shap"}.issubset(shap.columns):
        raise ValueError("问题四 SHAP 表列不完整。")
    if shap is not None and not np.isfinite(shap["mean_abs_shap"].to_numpy()).all():
        raise ValueError("问题四 SHAP 表含无效值。")
    return q3, target.groupby("group")[columns].median(), library, shap


def fixed_tools(row, target, library, scales, top_k):
    from langchain_core.tools import tool

    @tool
    def retrieve_similar_cases(category: str, k: int) -> list[dict]:
        """从当前目标文件的指定候选类中检索 k 个有标签的源域案例。"""
        pool = library[library['label'] == category].copy()
        if pool.empty or category not in row['candidates'] or k < 1:
            raise ValueError('候选类别或案例数无效')
        diff = pool[list(scales)].sub(target[list(scales)], axis=1).div(scales, axis=1)
        pool['distance'] = np.sqrt(diff.pow(2).mean(axis=1))
        return [{'case': item['case'], 'source_path': path, 'distance': float(item['distance']),
                 'features': {key: float(item[key]) for key in FEATURES}}
                for path, item in pool.sort_values(['distance', 'case']).head(k).iterrows()]

    @tool
    def compare_case_features(case_ids: dict[str, list[str]]) -> list[dict]:
        """按两组已检索的源域案例编号比较目标特征，返回逐项证据。"""
        by_id = library.set_index('case')
        groups = {label: by_id.loc[case_ids[label]] for label in row['candidates']}
        if any(group.empty or not (group['label'] == label).all() for label, group in groups.items()):
            raise ValueError('案例编号与候选类别不一致')
        return compare_features(target, groups, scales)

    trace = []
    def invoke(tool, args):
        result = tool.invoke(args)
        trace.append({'step': len(trace)+1, 'file': row['file'], 'tool': tool.name,
                      'input': args, 'output': result})
        print(f"{row['file']} {tool.name}.invoke({args}) -> " + ', '.join(
            item.get('case') or item['id'] for item in result))
        return result

    neighbors = {label: invoke(retrieve_similar_cases, {'category': label, 'k': top_k})
                 for label in row['candidates']}
    case_ids = {label: [item['case'] for item in items] for label, items in neighbors.items()}
    facts = invoke(compare_case_features, {'case_ids': case_ids})
    return {'neighbors': neighbors, 'facts': facts}, trace


def compare_features(target, groups, scales):
    candidates = list(groups)
    values = target.to_dict()
    feature_distances = {label: group[list(FEATURES)].sub(target, axis=1).abs().median()
                         for label, group in groups.items()}
    first, second = candidates
    facts = []
    for i, key in enumerate(FEATURES, 1):
        representative = {label: (groups[label][key] - values[key]).abs().idxmin()
                          for label in candidates}
        scale = scales.get(key)
        gaps = {label: float(feature_distances[label][key]) for label in candidates}
        delta = (gaps[second] - gaps[first]) / scale if scale else 0.0
        category = first if delta > TIE_GAP else second if delta < -TIE_GAP else "ambiguous"
        facts.append({"id": f"E{i:02d}", "metric": key, "category": category, "target": values[key],
                      "source_iqr": scale, "median_abs_gap": gaps, "gap_difference_iqr": abs(delta),
                      "representative": {label: {"case": item, "value": float(groups[label].at[item, key])}
                                         for label, item in representative.items()}})
    return facts


def make_chain(model_override):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda
    from langchain_core.output_parsers import JsonOutputParser
    from llm.client import LLMClient
    client = LLMClient(model=model_override)
    if not client.available():
        raise RuntimeError('请配置 LLM_API_KEY 或使用 --offline。')
    prompt = ChatPromptTemplate.from_messages([
        ('system', '根据给定案例证据撰写中文对照分析。输出一个JSON对象，以两个候选类别代码和 ambiguous 为键。'
         '每节含 ids 和 analysis，选择本节一到两个合法证据ID，若无证据则给空列表。analysis 用一句中文定性解读，'
         '不写数字、编号或频率代号，数值由程序回填。区分两类各有支持与单项难以区分。保留原始初判，'
         '不得把案例相似性解释为投票分歧的原因。SHAP绝对值仅代表重要性。'), ('human', '{data}')])
    def call(messages):
        return client.chat([{'role': 'system' if m.type == 'system' else 'user', 'content': m.content}
                            for m in messages.to_messages()], temperature=0)
    return prompt | RunnableLambda(call) | JsonOutputParser(), client.model


def validate_analysis(result, category_facts):
    if not isinstance(result, dict) or set(result) != set(category_facts):
        raise ValueError("报告缺少候选类别或难区分证据章节。")
    for category, facts in category_facts.items():
        item = result[category]
        if not isinstance(item, dict) or set(item) != {"ids", "analysis"}:
            raise ValueError("分析章节格式不符。")
        ids, text = item["ids"], item["analysis"]
        allowed = {fact["id"] for fact in facts}
        if (not isinstance(ids, list) or any(not isinstance(i, str) for i in ids)
                or len(ids) != len(set(ids)) or set(ids) - allowed
                or not (min(1, len(allowed)) <= len(ids) <= 2)):
            raise ValueError("分析引用了错误类别、重复或不存在的证据。")
        if (not isinstance(text, str) or not text.strip() or len(text) > 240
                or any(char.isdigit() or char in "\r\n<>`" for char in text)):
            raise ValueError("模型解读格式不符或包含未校验的数字。")
    return result


def retrieve_fault_knowledge(candidates):
    """Small, auditable local RAG: retrieve curated mechanism entries for Top-2 only."""
    return {"general": MECHANISM_KB["general"], **{label: MECHANISM_KB[label] for label in candidates}}


def shap_summary(shap, file_id):
    if shap is None:
        return []
    rows = shap.loc[shap["group"].astype(str) == str(file_id)].sort_values(
        ["mean_abs_shap", "feature"], ascending=[False, True]).head(5)
    return [{"feature": str(row.feature), "name": str(row.feature_cn),
             "mean_abs_shap": float(row.mean_abs_shap)} for row in rows.itertuples()]


def build_analysis(row, evidence, chain=None):
    grouped = {category: [f for f in evidence["facts"] if f["category"] == category]
               for category in (*row["candidates"], "ambiguous")}
    if chain is not None:
        data = json.dumps({'screening': row, 'evidence': evidence}, ensure_ascii=False, allow_nan=False)
        return validate_analysis(chain.invoke({'data': data}), grouped)
    return {category: {"ids": [f["id"] for f in sorted(facts, key=lambda f: f["gap_difference_iqr"],
                                                       reverse=category != "ambiguous")[:2]], "analysis": ""}
            for category, facts in grouped.items()}


def write_report(path, row, evidence, analysis, model, error):
    first, second = row["candidates"]
    facts = {fact["id"]: fact for fact in evidence["facts"]}
    votes = "，".join(f"{label} {count}/{row['total']}（{count / row['total']:.1%}）"
                     for label, count in row["counts"].items())
    lines = [f"# 目标文件 {row['file']} 的案例分析", "",
             ("高熵复核" if row["selected"] else "常规对照"), "", f"归一化信息熵 {row['entropy_normalized']:.4f}，原始信息熵 {row['entropy_bits']:.4f} bit。"
             f"问题三初判为 {row['initial']}（{CLASSES[row['initial']]}）。", "", f"得票分布为 {votes}。", "",
             f"分析方式为 {model}。" if model else "分析方式为按数值证据生成的模板。"]
    if error:
        lines += ["", f"Qwen 调用或引用校验未完成（{error}）。"]
    lines += ["", f"Top-1/Top-2 投票比例差为 {row['margin']:.4f}。"]
    if row["runner_up_tied"]:
        lines += ["", "第二候选与下一名同票，按固定类别顺序确定展示候选；存在并列。"]
    lines += ["", "## 检索到的带标签案例", "", "| 候选类 | 案例编号 | 源域文件 | 距离 |",
              "|---|---|---|---:|"]
    for label, items in evidence["neighbors"].items():
        for item in items:
            lines.append(f"| {label}（{CLASSES[label]}） | {item['case']} | `{item['source_path']}` | {item['distance']:.4f} |")
    if evidence.get("shap"):
        lines += ["", "## 问题四 SHAP 特征重要性", "",
                  "下列为预测类 SHAP 绝对值均值，只说明贡献大小，不包含正负方向，不能单独作为类别支持证据。", "",
                  "| 特征 | Mean absolute SHAP |", "|---|---:|"]
        lines += [f"| {item['name']} | {item['mean_abs_shap']:.6g} |" for item in evidence["shap"]]
    lines += ["", "## 检索到的故障机理知识", ""]
    lines += [f"- **{label}**：{text}" for label, text in evidence["knowledge"].items()]
    lines += ["", "## 候选支持证据与难区分指标"]
    for category, section in analysis.items():
        title = "难以区分的指标" if category == "ambiguous" else f"支持 {category}（{CLASSES[category]}）的指标"
        lines += ["", f"### {title}", ""]
        if section["analysis"]:
            lines += [section["analysis"], ""]
        if not section["ids"]:
            lines.append("本文件的比较指标未落入这一证据类别。")
        for key in section["ids"]:
            item = facts[key]
            name = FEATURE_LABELS[item["metric"]]
            refs = [f"{label} 案例 {ref['case']} 为 {ref['value']:.4f}"
                    for label, ref in item["representative"].items()]
            deltas = "，".join(f"{label} {item['median_abs_gap'][label]:.4f}" for label in row["candidates"])
            scale = (f"两类距离差为 {item['gap_difference_iqr']:.3f} 个源域 IQR。" if item["source_iqr"]
                     else "该指标的源域 IQR 为零，当前尺度无法用于支持任一候选。")
            lines.append(f"- {key} **{name}**。目标为 {item['target']:.4f}，{'，'.join(refs)}。两组案例的中位绝对差为 {deltas}。{scale}")
    lines += ["", "## 指标对照", "", f"| 指标 | 目标文件 | {first} 案例组中位绝对差 | {second} 案例组中位绝对差 | 证据倾向 |",
              "|---|---:|---:|---:|---|"]
    for item in evidence["facts"]:
        a, b = (item["median_abs_gap"][label] for label in row["candidates"])
        category = "难以区分" if item["category"] == "ambiguous" else item["category"]
        lines.append(f"| {item['id']} {FEATURE_LABELS[item['metric']]} | {item['target']:.4f} | {a:.4f} | {b:.4f} | {category} |")
    lines += ["", "各类中位绝对差越小，表示目标在该单项指标上与该组检索案例越接近。表中的代表案例按单项指标选取。"
              "源域工况与目标域存在差异，报告保留问题三的初判和候选类别。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    global TIE_GAP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="归一化熵筛选阈值；无目标标签时仅为可调探索阈值，默认 0.5。")
    parser.add_argument("--top-k", type=int, default=3, help="每个候选类别的检索案例数，默认 3。")
    parser.add_argument("--tie-gap", type=float, default=TIE_GAP,
                        help="特征对比中判为难区分的 IQR 标准化差阈值，默认 0.25。")
    parser.add_argument("--model", help="Qwen 模型名称，默认沿用 .env 的 LLM_MODEL。")
    parser.add_argument("--offline", action="store_true", help="根据本地证据生成模板报告。")
    parser.add_argument("--output", type=Path, default=DATA / "q5_entropy")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.top_k < 1 or args.tie_gap < 0:
        parser.error("--threshold 需在 0 到 1 之间，--top-k 为正整数，--tie-gap 非负。")
    TIE_GAP = args.tie_gap
    q3, target, library, shap = load_tables()
    raw_iqr = library[list(FEATURES)].quantile(.75) - library[list(FEATURES)].quantile(.25)
    typical = library[list(FEATURES)].median().abs().clip(lower=1.0)
    # Exclude numerical near-constants (e.g. Z-scored legacy RMS=1), not just exact zeros.
    scales = {key: float(value) for key, value in raw_iqr.items()
              if value > 1e-8 * typical[key]}
    if not scales:
        parser.error("源域特征的四分位距全部为零，无法度量相似度。")
    rows = vote_summary(q3, args.threshold)
    selected = [row for row in rows if row["selected"]]
    output = args.output / ("offline" if args.offline else "qwen")
    output.mkdir(parents=True, exist_ok=True)
    chain = model = None
    if rows and not args.offline:
        chain, model = make_chain(args.model)
    (output / "settings.json").write_text(json.dumps({"threshold": args.threshold, "top_k": args.top_k, "tie_gap": args.tie_gap}), encoding="utf-8")
    failures = 0
    for row in rows:
        evidence, audit = fixed_tools(row, target.loc[row['file']], library, scales, args.top_k)
        evidence['shap'] = shap_summary(shap, row['file'])
        evidence['knowledge'] = retrieve_fault_knowledge(row['candidates'])
        error = ''
        try:
            analysis = build_analysis(row, evidence, chain)
        except Exception as exc:
            if chain is None:
                raise
            failures += 1
            error = type(exc).__name__
            analysis = build_analysis(row, evidence)
        filename = f"case_{row['file']}.md"
        write_report(output / filename, row, evidence, analysis, None if error else model, error)
        row.update(report=filename, analysis_source=model if model and not error else "template",
                   analysis_error=error, tool_calls=audit, evidence=evidence, analysis=analysis)
        (output / f"tool_calls_{row['file']}.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{row['file']} H={row['entropy_normalized']:.4f} {row['candidates']} {row['analysis_source']}", flush=True)
    # Export compact screening table separately from verbose per-file evidence.
    screen = [{key: row[key] for key in ("file", "initial", "counts", "total", "entropy_bits",
                                          "entropy_normalized", "margin", "selected", "candidates", "runner_up_tied")}
              for row in rows]
    pd.DataFrame([{**row, "counts": json.dumps(row["counts"], ensure_ascii=False),
                   "candidates": "/".join(row["candidates"])} for row in screen]).to_csv(
        output / "entropy_screening.csv", index=False, encoding="utf-8-sig")
    (output / "evidence.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    threshold_sensitivity = [sum(row["entropy_normalized"] >= cutoff for row in rows)
                             for cutoff in (0.4, 0.5, 0.6)]
    index = ["# 问题五 全部目标文件案例分析", "",
             r"以窗口得票占比 $p_c=v_c/\sum_j v_j$ 计算 $H=-\sum_{p_c>0}p_c\log_2 p_c$。"
             r"四类最大熵为 2 bit，归一化值为 $H/2$。", "",
             f"当前探索性阈值为 H_norm ≥ {args.threshold:g}，A–P 共 {len(rows)} 个文件，全部生成报告，其中 {len(selected)} 个标记为高熵复核。"
             "目标域无真实标签，阈值尚不能由目标错误率校准；应对照有标签的跨工况代理验证集调参。"
             f"目标文件的阈值敏感性：0.4/0.5/0.6 分别筛出 {threshold_sensitivity[0]}/{threshold_sensitivity[1]}/{threshold_sensitivity[2]} 个。", "",
             f"案例库含 {len(library)} 个带标签源域文件。每个文件用与 DANN 相同的 15 维旧版特征的窗口中位数表示。"
             f"距离为特征差除以源域文件级 IQR 后的均方根；对每个候选类分别检索最多 {args.top_k} 个案例。", "",
             "使用源域 IQR 做稳健尺度化，减少量纲差异；目标域不参与尺度拟合。SHAP 使用问题四已保存的预测类 mean absolute SHAP。", "",
             "每个文件按固定顺序调用 LangChain 工具：分别检索两个候选类，再比较特征。工具输入输出记录在 tool_calls_*.json。", "",
             f"对每个指标，计算目标与各类检索案例的中位绝对差。两候选的中位绝对差相差超过 {TIE_GAP:g} 个源域 IQR 时，"
             "该指标的证据偏向距离更小的候选。其余指标在这组案例中标记为难以区分。", "",
             "| 文件 | 熵（bit） | 归一化熵 | Top-1/Top-2 Margin | 候选类别 | 报告 |",
             "|---|---:|---:|---:|---|---|"]
    for row in rows:
        report = f"[逐文件分析]({row['report']})"
        index.append(f"| {row['file']} | {row['entropy_bits']:.4f} | {row['entropy_normalized']:.4f} | {row['margin']:.4f} | {' / '.join(row['candidates'])} | {report} |")
    (output / "report_index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"输出目录 {output}")
    if failures:
        print(f"{failures} 个文件的 Qwen 分析未通过，共输出 {len(rows)} 份报告。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
