# -*- coding: utf-8 -*-
"""问题五证据数据层：加载离线证据，并提供确定性本地问答。

在线 LLM 对话由 webapp/backend/main.py 的 run_react（LangChain tool calling）负责；
本模块只做三件事：加载证据数据、提供本地关键词问答、为统一后端提供数据访问。
"""
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from llm.client import LLMClient  # noqa: E402

OUT = ROOT / "output"
Q5_DIR = OUT / "q5_entropy" / "offline"
CLASSES = {"B": "滚动体故障", "IR": "内圈故障", "N": "正常", "OR": "外圈故障"}
MECHANISM = {
    "B": "滚动体局部缺陷常在 BSF 及其倍频激发冲击；滚动体滑移和载荷调制会使峰位和幅值变化。",
    "IR": "内圈局部缺陷常在 BPFI 及其谐波激发冲击；内圈随轴旋转穿越载荷区，谱上可能出现以转频为间隔的边带。",
    "OR": "外圈局部缺陷常在 BPFO 及其谐波激发冲击；缺陷相对载荷区位置较固定，响应仍受载荷、结构共振和转速影响。",
    "N": "正常样本不应仅凭单个故障频率幅值判定；轴承结构、噪声和工况仍可在候选频带产生能量。",
    "general": "时域峭度和峰峰值描述冲击/幅值特性，小波包熵描述能量分布；频域特征对转速、轴承几何和目标/源域差异敏感。SHAP 绝对值只表示贡献大小，不表示方向。",
}


def _load_evidence():
    path = Q5_DIR / "evidence.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    return {str(row["file"]): row for row in rows}


def _load_predictions():
    path = OUT / "q3_group_predictions.csv"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["group"]: row for row in csv.DictReader(f)}


def _load_shap():
    path = OUT / "q4_shap" / "shap_group_importance.csv"
    if not path.exists():
        return {}
    grouped = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                value = float(row["mean_abs_shap"])
            except (KeyError, TypeError, ValueError):
                continue
            grouped.setdefault(row["group"], []).append({
                "feature": row.get("feature", ""),
                "name": row.get("feature_cn", row.get("feature", "")),
                "mean_abs_shap": value,
            })
    for rows in grouped.values():
        rows.sort(key=lambda item: -item["mean_abs_shap"])
    return grouped


def _load_reports():
    if not Q5_DIR.exists():
        return {}
    reports = {}
    for path in Q5_DIR.glob("case_*.md"):
        reports[path.stem.replace("case_", "")] = path.read_text(encoding="utf-8")
    return reports


EVIDENCE = _load_evidence()
PREDICTIONS = _load_predictions()
SHAP = _load_shap()
REPORTS = _load_reports()


def _case_blocks(item):
    blocks = []
    for call in item.get("tool_calls", []):
        if call.get("tool") != "retrieve_similar_cases":
            continue
        category = call.get("input", {}).get("category", "?")
        items = call.get("output", [])[:3]
        lines = [f"- 候选 {category}（{CLASSES.get(category, category)}）："]
        for case in items:
            lines.append(
                f"  - {case.get('case', '?')} {case.get('source_path', '?')} "
                f"距离 {float(case.get('distance', 0)):.4f}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks) if blocks else "无"


def _report_excerpt(file, limit=1200):
    text = REPORTS.get(file, "").strip()
    return text[:limit] if text else "无"


def _high_entropy_answer():
    rows = [item for item in EVIDENCE.values() if item.get("selected")]
    rows.sort(key=lambda item: -float(item.get("entropy_normalized", 0)))
    if not rows:
        return "当前没有标记为高熵的文件。"
    lines = ["当前高熵复核队列（按归一化熵降序）[E0]："]
    for item in rows:
        lines.append(
            f"- {item['file']}：熵 {float(item.get('entropy_normalized', 0)):.4f}，"
            f"初判 {item.get('initial')}，候选 {'/'.join(item.get('candidates', []))}，"
            f"margin {float(item.get('margin', 0)):.4f}")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _get_client():
    return LLMClient()


def answer_question(file, question, history=None):
    """本地证据问答；在线 LLM 回答由 webapp/backend/main.py 的 run_react 负责。"""
    file = (file or "").strip()
    question = (question or "").strip()
    if file not in EVIDENCE:
        raise ValueError(f"未知文件：{file}")
    if not question:
        raise ValueError("问题不能为空")
    if len(question) > 500:
        raise ValueError("问题过长，请控制在 500 字以内")

    if ("哪些文件" in question or "复核队列" in question
            or ("高熵" in question and "文件" in question and "为什么" not in question)):
        return {
            "answer": _high_entropy_answer(),
            "citations": ["E0"],
            "mode": "template",
            "model": "",
        }

    from webapp.backend.evidence_agent import local_answer
    return local_answer(EVIDENCE[file], question)
