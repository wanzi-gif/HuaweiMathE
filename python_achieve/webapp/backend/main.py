# -*- coding: utf-8 -*-
"""统一 MVP 后端：只读分析 + Q5 对话 + 任务队列。"""
import csv
import json
import math
import re
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from langchain_core.tools import tool
from pydantic import BaseModel

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

import q5_chat_server as q5  # noqa: E402
from webapp.backend import jobs  # noqa: E402
from webapp.backend.react_agent import run_react  # noqa: E402

OUT = CODE / "output"
DIST = CODE / "webapp" / "frontend" / "dist"
UPLOAD_DIR = OUT / "uploads"
PREDICT_SCRIPT = CODE / "webapp" / "backend" / "predict_upload.py"
CLASSES = q5.CLASSES
DEMO_FILES = ("A", "B", "C", "D", "E")

# 域外问题拦截：命中话题词且不含领域词时直接拒答，不进入工具调用链路
OFFTOPIC_WORDS = ("天气", "气温", "下雨", "新闻", "股票", "汇率", "翻译",
                  "诗", "笑话", "故事", "你是谁", "几点了", "唱首歌")
DOMAIN_WORDS = ("轴承", "故障", "诊断", "振动", "熵", "得票", "窗口", "案例",
                "相似", "特征", "shap", "预测", "复核", "报告", "内圈",
                "外圈", "滚动体", "机理", "包络", "谐波")
OFFTOPIC_ANSWER = ("该问题不在轴承诊断复核范围内。可以问：这个文件为什么是高熵、"
                   "有哪些相似案例、SHAP 依据是什么，或生成复核意见。")


def _offtopic(question):
    text = (question or "").lower()
    if not any(word in text for word in OFFTOPIC_WORDS):
        return False
    return not any(word in text for word in DOMAIN_WORDS)


@asynccontextmanager
async def lifespan(_app):
    jobs.init_db()
    jobs.start_worker()
    yield


app = FastAPI(title="轴承故障诊断工作台", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _line_count(path):
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return max(0, sum(1 for _ in f) - 1)


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _q2_metrics():
    rows = []
    for row in _read_csv(OUT / "q2_metrics.csv"):
        rows.append({
            "model": row.get("模型", ""),
            "accuracy": _float(row.get("准确率")),
            "precision": _float(row.get("精确率(macro)")),
            "recall": _float(row.get("召回率(macro)")),
            "f1": _float(row.get("F1(macro)")),
        })
    return rows


def _q3_groups(demo=False):
    rows = []
    for row in _read_csv(OUT / "q3_group_predictions.csv"):
        if demo and row.get("group") not in DEMO_FILES:
            continue
        votes = {label: _int(row.get(f"votes_{label}")) for label in ("B", "IR", "N", "OR")}
        total = sum(votes.values()) or 1
        probs = [value / total for value in votes.values() if value > 0]
        entropy = -sum(p * math.log2(p) for p in probs)
        ordered = sorted(votes.values(), reverse=True)
        margin = (ordered[0] - ordered[1]) / total if len(ordered) > 1 else 0.0
        item = q5.EVIDENCE.get(row.get("group", ""), {})
        rows.append({
            "group": row.get("group", ""),
            "n_segments": _int(row.get("n_segments")),
            "predicted_label": row.get("predicted_label", ""),
            "confidence": _float(row.get("confidence(%)")),
            "votes": votes,
            "entropy": entropy,
            "entropy_norm": entropy / 2.0,
            "margin": margin,
            "selected": bool(item.get("selected")),
        })
    if demo:
        rows.sort(key=lambda item: item["group"])
    else:
        rows.sort(key=lambda item: -item["entropy_norm"])
    return rows


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "q5_files": len(q5.EVIDENCE),
        "llm_configured": q5._get_client().available(),
        "frontend_built": DIST.exists(),
    }


@app.get("/api/overview")
def overview(demo: bool = False):
    q2 = _q2_metrics()
    best_q2 = max(q2, key=lambda item: item["accuracy"]) if q2 else None
    try:
        q3_meta = json.loads((OUT / "q3_best_meta.json").read_text(encoding="utf-8"))
    except Exception:
        q3_meta = {}
    evidence = [item for file, item in q5.EVIDENCE.items() if not demo or file in DEMO_FILES]
    high = sum(1 for item in evidence if item.get("selected"))
    demo_groups = _q3_groups(demo=True) if demo else []
    source_files = len({
        row.get("source_path") for row in _read_csv(OUT / "source_features_meta.csv")
        if row.get("source_path")})
    return {
        "source_segments": _line_count(OUT / "source_features.csv"),
        "target_segments": (sum(row["n_segments"] for row in demo_groups) if demo
                            else _line_count(OUT / "target_features.csv")),
        "source_files": source_files,
        "target_files": len(demo_groups) if demo else len(q5.EVIDENCE),
        "q2_best": best_q2,
        "q2_metrics": q2,
        "q3_best_percentile": q3_meta.get("best_percentile"),
        "q3_selected": q3_meta.get("n_selected"),
        "high_entropy": high,
        "q5_files": len(evidence),
    }


@app.get("/api/q2/metrics")
def q2_metrics():
    return _q2_metrics()


@app.get("/api/q3/groups")
def q3_groups(demo: bool = False):
    return _q3_groups(demo)


@app.get("/api/q3/percentiles")
def q3_percentiles():
    rows = []
    for row in _read_csv(OUT / "q3_percentile_search.csv"):
        rows.append({
            "percentile": _int(row.get("percentile")),
            "n_selected": _int(row.get("n_selected")),
            "confidence": _float(row.get("confidence")),
            "votes": {label: _int(row.get(f"votes_{label}")) for label in ("B", "IR", "N", "OR")},
        })
    return rows


@app.get("/api/q5/files")
def q5_files(demo: bool = False):
    rows = []
    for file, item in q5.EVIDENCE.items():
        if demo and file not in DEMO_FILES:
            continue
        rows.append({
            "file": item["file"],
            "initial": item.get("initial"),
            "entropy": item.get("entropy_bits"),
            "entropy_norm": item.get("entropy_normalized"),
            "margin": item.get("margin"),
            "selected": item.get("selected"),
            "candidates": item.get("candidates", []),
            "counts": item.get("counts", {}),
            "total": item.get("total"),
        })
    if demo:
        rows.sort(key=lambda row: row["file"])
    else:
        rows.sort(key=lambda row: -_float(row.get("entropy_norm")))
    return rows


@app.get("/api/q5/files/{file}")
def q5_detail(file: str):
    if file not in q5.EVIDENCE:
        raise HTTPException(404, f"未知文件：{file}")
    item = q5.EVIDENCE[file]
    pred = q5.PREDICTIONS.get(file, {})
    return {
        "file": file,
        "prediction": {
            "label": pred.get("predicted_label", item.get("initial")),
            "confidence": pred.get("confidence(%)"),
            "n_segments": pred.get("n_segments"),
        },
        "screening": {
            "counts": item.get("counts", {}),
            "total": item.get("total"),
            "entropy": item.get("entropy_bits"),
            "entropy_norm": item.get("entropy_normalized"),
            "margin": item.get("margin"),
            "selected": item.get("selected"),
            "candidates": item.get("candidates", []),
        },
        "shap": q5.SHAP.get(file, [])[:5],
        "cases": q5._case_blocks(item),
        "facts": item["evidence"]["facts"],
        "report_excerpt": q5._report_excerpt(file, 1600),
    }


class ChatRequest(BaseModel):
    file: str
    question: str
    history: list[dict] = []
    use_llm: bool = False


class UploadChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    use_llm: bool = False
    use_existing_result: bool = False


_REACT_SYSTEM = """你是轴承故障诊断复核助手。
类别映射固定为：B=滚动体故障，IR=内圈故障，N=正常，OR=外圈故障；不得把 B 说成内圈。
只依据工具返回的证据回答，不得改变模型给出的诊断标签，也不得编造数字或案例。
先按需调用工具，可以多步：先看得票和熵，再看相似案例，必要时看指标对照或 SHAP。
最终用中文回答，并用 [证据键] 的形式引用，例如 [E1]、[E3-S012]；最多引用 6 个。
如果证据不足或工具没有返回相关内容，明确说“当前证据不足以判断”，不要猜。
对于停机、更换、维修等建议，只给风险提示，不做安全承诺。
只回答与本文件诊断证据相关的问题；天气、闲聊、常识问答、代码等无关请求直接回复
“该问题不在诊断复核范围内”，不调用任何工具，也不要给出答案。"""


def _q5_tools(file):
    item = q5.EVIDENCE[file]
    evidence = item.get("evidence", {})

    @tool
    def votes() -> dict:
        """查询初判、窗口得票、归一化熵、margin 和候选类别。"""
        counts = item.get("counts", {})
        total = item.get("total") or 1
        votes_text = "，".join(f"{label} {value}/{total}" for label, value in counts.items())
        return {
            "E1": f"文件 {file} 初判 {item.get('initial')}，{total} 个窗口得票：{votes_text}。",
            "E2": f"归一化熵 {float(item.get('entropy_normalized', 0)):.4f}，"
                  f"margin {float(item.get('margin', 0)):.4f}，"
                  f"候选 {'、'.join(item.get('candidates', []))}。",
        }

    @tool
    def neighbors() -> dict:
        """查询相似源域案例、类别和距离。"""
        cards = {}
        for label, group in (evidence.get("neighbors") or {}).items():
            for case in group:
                cards[f"E3-{case.get('case')}"] = (
                    f"{label} 类案例 {case.get('case')}，"
                    f"距离 {float(case.get('distance', 0)):.4f}，"
                    f"来源 {case.get('source_path', '')}。")
        return cards or {"E3": "没有相似案例。"}

    @tool
    def facts() -> dict:
        """查询支持候选状态或难以区分的振动指标对照。"""
        cards = {}
        for fact in evidence.get("facts", []):
            direction = ("难以区分" if fact.get("category") == "ambiguous"
                         else f"更接近 {fact.get('category')} 类案例")
            gaps = "，".join(
                f"{label} 组中位绝对差 {float(gap):.4g}"
                f"（代表案例 {fact.get('representative', {}).get(label, {}).get('case', '')}）"
                for label, gap in (fact.get("median_abs_gap") or {}).items())
            cards[f"E4-{fact.get('id')}"] = (
                f"{fact.get('metric')} 目标值 {float(fact.get('target', 0)):.4g}，"
                f"{gaps}，按当前阈值{direction}。")
        return cards or {"E4": "没有指标对照。"}

    @tool
    def shap() -> dict:
        """查询预测类的 SHAP 平均绝对贡献。"""
        rows = evidence.get("shap", [])
        if not rows:
            return {"E5": "当前记录缺少 SHAP 数据。"}
        return {
            f"E5-{row.get('feature')}": (
                f"{row.get('name')} 平均绝对 SHAP "
                f"{float(row.get('mean_abs_shap', 0)):.4g}。")
            for row in rows
        }

    return [votes, neighbors, facts, shap]


@app.post("/api/q5/chat")
def q5_chat(request: ChatRequest):
    if request.file not in q5.EVIDENCE:
        raise HTTPException(404, f"未知文件：{request.file}")
    if not request.question.strip():
        raise HTTPException(400, "问题不能为空")
    if _offtopic(request.question):
        return {"answer": OFFTOPIC_ANSWER, "citations": [], "tool_calls": [],
                "mode": "refuse", "model": "", "notice": ""}
    if not request.use_llm:
        return q5.answer_question(request.file, request.question, request.history)
    client = q5._get_client()
    if not client.available():
        return q5.answer_question(request.file, request.question, request.history)
    try:
        result = run_react(
            client, _REACT_SYSTEM, _q5_tools(request.file),
            request.question, request.history)
        return {**result, "mode": "llm", "model": client.model, "notice": ""}
    except Exception as exc:
        fallback = q5.answer_question(request.file, request.question, request.history)
        fallback["notice"] = f"ReAct 调用失败（{type(exc).__name__}），已回退模板。"
        return fallback


def _load_upload(upload_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", upload_id or ""):
        raise HTTPException(400, "非法上传编号")
    path = UPLOAD_DIR / upload_id / "result.json"
    if not path.exists():
        raise HTTPException(404, "上传结果不存在")
    return json.loads(path.read_text(encoding="utf-8"))


def _upload_context(result):
    counts = result.get("counts", {})
    total = result.get("segments") or 1
    counts_text = "，".join(
        f"{label} {value}/{total}（{value / total:.1%}）"
        for label, value in counts.items())
    candidates = result.get("candidates", [])
    cases = result.get("similar_cases", [])
    case_text = "\n".join(
        f"- {case.get('file')}（{case.get('label')}，{case.get('sensor')}）"
        f"距离 {float(case.get('distance', 0)):.4f}" for case in cases) or "无"
    mechanism = q5.MECHANISM["general"] + "".join(
        f" {c}：{q5.MECHANISM[c]}" for c in candidates if c in q5.MECHANISM)
    return (
        f"[E1] 上传文件 {result.get('name')}：采样率 {result.get('sample_rate')} Hz，"
        f"转速 {result.get('rpm')} rpm，共 {total} 个窗口，"
        f"预测 {result.get('prediction')}（{CLASSES.get(result.get('prediction'), '')}），"
        f"得票置信度 {result.get('confidence')}%。\n"
        f"[E2] 窗口得票：{counts_text}。\n"
        f"[E3] 归一化熵 {float(result.get('entropy_norm', 0)):.4f}，"
        f"Top-1/Top-2 margin {float(result.get('margin', 0)):.4f}，"
        f"候选 {'、'.join(candidates)}，平均最大概率 "
        f"{result.get('mean_prob_confidence')}%。\n"
        f"[E4] 相似源域案例：\n{case_text}\n"
        f"[E5] 故障机理：{mechanism}"
    )


def _upload_fallback(result, question):
    label = result.get("prediction")
    counts = result.get("counts", {})
    total = result.get("segments") or 1
    candidates = result.get("candidates", [])
    if "熵" in question or "为什么" in question:
        top = max(counts, key=counts.get) if counts else label
        return (
            f"上传文件 {result.get('name')} 的归一化熵为 "
            f"{float(result.get('entropy_norm', 0)):.4f}，预测为 {label} [E1]。"
            f"窗口投票中 {top} 占 {counts.get(top, 0)}/{total}"
            f"（{counts.get(top, 0) / total:.1%}），"
            f"Top-1/Top-2 margin 为 {float(result.get('margin', 0)):.4f} [E2][E3]。"
            f"候选为 {'、'.join(candidates)}；若 margin 较小，建议人工复核。"
        )
    if "案例" in question or "相似" in question:
        cases = result.get("similar_cases", [])
        text = "\n".join(
            f"- {case.get('file')}（{case.get('label')}，{case.get('sensor')}）"
            f"距离 {float(case.get('distance', 0)):.4f}" for case in cases) or "无"
        return f"上传文件 {result.get('name')} 的相似源域案例 [E4]：\n{text}"
    if "复核" in question or "意见" in question:
        return (
            f"复核意见：上传文件 {result.get('name')} 预测为 {label}"
            f"（{CLASSES.get(label, label)}），得票置信度 {result.get('confidence')}%，"
            f"归一化熵 {float(result.get('entropy_norm', 0)):.4f}，"
            f"候选 {'、'.join(candidates)} [E1][E2][E3]。"
            f"建议结合相似案例和原始频谱人工复核；在确认前不要仅凭当前结果安排停机。"
        )
    return (
        f"上传文件 {result.get('name')} 预测为 {label}"
        f"（{CLASSES.get(label, label)}），得票置信度 {result.get('confidence')}%，"
        f"归一化熵 {float(result.get('entropy_norm', 0)):.4f}，"
        f"候选 {'、'.join(candidates)} [E1][E2][E3]。"
        f"可以继续问“为什么”“有哪些相似案例”或“生成复核意见”。"
    )


def _upload_tools(result):
    record = result.get("name", "上传文件")
    label = result.get("prediction")
    counts = result.get("counts", {})
    total = result.get("segments") or 1

    @tool
    def votes() -> dict:
        """查询上传文件的初判、窗口得票、置信度、熵和候选类别。"""
        votes_text = "，".join(f"{key} {value}/{total}" for key, value in counts.items())
        return {
            "E1": f"{record} 初判 {label}，{total} 个窗口得票：{votes_text}，"
                  f"最高得票占比 {result.get('confidence')}%。",
            "E2": f"归一化熵 {float(result.get('entropy_norm', 0)):.4f}，"
                  f"margin {float(result.get('margin', 0)):.4f}，"
                  f"候选 {'、'.join(result.get('candidates', []))}，"
                  f"平均最大概率 {result.get('mean_prob_confidence')}%。",
        }

    @tool
    def neighbors() -> dict:
        """查询上传文件与源域案例的相似案例、类别和距离。"""
        cases = result.get("similar_cases", [])
        return {
            f"E3-{index + 1}": (
                f"{case.get('file')}（{case.get('label')}，{case.get('sensor')}）"
                f"距离 {float(case.get('distance', 0)):.4f}。")
            for index, case in enumerate(cases)
        } or {"E3": "没有相似案例。"}

    @tool
    def mechanism() -> dict:
        """查询候选故障类别的机理知识。"""
        candidates = result.get("candidates", [])
        text = "；".join(
            f"{candidate}：{q5.MECHANISM.get(candidate, '')}"
            for candidate in candidates if candidate in q5.MECHANISM)
        return {"E4": text or "当前没有可用的机理知识。"}

    return [votes, neighbors, mechanism]


def answer_upload_question(result, question, history=None, use_llm=True):
    question = (question or "").strip()
    if not question:
        raise ValueError("问题不能为空")
    if len(question) > 500:
        raise ValueError("问题过长，请控制在 500 字以内")
    if _offtopic(question):
        return {"answer": OFFTOPIC_ANSWER, "citations": [], "tool_calls": [],
                "mode": "refuse", "model": "", "notice": ""}
    client = q5._get_client()
    if use_llm and client.available():
        try:
            agent_result = run_react(
                client, _REACT_SYSTEM, _upload_tools(result), question, history)
            return {**agent_result, "mode": "llm", "model": client.model, "notice": ""}
        except Exception as exc:
            answer = _upload_fallback(result, question)
            answer += f"\n\n（ReAct 调用失败，已回退模板：{type(exc).__name__}）"
    else:
        answer = _upload_fallback(result, question)
    citations = sorted(set(re.findall(r"\[E\d+\]", answer)))
    return {
        "answer": answer,
        "citations": citations,
        "mode": "template",
        "model": "",
        "tool_calls": [],
        "notice": "",
    }


@app.post("/api/uploads")
async def upload_predict(
        file: UploadFile = File(...),
        sr: int = Form(32000),
        rpm: float = Form(600.0)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mat", ".npy", ".csv"}:
        raise HTTPException(400, "仅支持 .mat / .npy / .csv 文件")
    upload_id = uuid.uuid4().hex[:8]
    folder = UPLOAD_DIR / upload_id
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / Path(file.filename).name
    size = 0
    with target.open("wb") as out:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > 25 * 1024 * 1024:
                raise HTTPException(413, "文件超过 25 MB")
            out.write(chunk)
    out_json = folder / "result.json"
    command = [
        jobs.PYTHON, "-u", str(PREDICT_SCRIPT),
        "--path", str(target), "--sr", str(sr), "--rpm", str(rpm),
        "--out", str(out_json), "--id", upload_id,
    ]
    try:
        proc = subprocess.run(
            command, cwd=str(CODE), capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "预测超时")
    if proc.returncode != 0 or not out_json.exists():
        detail = (proc.stderr or proc.stdout or "")[-800:]
        raise HTTPException(500, f"预测失败：{detail}")
    result = json.loads(out_json.read_text(encoding="utf-8"))
    result.update({
        "initial": result.get("prediction"),
        "entropy_normalized": result.get("entropy_norm"),
        "total": result.get("segments"),
        "model_source": "已保存的 DANN",
    })
    return result


@app.get("/api/uploads")
def list_uploads():
    if not UPLOAD_DIR.exists():
        return []
    rows = []
    for path in UPLOAD_DIR.glob("*/result.json"):
        if path.parent.name.startswith("_"):
            continue
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(result.get("id", "")).startswith("_"):
            continue
        rows.append(result)
    rows.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return rows


@app.get("/api/uploads/{upload_id}")
def get_upload(upload_id: str):
    return _load_upload(upload_id)


@app.post("/api/uploads/{upload_id}/chat")
def upload_chat(upload_id: str, request: UploadChatRequest):
    result = _load_upload(upload_id)
    try:
        return answer_upload_question(
            result, request.question, request.history, request.use_llm)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/reports/{file}")
def report(file: str):
    if file not in q5.REPORTS:
        raise HTTPException(404, f"没有文件 {file} 的报告")
    return {"file": file, "content": q5.REPORTS[file]}


@app.get("/api/reports/{file}/download")
def report_download(file: str):
    if file not in q5.REPORTS:
        raise HTTPException(404, f"没有文件 {file} 的报告")
    return Response(
        q5.REPORTS[file],
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="case_{file}.md"'},
    )


class JobRequest(BaseModel):
    task: str
    params: dict = {}


@app.post("/api/jobs")
def create_job(request: JobRequest):
    try:
        return jobs.create_job(request.task, request.params)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/jobs")
def list_jobs():
    return jobs.list_jobs()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return job


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str):
    text = jobs.read_log(job_id)
    if text is None:
        raise HTTPException(404, "任务不存在")
    return {"id": job_id, "log": text}


if DIST.exists():
    app.mount("/", StaticFiles(directory=str(DIST), html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {
            "message": "前端尚未构建。请在 webapp/frontend 执行 npm install && npm run build。",
            "dist": str(DIST),
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8010)
