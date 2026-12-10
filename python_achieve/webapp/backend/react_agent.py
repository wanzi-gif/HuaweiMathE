# -*- coding: utf-8 -*-
"""基于 LangChain 原生 tool calling 的 ReAct 循环。

不依赖 LangGraph / AgentExecutor：
  Reason -> 选择工具 -> 执行 -> 观察 -> 继续推理，直到模型给出最终回答。
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content or "")


def _extract_citations(text, available):
    raw = re.findall(r"\[([^\[\]]+)\]", text or "")
    citations = []
    for chunk in raw:
        for item in re.split(r"[,，、\s]+", chunk):
            item = item.strip()
            if not item:
                continue
            if item in available:
                citations.append(item)
                continue
            matches = [
                key for key in available
                if key == item or key.endswith("/" + item) or key.endswith("-" + item)
            ]
            if matches:
                citations.append(matches[0])
    return list(dict.fromkeys(citations))[:6]


def _build_llm(client):
    return ChatOpenAI(
        model=client.model,
        api_key=client.api_key,
        base_url=client.base_url,
        temperature=0,
        timeout=client.timeout,
        max_retries=1,
        extra_body={"enable_thinking": False},
    )


def run_react(client, system_prompt, tools, question, history=None, max_iterations=4):
    """执行一次 Tool-Calling ReAct，并返回回答、引用和工具轨迹。"""
    if client is None or not client.available():
        raise RuntimeError("LLM 未配置")
    tool_map = {item.name: item for item in tools}
    llm = _build_llm(client).bind_tools(tools)

    messages = [SystemMessage(content=system_prompt)]
    for item in (history or [])[-6:]:
        role = item.get("role")
        content = str(item.get("content", ""))[:750]
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=question))

    available = {}
    trace = []
    output = ""
    for _ in range(max_iterations):
        response = llm.invoke(messages)
        messages.append(response)
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            output = _content_text(response.content)
            break
        if len(calls) > 4:
            raise ValueError("单轮工具调用过多")
        # 先整体校验：任一调用非法则本轮失败，不执行任何工具
        planned = []
        for call in calls:
            name = call.get("name")
            arguments = call.get("args") or {}
            if name not in tool_map or arguments not in ({}, None):
                raise ValueError("非法工具调用")
            planned.append((call, name, arguments))

        # 工具间无依赖，并发执行；map 保序，便于与 tool_calls 顺序配对
        with ThreadPoolExecutor(max_workers=len(planned)) as pool:
            results = list(pool.map(
                lambda item: tool_map[item[1]].invoke(item[2]), planned))

        for (call, name, arguments), cards in zip(planned, results):
            if not isinstance(cards, dict):
                cards = {name: str(cards)}
            available.update(cards)
            trace.append({
                "tool": name,
                "arguments": arguments,
                "references": list(cards),
            })
            messages.append(ToolMessage(
                content=json.dumps(cards, ensure_ascii=False),
                tool_call_id=call.get("id") or name,
            ))
    else:
        raise ValueError("工具调用轮数超限")

    citations = _extract_citations(output, available)
    if not output.strip():
        output = "\n".join(f"[{key}] {available[key]}" for key in citations)
        output = output or "当前证据不足以回答这个问题。"
    elif not citations and available:
        citations = list(available)[:6]
        output += "\n\n依据：" + "、".join(f"[{key}]" for key in citations)

    return {
        "answer": output,
        "citations": citations,
        "tool_calls": trace,
    }
