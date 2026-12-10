# -*- coding: utf-8 -*-
"""
LLM 接入客户端（OpenAI 兼容协议，适配 ModelScope / vLLM / DashScope 等）

设计要点（保证可复现）：
  * temperature = 0，同一请求命中磁盘缓存，不重复计费；
  * 只接受严格 JSON 输出，解析失败会带修复提示重试；
  * API Key 从 python_achieve/.env 或环境变量读取，不写死在代码里。
"""
import os
import re
import json
import time
import hashlib

import requests

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(CODE_DIR, ".env")
CACHE_DIR = os.path.join(CODE_DIR, "output", "llm_cache")


class LLMNotConfigured(RuntimeError):
    pass


def load_env():
    """读取 .env（KEY=VALUE），不覆盖已存在的环境变量。"""
    for path in (ENV_PATH, os.path.join(os.path.dirname(CODE_DIR), ".env")):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _extract_json(text: str):
    """从模型输出中提取第一个合法 JSON 对象。"""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1))
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


class LLMClient:
    def __init__(self, base_url=None, api_key=None, model=None, timeout=180):
        load_env()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL")
                         or "https://api-inference.modelscope.cn/v1").rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("MODELSCOPE_API_KEY")
        self.model = model or os.getenv("LLM_MODEL") or "Qwen/Qwen3.5-27B"
        self.timeout = timeout
        os.makedirs(CACHE_DIR, exist_ok=True)

    def available(self):
        return bool(self.api_key)

    def _cache_path(self, key):
        return os.path.join(CACHE_DIR, f"{key}.json")

    def chat(self, messages, temperature=0.0, max_tokens=1200):
        if not self.api_key:
            raise LLMNotConfigured(
                f"未配置 API Key。请在 {ENV_PATH} 中填写 LLM_API_KEY，"
                "或设置环境变量 LLM_API_KEY。")

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # ModelScope 上的 Qwen3 系列默认会输出很长的思维链，关闭后更快且更稳定
        if "modelscope" in self.base_url.lower():
            payload["enable_thinking"] = False
        digest = hashlib.sha1(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        cache_file = self._cache_path(digest)
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)["content"]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err = None
        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump({"payload": payload, "content": content}, f,
                              ensure_ascii=False, indent=2)
                return content
            except Exception as e:                      # 网络/限流重试
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM 请求失败: {last_err}")

    def ask_json(self, system: str, user: str, max_retries=2):
        """要求模型返回 JSON，失败时带修复提示重试。"""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_text = ""
        for _ in range(max_retries + 1):
            last_text = self.chat(messages)
            obj = _extract_json(last_text)
            if isinstance(obj, dict):
                return obj
            messages += [
                {"role": "assistant", "content": last_text},
                {"role": "user", "content":
                 "上一条输出不是合法 JSON。请只输出一个 JSON 对象，不要任何解释文字或代码块标记。"},
            ]
        raise ValueError(f"无法解析 LLM 的 JSON 输出: {last_text[:300]}")
