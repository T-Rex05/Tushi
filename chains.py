"""
LangChain 编排：vision -> card
核心逻辑：两阶段分离架构
"""

import time
import hashlib
from datetime import datetime
from typing import Dict, Any
from langchain_core.runnables import RunnableLambda
from vision import route_image_kind, recognize_image_to_json
from prompts import build_card_prompt
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage


class Trace:
    """追踪器：记录执行过程"""
    def __init__(self, name: str):
        self.trace_id = f"t-{datetime.now().strftime('%Y%m%d%H%M%S')}-{hashlib.md5(str(time.time()).encode()).hexdigest()[:8]}"
        self.name = name
        self.start_time = time.time()
        self.events = []

    def mark(self, stage: str, ok: bool, meta: Dict[str, Any] = None):
        """记录阶段"""
        self.events.append({
            "stage": stage,
            "ok": ok,
            "timestamp": time.time(),
            "duration_ms": int((time.time() - self.start_time) * 1000),
            "meta": meta or {}
        })

    def dump(self) -> Dict[str, Any]:
        """导出追踪信息"""
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "total_ms": int((time.time() - self.start_time) * 1000),
            "events": self.events,
            "ok": all(e["ok"] for e in self.events)
        }


def vision_card_pipeline(image_path: str, vision_model: str, text_model: str) -> Dict[str, Any]:
    """
    完整流程：图片 -> Vision JSON -> 学习卡片
    """
    trace = Trace("vision_card_pipeline")

    try:
        # 步骤1：路由判断
        kind = route_image_kind(image_path)
        trace.mark("route", True, {"kind": kind})

        # 步骤2：Vision 识图
        vision_json = recognize_image_to_json(image_path, kind, vision_model, trace)
        trace.mark("vision", True, {"model": vision_model})

        # 步骤3：生成学习卡片
        text_llm = ChatTongyi(model=text_model, temperature=0.2)
        prompt = build_card_prompt(vision_json, kind)

        response = text_llm.invoke([HumanMessage(content=prompt)])

        # 提取响应文本（处理可能的列表格式）
        if isinstance(response.content, str):
            markdown = response.content.strip()
        elif isinstance(response.content, list):
            markdown = ""
            for item in response.content:
                if isinstance(item, str):
                    markdown = item.strip()
                    break
                elif isinstance(item, dict) and "text" in item:
                    markdown = item["text"].strip()
                    break
        else:
            markdown = str(response.content).strip()

        trace.mark("text", True, {"model": text_model})

        return {
            "trace": trace.dump(),
            "vision_json": vision_json,
            "markdown": markdown,
            "error": None
        }

    except Exception as e:
        trace.mark("error", False, {"msg": str(e)})
        return {
            "trace": trace.dump(),
            "vision_json": None,
            "markdown": None,
            "error": str(e)
        }


def build_vision_card_chain(vision_model: str = "qwen-vl-plus", text_model: str = "qwen-plus"):
    """
    构建 LangChain Runnable Chain
    """
    def _run(inputs: Dict[str, Any]) -> Dict[str, Any]:
        image_path = inputs["image_path"]
        return vision_card_pipeline(image_path, vision_model, text_model)

    return RunnableLambda(_run)