"""
通义多模态识图（qwen-vl-plus）
核心功能：路由判断 + 图片识别
"""

import json
import re
import os
from typing import Dict, Any
from PIL import Image
from http import HTTPStatus
import dashscope
from dashscope import MultiModalConversation
from prompts import VISION_PROMPTS

def route_image_kind(image_path: str) -> str:
    """
    智能路由判断：根据图片特征判断类型
    
    规则：
    - 宽高比 > 1.5 → chart（图表）
    - 宽高比 < 0.7 → text（文本）
    - 其他 → table（表格）
    """
    img = Image.open(image_path)
    width, height = img.size
    aspect_ratio = width / height
    
    if aspect_ratio > 1.5:
        return "chart"
    elif aspect_ratio < 0.7:
        return "text"
    else:
        return "table"

def recognize_image_to_json(image_path: str, kind: str, model: str, trace) -> Dict[str, Any]:
    """
    调用通义千问多模态模型识别图片
    
    参数：
        image_path: 图片路径
        kind: 图片类型（chart/table/text）
        model: 模型名称（qwen-vl-plus/qwen-vl-max）
        trace: 追踪对象
    
    返回：
        Dict: 结构化 JSON 数据
    """
    # 获取对应的 Prompt
    prompt = VISION_PROMPTS.get(kind, VISION_PROMPTS["text"])
    
    # 构建消息 - 使用 DashScope 官方 API 格式
    # Windows: file://D:/images/abc.png (使用正斜杠)
    # Linux/Mac: file:///home/images/test.png
    abs_path = os.path.abspath(image_path).replace('\\', '/')
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"file://{abs_path}"},
                {"text": prompt}
            ]
        }
    ]
    
    # 调用 DashScope 官方 API
    response = dashscope.MultiModalConversation.call(model=model, messages=messages)
    
    # 检查响应状态
    if response.status_code != HTTPStatus.OK:
        raise ValueError(f"API 调用失败: {response.code} - {response.message}")
    
    # 提取响应文本
    result_text = response.output.choices[0].message.content
    
    # 如果 content 是列表格式，提取文本
    if isinstance(result_text, list):
        for item in result_text:
            if isinstance(item, dict) and "text" in item:
                result_text = item["text"]
                break
    
    # 三级容错解析 JSON
    result_data = parse_json_with_fallback(result_text)
    
    if not result_data:
        raise ValueError(f"JSON 解析失败: {result_text[:200]}")
    
    # 确保必要字段
    result_data.setdefault("kind", kind)
    result_data.setdefault("topic", "未知主题")
    result_data.setdefault("summary", "")
    result_data.setdefault("entities", [])
    result_data.setdefault("need_more_info", [])
    
    return result_data

def parse_json_with_fallback(text: str) -> Dict[str, Any]:
    """
    三级容错 JSON 解析
    
    Level 1: 去除 Markdown 代码块标记
    Level 2: 正则提取 JSON 片段
    Level 3: 返回 None
    """
    text = (text or "").strip()
    
    if not text:
        return None
    
    # Level 1: 去除 Markdown 标记
    clean = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    clean = re.sub(r"\s*```$", "", clean)
    
    try:
        return json.loads(clean)
    except:
        pass
    
    # Level 2: 正则提取 JSON
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    
    # Level 3: 失败
    return None