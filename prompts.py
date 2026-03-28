"""
Prompt 模板：Vision Prompt + Card Prompt
"""

from typing import Dict, Any

# Vision Prompts（针对不同类型的图片）
VISION_PROMPTS = {
    "chart": """你是严谨的企业识图助手。请识别这张图表，提取结构化信息。

【强制规则】
1. 只输出 JSON，不要输出任何其他文字/Markdown/解释
2. 看不清/不确定的信息，必须放入 need_more_info，绝对不要猜测
3. entities 只列出图片中明确存在的信息

【输出格式】
{
  "kind": "chart",
  "topic": "图表主题",
  "summary": "核心数据趋势（1-2句话）",
  "entities": ["关键数值1", "关键数值2", "..."],
  "need_more_info": ["不确定的信息"],
  "chart": {
    "chart_type": "柱状图/折线图/饼图",
    "trend": "上升/下降/波动",
    "highlights": ["亮点1", "亮点2"]
  }
}""",

    "table": """你是严谨的企业识图助手。请识别这张表格，提取结构化信息。

【强制规则】
1. 只输出 JSON，不要输出任何其他文字/Markdown/解释
2. 看不清/不确定的信息，必须放入 need_more_info，绝对不要猜测
3. entities 只列出图片中明确存在的信息

【输出格式】
{
  "kind": "table",
  "topic": "表格主题",
  "summary": "表格核心内容（1-2句话）",
  "entities": ["关键字段1", "关键字段2", "..."],
  "need_more_info": ["不确定的信息"],
  "table": {
    "headers": ["列名1", "列名2"],
    "key_data": ["重要数据1", "重要数据2"]
  }
}""",

    "text": """你是严谨的企业识图助手。请识别这张文本图片，提取结构化信息。

【强制规则】
1. 只输出 JSON，不要输出任何其他文字/Markdown/解释
2. 看不清/不确定的信息，必须放入 need_more_info，绝对不要猜测
3. entities 只列出图片中明确存在的信息

【输出格式】
{
  "kind": "text",
  "topic": "文档主题",
  "summary": "文档核心内容（1-2句话）",
  "entities": ["关键信息1", "关键信息2", "..."],
  "need_more_info": ["不确定的信息"]
}"""
}


def build_card_prompt(vision_json: Dict[str, Any], kind: str) -> str:
    """
    构建学习卡片生成 Prompt

    参数：
        vision_json: Vision 模型识别的 JSON 数据
        kind: 图片类型

    返回：
        str: 完整的 Prompt
    """
    topic = vision_json.get("topic", "未知主题")
    summary = vision_json.get("summary", "")
    entities = vision_json.get("entities", [])
    need_more_info = vision_json.get("need_more_info", [])

    prompt = f"""你是企业知识助手。请基于以下 Vision 识别结果，生成一个结构化的学习卡片（Markdown 格式）。

【Vision 识别结果】
- 主题：{topic}
- 摘要：{summary}
- 关键实体：{', '.join(entities)}
- 待确认信息：{', '.join(need_more_info) if need_more_info else '无'}

【输出要求】
请严格按照以下 Markdown 结构输出：

# {topic}

## 📌 关键结论
{summary}

## 🔑 关键实体
{chr(10).join(f"- {entity}" for entity in entities) if entities else "暂无"}

## 💡 通俗解释
（用 1-2 句话解释这个内容的意义）

## ✏️ 练习题
1. （根据内容设计一个问题）
   答案：（答案）

{"## ⚠️ 待确认信息" + chr(10) + chr(10).join(f"- {item}" for item in need_more_info) if need_more_info else ""}

【注意】
- 只输出 Markdown，不要输出其他解释
- 通俗解释要简洁易懂
- 练习题要有针对性
"""

    return prompt