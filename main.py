"""
Streamlit 主程序：上传图片 + 展示结果
运行方式：streamlit run main.py
"""

import streamlit as st
import os
from chains import build_vision_card_chain
from PIL import Image
import tempfile

# 页面配置
st.set_page_config(
    page_title="图识 - 多模态学习卡片生成器",
    page_icon="🖼️",
    layout="wide"
)

# 标题
st.markdown("""
    <h1 style='text-align: center; color: #60a5fa;'>
        🖼️ 图识 - 多模态学习卡片生成器
    </h1>
    <p style='text-align: center; color: #94a3b8;'>
        基于 LangChain + 通义千问多模态，一键识别图片生成学习卡片
    </p>
""", unsafe_allow_html=True)

# 检查 API Key
if not os.getenv("DASHSCOPE_API_KEY"):
    st.error("⚠️ 请先设置环境变量 DASHSCOPE_API_KEY")
    st.code("export DASHSCOPE_API_KEY='你的API Key'")
    st.stop()

# 侧边栏配置
with st.sidebar:
    st.markdown("### ⚙️ 系统配置")

    vision_model = st.selectbox(
        "Vision 模型",
        ["qwen-vl-plus", "qwen-vl-max"],
        help="qwen-vl-plus 性价比高，qwen-vl-max 准确率更高"
    )

    text_model = st.selectbox(
        "Text 模型",
        ["qwen-plus", "qwen-max"],
        help="qwen-plus 成本低，qwen-max 质量更高"
    )

    st.markdown("### 📊 今日统计")
    if 'stats' not in st.session_state:
        st.session_state.stats = {"total": 0, "success": 0, "failed": 0}

    col1, col2 = st.columns(2)
    with col1:
        st.metric("总请求", st.session_state.stats["total"])
    with col2:
        success_rate = (st.session_state.stats["success"] / max(st.session_state.stats["total"], 1)) * 100
        st.metric("成功率", f"{success_rate:.1f}%")

# 主界面
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 上传图片")

    uploaded_file = st.file_uploader(
        "选择图片文件",
        type=["png", "jpg", "jpeg", "webp"],
        help="支持 PNG、JPG、JPEG、WebP 格式"
    )

    if uploaded_file:
        st.image(uploaded_file, caption="上传的图片", use_column_width=True)

    # 识别按钮
    if st.button("🚀 开始识别", type="primary", disabled=not uploaded_file):
        with st.spinner("正在识别图片内容..."):
            # 保存上传的图片到临时文件
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                # 构建 LangChain Chain
                chain = build_vision_card_chain(
                    vision_model=vision_model,
                    text_model=text_model
                )

                # 执行识别
                result = chain.invoke({"image_path": tmp_path})

                # 更新统计
                st.session_state.stats["total"] += 1

                if result.get("error"):
                    st.error(f"❌ 识别失败: {result['error']}")
                    st.session_state.stats["failed"] += 1
                    if result.get("trace"):
                        with st.expander("🔍 Trace 详情"):
                            st.json(result["trace"])
                else:
                    st.session_state.stats["success"] += 1
                    st.session_state.current_result = result
                    st.success(f"✅ 识别完成！Trace ID: {result['trace']['trace_id']}")
                    st.rerun()

            finally:
                # 清理临时文件
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

with col2:
    st.markdown("### 📋 识别结果")

    if 'current_result' in st.session_state:
        result = st.session_state.current_result

        # Vision JSON
        with st.expander("🔍 Vision JSON（原始结果）", expanded=False):
            st.json(result["vision_json"])

        # 学习卡片
        st.markdown("### 📝 学习卡片")
        st.markdown(result["markdown"])

        # 导出按钮
        st.markdown("### 📤 导出数据")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.download_button(
                "📄 下载 JSON",
                data=str(result["vision_json"]),
                file_name="result.json",
                mime="application/json"
            )

        with col2:
            st.download_button(
                "📝 下载 Markdown",
                data=result["markdown"],
                file_name="card.md",
                mime="text/markdown"
            )

        with col3:
            # Trace 信息
            with st.expander("🔍 Trace 详情"):
                st.json(result["trace"])