"""
進度條測試對比 - 確認兩種寫法都能顯示進度條
"""
import gradio as gr
import time

# ========== 方法 1: 使用 progress=gr.Progress() 作為預設參數 ==========
def method1_process(file, prompt, progress=gr.Progress()):
    """這是正確的寫法 - 與 test_progress.py 相同"""
    progress(0, desc="📁 階段 1...")
    time.sleep(0.5)
    
    progress(0.5, desc="🔄 階段 2...")
    time.sleep(0.5)
    
    progress(1.0, desc="✅ 完成！")
    return "方法 1 完成"

# ========== 建立介面 ==========
with gr.Blocks(title="進度條測試對比") as demo:
    gr.Markdown("# 🔍 進度條測試對比")
    
    gr.Markdown("## 方法 1: progress=gr.Progress() 作為預設參數（正確）")
    with gr.Row():
        with gr.Column():
            file1 = gr.File(label="檔案")
            prompt1 = gr.Textbox(label="輸入", value="測試")
            btn1 = gr.Button("測試方法 1", variant="primary")
        with gr.Column():
            output1 = gr.Textbox(label="結果")
    
    # 方法 1: 直接使用 lambda 或函數名稱
    btn1.click(
        fn=lambda f, p: method1_process(f, p),  # Gradio 會自動注入 progress
        inputs=[file1, prompt1],
        outputs=output1
    )
    
    gr.Markdown("---")
    gr.Markdown("### 說明")
    gr.Markdown("""
    - **關鍵**: 函數定義時使用 `progress=gr.Progress()`
    - **綁定**: 使用 lambda 或直接函數名即可
    - **Gradio 行為**: 自動注入 progress 物件
    """)

print("🚀 啟動測試...")
print("📍 http://127.0.0.1:7862")
demo.launch(server_port=7862, share=False)
