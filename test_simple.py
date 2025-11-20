import gradio as gr
import time

# 簡單的測試函數 - 模擬 OCR 處理流程
def simple_ocr_test(file, prompt, progress=None):
    """簡化版的 OCR 處理，用於測試進度條"""
    
    if progress is not None:
        progress(0, desc="📁 開始處理...")
    time.sleep(0.5)
    
    if progress is not None:
        progress(0.3, desc="🔄 處理中...")
    time.sleep(0.5)
    
    if progress is not None:
        progress(0.6, desc="🔧 清理結果...")
    time.sleep(0.5)
    
    if progress is not None:
        progress(1.0, desc="🎉 完成！")
    
    return "測試完成 - 如果看到進度條，表示成功！"

# 建立 Gradio 介面
with gr.Blocks(title="進度條測試 - 簡化版") as demo:
    gr.Markdown("# 🔍 進度條測試 (簡化版)")
    gr.Markdown("### 📊 進度條會在處理時顯示在此區域上方")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="📁 上傳檔案 (可選)")
            prompt_input = gr.Textbox(label="💬 輸入", value="測試")
            submit_btn = gr.Button("🚀 開始測試", variant="primary")
        
        with gr.Column():
            output = gr.Textbox(label="📄 結果")
    
    # 方法 1: 使用包裝函數
    def wrapper(file, prompt, progress=gr.Progress()):
        return simple_ocr_test(file, prompt, progress)
    
    submit_btn.click(
        fn=wrapper,
        inputs=[file_input, prompt_input],
        outputs=output,
        show_progress="full"
    )

print("🚀 簡化測試啟動...")
print("📍 開啟 http://127.0.0.1:7861")
demo.launch(server_port=7861, share=False)
