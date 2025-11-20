"""
驗證：為什麼 lambda 會破壞進度條
"""
import gradio as gr
import time

def my_process(file, prompt, model_name, progress=gr.Progress()):
    """需要額外參數的處理函數"""
    progress(0, desc=f"📁 使用模型: {model_name}")
    time.sleep(0.5)
    
    progress(0.5, desc="🔄 處理中...")
    time.sleep(0.5)
    
    progress(1.0, desc="✅ 完成！")
    return f"處理完成，使用模型: {model_name}"

# 模擬全域變數
MODEL = "DeepSeek-OCR"

with gr.Blocks() as demo:
    gr.Markdown("# 測試：Lambda vs 包裝函數")
    
    # ❌ 錯誤方式：使用 lambda
    gr.Markdown("## ❌ 使用 Lambda (進度條不會顯示)")
    with gr.Row():
        file1 = gr.File(label="檔案")
        prompt1 = gr.Textbox(label="輸入", value="測試")
        btn1 = gr.Button("測試 Lambda", variant="secondary")
        output1 = gr.Textbox(label="結果")
    
    btn1.click(
        fn=lambda f, p: my_process(f, p, MODEL),  # ❌ Lambda 會阻止 progress 注入
        inputs=[file1, prompt1],
        outputs=output1
    )
    
    # ✅ 正確方式：使用包裝函數
    gr.Markdown("## ✅ 使用包裝函數 (進度條會正常顯示)")
    with gr.Row():
        file2 = gr.File(label="檔案")
        prompt2 = gr.Textbox(label="輸入", value="測試")
        btn2 = gr.Button("測試包裝函數", variant="primary")
        output2 = gr.Textbox(label="結果")
    
    def wrapper(f, p, progress=gr.Progress()):
        """✅ 包裝函數允許 Gradio 注入 progress"""
        return my_process(f, p, MODEL, progress)
    
    btn2.click(
        fn=wrapper,  # ✅ 直接使用函數名
        inputs=[file2, prompt2],
        outputs=output2
    )
    
    gr.Markdown("""
    ---
    ### 🔍 關鍵發現：
    
    **❌ Lambda 函數的問題：**
    ```python
    fn=lambda f, p: my_process(f, p, MODEL)
    ```
    - Gradio 無法識別 lambda 內部函數的參數
    - progress 參數不會被自動注入
    - 進度條不會顯示
    
    **✅ 包裝函數的解決方案：**
    ```python
    def wrapper(f, p, progress=gr.Progress()):
        return my_process(f, p, MODEL, progress)
    
    fn=wrapper
    ```
    - Gradio 可以識別包裝函數的 progress 參數
    - progress 會被自動注入
    - 進度條正常顯示
    """)

print("🚀 啟動驗證測試...")
print("📍 http://127.0.0.1:7863")
print("\n請分別測試兩個按鈕，觀察進度條顯示差異")
demo.launch(server_port=7863, share=False)
