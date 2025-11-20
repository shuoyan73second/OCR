import gradio as gr
import time

def demo_process(file, prompt, progress=gr.Progress()):
    """示範進度條在哪裡顯示"""
    
    # 階段 1
    progress(0, desc="📁 正在讀取檔案...")
    time.sleep(1)
    
    # 階段 2
    progress(0.2, desc="📄 正在轉換 PDF 為圖片...")
    time.sleep(1)
    
    # 階段 3 - 模擬處理多頁
    for i in range(5):
        progress((0.2 + (i/5)*0.7), desc=f"🔄 正在處理第 {i+1}/5 頁...")
        time.sleep(0.8)
    
    # 階段 4
    progress(0.95, desc="🔧 正在清理輸出結果...")
    time.sleep(0.5)
    
    # 完成
    progress(1.0, desc="🎉 完成！")
    
    return "處理完成！這是模擬結果。"

# 建立介面
with gr.Blocks(title="進度條示範") as demo:
    gr.Markdown("# 🔍 進度條顯示示範")
    gr.Markdown("### 👇 進度條會出現在這個區域的上方（當您點擊按鈕後）")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="📁 上傳任意檔案（可選）")
            prompt_input = gr.Textbox(label="💬 輸入文字（可選）", value="測試")
            submit_btn = gr.Button("🚀 開始處理（觀察進度條）", variant="primary", size="lg")
        
        with gr.Column():
            output = gr.Textbox(label="📄 結果")
    
    gr.Markdown("""
    ---
    ### 📍 進度條位置說明：
    1. **進度條會出現在整個介面的最上方**（靠近標題下方）
    2. 會顯示一個**藍色或綠色的橫條**，從左到右填滿
    3. 進度條上方或下方會顯示**當前階段的文字描述**，例如：
       - 📁 正在讀取檔案... (0%)
       - 🔄 正在處理第 3/5 頁... (50%)
       - 🎉 完成！(100%)
    4. 處理完成後，進度條會**自動消失**
    """)
    
    # 綁定事件
    submit_btn.click(
        fn=demo_process,
        inputs=[file_input, prompt_input],
        outputs=output,
        show_progress="full"
    )

print("=" * 60)
print("🚀 測試伺服器啟動中...")
print("=" * 60)
print("📍 請在瀏覽器中開啟 http://127.0.0.1:7860")
print("📍 點擊「開始處理」按鈕後，觀察進度條的位置")
print("=" * 60)

demo.launch(share=False)
