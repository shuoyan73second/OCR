"""
完整測試：驗證 OCR_GRADIO_V2.py 的進度條設定
這個檔案使用與 OCR_GRADIO_V2.py 完全相同的結構
"""
import gradio as gr
import time

# 模擬全域模型和 tokenizer
MODEL = "DeepSeek-OCR-Model"
TOKENIZER = "DeepSeek-OCR-Tokenizer"

# 模擬 OCR 處理函數（對應 run_ocr_on_images）
def mock_ocr_process(image_list, prompt, progress_callback=None):
    """模擬 OCR 處理多個頁面"""
    total_pages = len(image_list)
    results = []
    
    for i in range(total_pages):
        page_num = i + 1
        print(f"處理頁面 {page_num}/{total_pages}")
        
        # 更新進度條 (0.25 到 0.9)
        if progress_callback is not None:
            current_progress = 0.25 + (i / total_pages) * 0.65
            progress_callback(current_progress, desc=f"🔄 正在處理第 {page_num}/{total_pages} 頁...")
        
        time.sleep(0.3)  # 模擬處理時間
        results.append(f"頁面 {page_num} 內容")
    
    if progress_callback is not None:
        progress_callback(0.9, desc="✅ 所有頁面處理完成！")
    
    return "\n".join(results)

# 主處理函數（對應 process_file）
def process_file(uploaded_file, user_prompt, model_obj, tokenizer_obj, progress=gr.Progress()):
    """主處理函數 - 與 OCR_GRADIO_V2.py 完全相同的結構"""
    if uploaded_file is None:
        return "[錯誤] 沒有上傳檔案。"
    
    start_time = time.time()
    
    # 階段 1: 讀取檔案
    progress(0, desc="📁 正在讀取檔案...")
    time.sleep(0.3)
    
    # 階段 2: 準備處理
    progress(0.1, desc="📄 正在準備檔案...")
    time.sleep(0.3)
    
    # 模擬有 3 頁要處理
    image_list = ["page1.png", "page2.png", "page3.png"]
    
    progress(0.2, desc=f"✅ 檔案準備完成 (共 {len(image_list)} 頁)")
    time.sleep(0.2)
    
    # 階段 3: OCR 處理 (25-90%)
    progress(0.25, desc="🚀 開始執行 OCR 辨識...")
    time.sleep(0.2)
    
    # 直接傳遞 progress 給 OCR 函數
    result = mock_ocr_process(image_list, user_prompt, progress)
    
    # 階段 4: 清理結果
    progress(0.92, desc="🔧 正在清理輸出結果...")
    time.sleep(0.3)
    
    end_time = time.time()
    
    # 階段 5: 完成
    progress(1.0, desc=f"🎉 完成！總耗時 {end_time - start_time:.2f} 秒")
    
    return f"處理結果：\n{result}\n\n總耗時: {end_time - start_time:.2f} 秒"

# 建立 Gradio 介面（與 OCR_GRADIO_V2.py 完全相同的結構）
with gr.Blocks(title="OCR 進度條測試") as iface:
    gr.Markdown("# 🔍 OCR 進度條完整測試")
    gr.Markdown("### 📊 進度條會在處理時顯示在此區域上方")
    gr.Markdown("這個介面使用與 OCR_GRADIO_V2.py 完全相同的進度條結構")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="📁 上傳檔案（可選）")
            prompt_input = gr.Textbox(
                label="💬 Prompt (提示詞)",
                value="Convert to markdown",
                lines=2,
                placeholder="例如: Convert the document to markdown."
            )
            submit_btn = gr.Button("🚀 開始辨識", variant="primary", size="lg")
        
        with gr.Column():
            output_markdown = gr.Markdown(label="📄 辨識結果")
    
    gr.Markdown("""
    ---
    ### 📍 進度說明：
    - **進度條位置**：會出現在網頁最上方（標題下方）
    - **進度階段**：
      - 📁 讀取檔案 (0%)
      - 📄 準備檔案 (10%)
      - ✅ 準備完成 (20%)
      - 🚀 開始 OCR (25%)
      - 🔄 處理頁面 (25-90%) - 動態顯示進度
      - 🔧 清理結果 (92%)
      - 🎉 完成 (100%)
    - **視覺效果**：藍色/綠色橫條 + 階段文字描述
    """)
    
    # 綁定按鈕事件 - 與 OCR_GRADIO_V2.py 完全相同的方式
    def process_with_progress(file, prompt, progress=gr.Progress()):
        """包裝函數，讓 Gradio 可以注入 progress 參數"""
        return process_file(file, prompt, MODEL, TOKENIZER, progress)
    
    submit_btn.click(
        fn=process_with_progress,
        inputs=[file_input, prompt_input],
        outputs=output_markdown
    )

# 啟動應用
print("=" * 60)
print("🚀 OCR 進度條完整測試啟動中...")
print("=" * 60)
print("📍 請在瀏覽器中開啟 http://127.0.0.1:7864")
print("📍 點擊「開始辨識」按鈕，觀察頁面上方的進度條")
print("=" * 60)
print("\n💡 這個測試使用與 OCR_GRADIO_V2.py 完全相同的結構")
print("   如果這裡有進度條，OCR_GRADIO_V2.py 也應該有")
print("=" * 60)

iface.launch(server_port=7864, share=False, debug=True)
