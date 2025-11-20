# -------------------------------------------------------------------------------
# 檔名：app.py (最終合併版)
#
# 說明：
# 1. 整合了「儲存格 5」(4-bit 量化模型載入) 和「儲存格 9」(Gradio Web App)。
# 2. 專為 GTX 1660 (6GB VRAM) 進行了優化。
# -------------------------------------------------------------------------------

# --- 0. 載入所有需要的函式庫 ---
import gradio as gr
import time
from pathlib import Path
import io
from contextlib import redirect_stdout
import os
import shutil
import torch





try:
    from pdf2image import convert_from_path
    from pdf2image.exceptions import PDFInfoNotInstalledError
    PDF_SUPPORT_ENABLED = True
    print("✅ 'pdf2image' 載入成功。")
except ImportError:
    PDF_SUPPORT_ENABLED = False
    print("⚠️ [警告] 找不到 'pdf2image'。PDF 處理功能將不可用。")
except PDFInfoNotInstalledError:
    PDF_SUPPORT_ENABLED = False
    print("="*50)
    print("⚠️ [嚴重錯誤] 找不到 'poppler'。PDF 處理功能將不可用。")
    print("   'pdf2image' 需要 Poppler 才能運作。")
    print("   請在您的電腦上手動安裝 Poppler，然後『重新啟動 VSCode』。")
    print("   (Windows: 下載 zip 並將 bin 加入 PATH / macOS: brew install poppler)")
    print("="*50)
    # 即使 Poppler 失敗，我們也讓程式繼續，只是 PDF 會失效
    pass

from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig


# --- 1. [儲存格 5] 載入模型和 Tokenizer (GTX 1660 修正版 v2) ---
print("="*50)
print("🤖 正在載入模型和 Tokenizer...")

model_name = 'deepseek-ai/DeepSeek-OCR'

# 1.1 載入 Tokenizer
print("正在載入 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# 1.2 載入 4-bit 量化模型
print(f"正在載入模型 {model_name} (使用 4-bit 量化)...")

if torch.cuda.is_available():
    print(f"檢測到 GPU: {torch.cuda.get_device_name(0)}")
    
    # 針對 GTX 1660 (Turing 架構)，使用 float32 進行計算
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32, # [!!! 修正 1 !!!]
        bnb_4bit_use_double_quant=True,
    )

    try:
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            # use_safetensors=True, # [!!! 修正 2：刪除此行 !!!]
            quantization_config=quantization_config,
            torch_dtype=torch.float32, # [!!! 修正 1 的搭檔 !!!]
            device_map="auto",
        )
        model = model.eval()
        print("✅ 模型已使用 4-bit 量化成功載入 GPU。")
    except Exception as e:
        print("\n" + "="*50)
        print("❌ [GPU 載入失敗] 錯誤:", e)
        print("   這很可能意味著您的 6GB VRAM 仍然不足以載入此模型。")
        print("   程式即將退出。")
        print("="*50)
        exit() # 載入失敗，直接退出程式

else:
    print("⚠️ 警告: 未偵測到 CUDA。模型將在 CPU 上運行 (速度極慢)。")
    # (CPU 模式也需要大量 RAM，如果 RAM 不足也會崩潰)
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        # use_safetensors=True, # (CPU 模式也刪掉保平安)
        torch_dtype=torch.bfloat16
    )
    model = model.eval()
    print("✅ 模型已載入 CPU。")

print("="*50)
# --- 2. [儲存格 9] 建立暫存目錄 ---
web_temp_dir = Path("gradio_temp") 
web_temp_dir.mkdir(exist_ok=True)
print(f"✅ 暫存目錄建立於: {web_temp_dir.resolve()}")


# --- 3. [儲存格 9] 定義核心 OCR 處理函式 (咒語修正版) ---
# def run_ocr_on_images(model_obj, tokenizer_obj, image_list_to_process, prompt):
#     all_markdown_results = []
    
#     # [!!! 關鍵修正 !!!]
#     # 我們在用戶的 prompt 前面，加上模型需要的「魔法咒語」
#     # 這樣模型才會「睜開眼睛」去看圖片
#     full_prompt = f"<image>\n<|grounding|>{prompt}"
    
#     print(f"--- 正在使用完整咒語: {full_prompt} ---")

#     for i, img_path_str in enumerate(image_list_to_process):
#         page_num = i + 1
#         img_path = Path(img_path_str)
#         print(f"--- 正在處理頁面 {page_num} / {len(image_list_to_process)} ---")
#         f = io.StringIO()
#         try:
#             with redirect_stdout(f):
#                 model_obj.infer(
#                     tokenizer_obj,
#                     prompt=full_prompt, # [!!!] 使用包含咒語的 full_prompt
#                     image_file=str(img_path),
#                     output_path=str(web_temp_dir / f"page_{page_num}_result"),
#                     base_size = 1024,
#                     image_size = 640,
#                     save_results = False,
#                     crop_mode = 'crop'
#                 )
#             captured_output = f.getvalue()
#             delimiter = "=====================\n"
#             last_delimiter_index = captured_output.rfind(delimiter)
#             res_page = ""
#             if last_delimiter_index != -1:
#                 res_page = captured_output[last_delimiter_index + len(delimiter):].strip()
#             if res_page:
#                 all_markdown_results.append(res_page)
#                 print(f"✅ 頁面 {page_num} 處理成功。")
#             else:
#                 # [!!! 修正 !!!] 
#                 # 如果模型回傳空，很可能就是回傳了我們剛剛的咒語，我們要過濾掉
#                 if full_prompt in captured_output:
#                     all_markdown_results.append(f"\n[頁面 {page_num} 模型回傳了 Prompt，可能辨識為空]\n")
#                 else:
#                     all_markdown_results.append(f"\n[頁面 {page_num} 未捕獲到文字]\n")
#         except Exception as e:
#             print(f"[頁面 {page_num} 發生嚴重錯誤]: {e}")
#             all_markdown_results.append(f"\n[頁面 {page_num} 推論失敗: {e}]\n")
#     return "\n\n---\n\n".join(all_markdown_results)

# --- 3. [儲存格 9] 定義核心 OCR 處理函式 (咒語修正版 + 進度條) ---
def run_ocr_on_images(model_obj, tokenizer_obj, image_list_to_process, prompt, progress_callback=None):
    all_markdown_results = []
    
    # [!!! 關鍵修正 !!!]
    # 我們在用戶的 prompt 前面，加上模型需要的「魔法咒語」
    # 這樣模型才會「睜開眼睛」去看圖片
    full_prompt = f"<image>\n<|grounding|>{prompt}"
    
    print(f"--- 正在使用完整咒語: {full_prompt} ---")

    total_pages = len(image_list_to_process)
    
    for i, img_path_str in enumerate(image_list_to_process):
        page_num = i + 1
        img_path = Path(img_path_str)
        print(f"--- 正在處理頁面 {page_num} / {total_pages} ---")
        
        # 更新進度條 - 計算當前進度 (0.25 到 0.9 之間)
        if progress_callback is not None:
            current_progress = 0.25 + (i / total_pages) * 0.65
            progress_callback(current_progress, desc=f"🔄 正在處理第 {page_num}/{total_pages} 頁...")
        
        f = io.StringIO()
        try:
            with redirect_stdout(f):
                model_obj.infer(
                    tokenizer_obj,
                    prompt=full_prompt, # [!!!] 使用包含咒語的 full_prompt
                    image_file=str(img_path),
                    output_path=str(web_temp_dir / f"page_{page_num}_result"),
                    base_size = 1024,
                    image_size = 640,
                    save_results = False,
                    crop_mode = 'crop'
                )
            captured_output = f.getvalue()
            delimiter = "=====================\n"
            last_delimiter_index = captured_output.rfind(delimiter)
            res_page = ""
            if last_delimiter_index != -1:
                res_page = captured_output[last_delimiter_index + len(delimiter):].strip()
            if res_page:
                all_markdown_results.append(res_page)
                print(f"✅ 頁面 {page_num} 處理成功。")
            else:
                # [!!! 修正 !!!] 
                # 如果模型回傳空，很可能就是回傳了我們剛剛的咒語，我們要過濾掉
                if full_prompt in captured_output:
                    all_markdown_results.append(f"\n[頁面 {page_num} 模型回傳了 Prompt，可能辨識為空]\n")
                else:
                    all_markdown_results.append(f"\n[頁面 {page_num} 未捕獲到文字]\n")
        except Exception as e:
            print(f"[頁面 {page_num} 發生嚴重錯誤]: {e}")
            all_markdown_results.append(f"\n[頁面 {page_num} 推論失敗: {e}]\n")
    
    # 完成所有處理
    if progress_callback is not None:
        progress_callback(0.9, desc="✅ 所有頁面處理完成！")
    
    return "\n\n---\n\n".join(all_markdown_results)


# --- 4. [儲存格 9] 建立「Gradio 主函式」 ---
# def process_file(uploaded_file, user_prompt, model_from_global, tokenizer_from_global):
#     if uploaded_file is None:
#         return "[錯誤] 沒有上傳檔案。"

#     start_time = time.time()

#     original_filename = Path(uploaded_file.name).name
#     processing_path = web_temp_dir / original_filename
#     shutil.copy(uploaded_file.name, processing_path)

#     print(f"收到檔案: {processing_path}")
#     image_list = []

#     if processing_path.suffix.lower() == ".pdf":
#         print("偵測到 PDF，正在轉換...")
#         if not PDF_SUPPORT_ENABLED:
#             return "[PDF 轉換錯誤]: Poppler 未正確安裝，無法處理 PDF。請檢查程式啟動時的錯誤訊息。"
#         try:
#             images = convert_from_path(str(processing_path), dpi=200)
#             page_output_dir = web_temp_dir / "pdf_pages"
#             page_output_dir.mkdir(exist_ok=True)
#             for i, img in enumerate(images):
#                 page_path = page_output_dir / f"page_{i+1:03d}.png"
#                 img.save(page_path, "PNG")
#                 image_list.append(str(page_path))
#             print(f"PDF 轉換完成，共 {len(image_list)} 頁。")
#         except Exception as e:
#             return f"[PDF 轉換錯誤]: {e}"
#     elif processing_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
#         print("偵測到單張圖片。")
#         image_list.append(str(processing_path))
#     else:
#         return f"[錯誤] 不支援的檔案格式: {processing_path.suffix}"

#     if not image_list:
#         return "[錯誤] 沒有任何圖片可供處理。"

#     print(f"開始執行 OCR 推論，使用 Prompt: {user_prompt}")

#     # 這一步會呼叫在全域載入的 model 和 tokenizer
#     markdown_result = run_ocr_on_images(model_from_global, tokenizer_from_global, image_list, user_prompt)

#     end_time = time.time()
#     print(f"總共耗時: {end_time - start_time:.2f} 秒")

#     return markdown_result
# --- 4. [儲存格 9] 建立「Gradio 主函式」 (!!! 終極過濾版 !!!) ---

def clean_raw_output(raw_text: str) -> str:
    """
    這是一個「垃圾過濾器」。
    它會用正規表達式 (re) 硬是把 <|ref|> 和 <|det|> 之間的乾淨文字摳出來。
    """
    import re
    
    # 這是我們在垃圾中尋找的「模式」：
    # <|det|>[[...]]<|/det|> (這裡的文字是我們要的) <|ref|> (或結尾)
    pattern = re.compile(r"<\|det\|>\[\[.*?\]\]<\|/det\|>\s*(.*?)(?=<\|ref\|>|$)", re.DOTALL)
    
    matches = pattern.findall(raw_text)
    
    if not matches:
        # 如果找不到模式，可能整段都是垃圾
        if "<|ref|>" in raw_text:
             return "[過濾失敗：仍偵測到標籤]"
        # 或者它意外地是乾淨的
        return raw_text.strip()

    # 把所有摳出來的乾淨文字連起來
    cleaned_texts = []
    for text in matches:
        clean_text = text.strip()
        if clean_text and not clean_text.startswith("<|"):
            cleaned_texts.append(clean_text)
            
    return "\n".join(cleaned_texts)


def process_file(uploaded_file, user_prompt, model_from_global, tokenizer_from_global, progress=gr.Progress()):
    if uploaded_file is None:
        return "[錯誤] 沒有上傳檔案。"

    start_time = time.time()
    
    # 初始化進度條
    progress(0, desc="📁 正在讀取檔案...")

    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    shutil.copy(uploaded_file.name, processing_path)

    print(f"收到檔案: {processing_path}")
    image_list = []

    if processing_path.suffix.lower() == ".pdf":
        print("偵測到 PDF，正在轉換...")
        progress(0.1, desc="📄 正在轉換 PDF 為圖片...")
        if not PDF_SUPPORT_ENABLED:
            return "[PDF 轉換錯誤]: Poppler 未正確安裝，無法處理 PDF。請檢查程式啟動時的錯誤訊息。"
        try:
            images = convert_from_path(str(processing_path), dpi=200)
            page_output_dir = web_temp_dir / "pdf_pages"
            page_output_dir.mkdir(exist_ok=True)
            for i, img in enumerate(images):
                page_path = page_output_dir / f"page_{i+1:03d}.png"
                img.save(page_path, "PNG")
                image_list.append(str(page_path))
            print(f"PDF 轉換完成，共 {len(image_list)} 頁。")
            progress(0.2, desc=f"✅ PDF 轉換完成 (共 {len(image_list)} 頁)")
        except Exception as e:
            return f"[PDF 轉換錯誤]: {e}"
    elif processing_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
        print("偵測到單張圖片。")
        progress(0.15, desc="🖼️ 正在讀取圖片...")
        image_list.append(str(processing_path))
        progress(0.2, desc="✅ 圖片讀取完成")
    else:
        return f"[錯誤] 不支援的檔案格式: {processing_path.suffix}"

    if not image_list:
        return "[錯誤] 沒有任何圖片可供處理。"

    print(f"開始執行 OCR 推論，使用 Prompt: {user_prompt}")
    progress(0.25, desc="🚀 開始執行 OCR 辨識...")

    # 直接傳遞 progress 函數給 OCR 處理
    raw_markdown_result = run_ocr_on_images(model_from_global, tokenizer_from_global, image_list, user_prompt, progress)

    # [!!! 終極過濾 !!!]
    progress(0.92, desc="🔧 正在清理輸出結果...")
    print("--- 正在執行終極過濾 ---")
    final_cleaned_result = clean_raw_output(raw_markdown_result)

    end_time = time.time()
    print(f"總共耗時: {end_time - start_time:.2f} 秒")
    
    progress(1.0, desc=f"🎉 完成！總耗時 {end_time - start_time:.2f} 秒")

    # [!!!] 我們回傳「過濾後」的結果 [!!!]
    return final_cleaned_result



# --- 5. [儲存格 9] 啟動 Gradio 介面 (使用 Blocks 以支援進度條) ---
print("正在建立 Gradio 介面...")

default_prompt = "Convert the document to markdown."

# 使用 gr.Blocks 而不是 gr.Interface，才能正確顯示進度條
with gr.Blocks(title="Deepseek OCR 網頁應用") as iface:
    gr.Markdown("# 🔍 Deepseek OCR 網頁應用 (支援自訂 Prompt)")
    gr.Markdown("### 📊 進度條會在處理時顯示在此區域上方")
    gr.Markdown("上傳您的文件 (PDF/PNG/JPG)，並提供合適的「提示詞」來指導 OCR。")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="📁 上傳 PDF 或圖片檔案")
            prompt_input = gr.Textbox(
                label="💬 Prompt (提示詞)", 
                value=default_prompt,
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
      - 📁 讀取檔案 (0-20%)
      - 📄 轉換 PDF (僅 PDF 檔案)
      - 🔄 OCR 辨識 (25-90%) - 會顯示每頁進度
      - 🔧 清理結果 (92%)
      - 🎉 完成 (100%)
    - **視覺效果**：藍色/綠色橫條 + 階段文字描述
    - **完成後**：進度條自動消失，結果顯示在右側
    """)
    
    # 綁定按鈕事件 - 建立包裝函數以支援進度條
    def process_with_progress(file, prompt, progress=gr.Progress()):
        """包裝函數，讓 Gradio 可以注入 progress 參數"""
        return process_file(file, prompt, model, tokenizer, progress)
    
    submit_btn.click(
        fn=process_with_progress,
        inputs=[file_input, prompt_input],
        outputs=output_markdown
    )

# 啟動 App！
print("=" * 60)
print("🚀 Web App 啟動中...")
print("=" * 60)
print("📍 請在瀏覽器中開啟 http://127.0.0.1:7860")
print("📍 上傳檔案後，觀察頁面上方的進度條")
print("=" * 60)
print("\n💡 提示：")
print("  - 進度條會在點擊「開始辨識」後出現")
print("  - 處理過程中會顯示當前階段和百分比")
print("  - 完成後進度條會自動消失")
print("=" * 60)
iface.launch(share=False, debug=True) # 本地端開發建議 share=False