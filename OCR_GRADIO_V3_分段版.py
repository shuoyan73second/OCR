# ===============================================================================
# 檔案名稱：OCR_GRADIO_V3_分段版.py
# 說明：Deepseek OCR 網頁應用程式（已分段落、繁體中文版）
# 版本：3.0
# 最後更新：2025-01-14
# ===============================================================================

"""
程式碼架構說明：
├── 第一部分：匯入套件與環境設定
├── 第二部分：模型載入與初始化
├── 第三部分：核心處理函數
│   ├── 3.1 OCR 圖片處理
│   ├── 3.2 結果清理過濾
│   └── 3.3 主處理流程
├── 第四部分：Gradio 網頁介面
└── 第五部分：應用程式啟動
"""

# ===============================================================================
# 第一部分：匯入套件與環境設定
# ===============================================================================

import gradio as gr
import time
from pathlib import Path
import io
from contextlib import redirect_stdout
import os
import shutil
import torch
import re

print("=" * 80)
print("📦 正在匯入必要套件...")
print("=" * 80)

# -------------------------------------------------------------------------------
# 1.1 PDF 處理套件載入
# -------------------------------------------------------------------------------
try:
    from pdf2image import convert_from_path
    from pdf2image.exceptions import PDFInfoNotInstalledError
    PDF_SUPPORT_ENABLED = True
    print("✅ PDF 處理套件 'pdf2image' 載入成功")
except ImportError:
    PDF_SUPPORT_ENABLED = False
    print("⚠️  [警告] 找不到 'pdf2image' 套件，PDF 處理功能將無法使用")
except PDFInfoNotInstalledError:
    PDF_SUPPORT_ENABLED = False
    print("=" * 80)
    print("⚠️  [嚴重錯誤] 找不到 'poppler' 工具")
    print("    PDF 處理需要 Poppler 才能運作")
    print("    請手動安裝 Poppler 後重新啟動程式")
    print("    Windows: 下載 zip 並將 bin 資料夾加入 PATH 環境變數")
    print("    macOS: 執行 brew install poppler")
    print("=" * 80)

# -------------------------------------------------------------------------------
# 1.2 深度學習模型套件載入
# -------------------------------------------------------------------------------
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

print("✅ Transformers 套件載入成功")

# -------------------------------------------------------------------------------
# 1.3 建立暫存目錄
# -------------------------------------------------------------------------------
web_temp_dir = Path("gradio_temp")
web_temp_dir.mkdir(exist_ok=True)
print(f"✅ 暫存目錄建立於：{web_temp_dir.resolve()}")

print("=" * 80)
print()


# ===============================================================================
# 第二部分：模型載入與初始化
# ===============================================================================

print("=" * 80)
print("🤖 正在載入 DeepSeek OCR 模型...")
print("=" * 80)

model_name = 'deepseek-ai/DeepSeek-OCR'

# -------------------------------------------------------------------------------
# 2.1 載入 Tokenizer
# -------------------------------------------------------------------------------
print("📝 步驟 1/2：載入 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✅ Tokenizer 載入完成")

# -------------------------------------------------------------------------------
# 2.2 載入模型（支援 4-bit 量化，適用於 GTX 1660 6GB VRAM）
# -------------------------------------------------------------------------------
print("🔧 步驟 2/2：載入模型（4-bit 量化版本）...")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ 偵測到 GPU：{gpu_name}")
    
    # 針對 GTX 1660 (Turing 架構) 最佳化設定
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,  # GTX 1660 使用 float32
        bnb_4bit_use_double_quant=True,
    )
    
    try:
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            quantization_config=quantization_config,
            torch_dtype=torch.float32,
            device_map="auto",
        )
        model = model.eval()
        print("✅ 模型已使用 4-bit 量化成功載入至 GPU")
    except Exception as e:
        print("\n" + "=" * 80)
        print("❌ [GPU 載入失敗]")
        print(f"   錯誤訊息：{e}")
        print("   您的 6GB VRAM 可能不足以載入此模型")
        print("   程式即將結束")
        print("=" * 80)
        exit()
else:
    print("⚠️  警告：未偵測到 CUDA，模型將在 CPU 上運作（速度極慢）")
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )
    model = model.eval()
    print("✅ 模型已載入至 CPU")

print("=" * 80)
print()


# ===============================================================================
# 第三部分：核心處理函數
# ===============================================================================

# -------------------------------------------------------------------------------
# 3.1 OCR 圖片處理函數
# -------------------------------------------------------------------------------
def run_ocr_on_images(model_obj, tokenizer_obj, image_list, prompt, progress_callback=None):
    """
    對多張圖片執行 OCR 辨識
    
    參數：
        model_obj: 已載入的模型物件
        tokenizer_obj: 已載入的 Tokenizer 物件
        image_list: 圖片路徑列表
        prompt: 使用者提供的提示詞
        progress_callback: 進度回呼函數（可選）
    
    回傳：
        str: 合併後的辨識結果（Markdown 格式）
    """
    all_results = []
    
    # 建立完整提示詞（加入模型所需的特殊標記）
    full_prompt = f"<image>\n<|grounding|>{prompt}"
    print(f"🔍 使用提示詞：{full_prompt}")
    
    total_pages = len(image_list)
    
    # 逐頁處理
    for i, img_path_str in enumerate(image_list):
        page_num = i + 1
        img_path = Path(img_path_str)
        
        print(f"📄 正在處理第 {page_num}/{total_pages} 頁...")
        
        # 更新進度條（25% 到 90% 之間）
        if progress_callback is not None:
            current_progress = 0.25 + (i / total_pages) * 0.65
            progress_callback(
                current_progress, 
                desc=f"🔄 正在處理第 {page_num}/{total_pages} 頁..."
            )
        
        # 執行 OCR 推論
        output_buffer = io.StringIO()
        try:
            with redirect_stdout(output_buffer):
                model_obj.infer(
                    tokenizer_obj,
                    prompt=full_prompt,
                    image_file=str(img_path),
                    output_path=str(web_temp_dir / f"page_{page_num}_result"),
                    base_size=1024,
                    image_size=640,
                    save_results=False,
                    crop_mode='crop'
                )
            
            # 提取辨識結果
            captured_output = output_buffer.getvalue()
            delimiter = "=====================\n"
            last_delimiter_index = captured_output.rfind(delimiter)
            
            result_text = ""
            if last_delimiter_index != -1:
                result_text = captured_output[last_delimiter_index + len(delimiter):].strip()
            
            if result_text:
                all_results.append(result_text)
                print(f"   ✅ 第 {page_num} 頁處理成功")
            else:
                # 處理空結果的情況
                if full_prompt in captured_output:
                    all_results.append(f"\n[第 {page_num} 頁：模型回傳提示詞，可能無文字內容]\n")
                else:
                    all_results.append(f"\n[第 {page_num} 頁：未擷取到文字]\n")
                print(f"   ⚠️  第 {page_num} 頁：未擷取到內容")
                
        except Exception as e:
            error_msg = f"\n[第 {page_num} 頁推論失敗：{e}]\n"
            all_results.append(error_msg)
            print(f"   ❌ 第 {page_num} 頁發生錯誤：{e}")
    
    # 完成所有頁面處理
    if progress_callback is not None:
        progress_callback(0.9, desc="✅ 所有頁面處理完成")
    
    # 合併結果
    return "\n\n---\n\n".join(all_results)


# -------------------------------------------------------------------------------
# 3.2 結果清理過濾函數
# -------------------------------------------------------------------------------
def clean_ocr_output(raw_text):
    """
    清理 OCR 輸出，移除模型產生的特殊標籤
    
    參數：
        raw_text: 原始 OCR 輸出文字
    
    回傳：
        str: 清理後的純文字內容
    """
    # 使用正規表達式提取乾淨的文字內容
    # 模式：<|det|>[[...]]<|/det|> (這裡的文字是我們要的) <|ref|> 或結尾
    pattern = re.compile(
        r"<\|det\|>\[\[.*?\]\]<\|/det\|>\s*(.*?)(?=<\|ref\|>|$)", 
        re.DOTALL
    )
    
    matches = pattern.findall(raw_text)
    
    if not matches:
        # 如果找不到模式，檢查是否仍有標籤
        if "<|ref|>" in raw_text:
            return "[過濾失敗：仍偵測到特殊標籤]"
        # 否則直接回傳原文
        return raw_text.strip()
    
    # 提取所有乾淨的文字片段
    cleaned_texts = []
    for text in matches:
        clean_text = text.strip()
        # 過濾掉仍以特殊標籤開頭的內容
        if clean_text and not clean_text.startswith("<|"):
            cleaned_texts.append(clean_text)
    
    return "\n".join(cleaned_texts)


# -------------------------------------------------------------------------------
# 3.3 主處理流程函數
# -------------------------------------------------------------------------------
def process_file(uploaded_file, user_prompt, model_obj, tokenizer_obj, progress=gr.Progress()):
    """
    處理上傳的檔案（PDF 或圖片），執行 OCR 辨識
    
    參數：
        uploaded_file: Gradio 上傳的檔案物件
        user_prompt: 使用者輸入的提示詞
        model_obj: 模型物件
        tokenizer_obj: Tokenizer 物件
        progress: Gradio 進度條物件
    
    回傳：
        str: 辨識結果（Markdown 格式）
    """
    # === 階段 0：檔案驗證 ===
    if uploaded_file is None:
        return "❌ [錯誤] 未上傳檔案，請選擇 PDF 或圖片檔案"
    
    start_time = time.time()
    
    # === 階段 1：讀取檔案 (0%) ===
    progress(0, desc="📁 正在讀取檔案...")
    
    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    shutil.copy(uploaded_file.name, processing_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 收到檔案：{processing_path}")
    print(f"{'=' * 80}\n")
    
    image_list = []
    
    # === 階段 2：檔案格式處理 (10-20%) ===
    if processing_path.suffix.lower() == ".pdf":
        # PDF 檔案處理
        print("📄 偵測到 PDF 檔案，開始轉換為圖片...")
        progress(0.1, desc="📄 正在轉換 PDF 為圖片...")
        
        if not PDF_SUPPORT_ENABLED:
            return "❌ [PDF 轉換錯誤] Poppler 未正確安裝，無法處理 PDF 檔案。請參考啟動時的安裝說明。"
        
        try:
            # 將 PDF 轉換為圖片（200 DPI）
            images = convert_from_path(str(processing_path), dpi=200)
            page_output_dir = web_temp_dir / "pdf_pages"
            page_output_dir.mkdir(exist_ok=True)
            
            # 儲存每一頁為 PNG
            for i, img in enumerate(images):
                page_path = page_output_dir / f"page_{i+1:03d}.png"
                img.save(page_path, "PNG")
                image_list.append(str(page_path))
            
            print(f"✅ PDF 轉換完成，共 {len(image_list)} 頁")
            progress(0.2, desc=f"✅ PDF 轉換完成（共 {len(image_list)} 頁）")
            
        except Exception as e:
            return f"❌ [PDF 轉換錯誤] {str(e)}"
    
    elif processing_path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        # 圖片檔案處理
        print("🖼️  偵測到圖片檔案")
        progress(0.15, desc="🖼️ 正在讀取圖片...")
        image_list.append(str(processing_path))
        progress(0.2, desc="✅ 圖片讀取完成")
    
    else:
        return f"❌ [錯誤] 不支援的檔案格式：{processing_path.suffix}\n支援格式：PDF, PNG, JPG, JPEG, BMP, TIFF"
    
    # 驗證是否有圖片可處理
    if not image_list:
        return "❌ [錯誤] 沒有可處理的圖片內容"
    
    # === 階段 3：執行 OCR 辨識 (25-90%) ===
    print(f"\n{'=' * 80}")
    print(f"🚀 開始執行 OCR 辨識")
    print(f"   提示詞：{user_prompt}")
    print(f"   總頁數：{len(image_list)}")
    print(f"{'=' * 80}\n")
    
    progress(0.25, desc="🚀 開始執行 OCR 辨識...")
    
    # 執行 OCR 處理
    raw_result = run_ocr_on_images(
        model_obj, 
        tokenizer_obj, 
        image_list, 
        user_prompt, 
        progress
    )
    
    # === 階段 4：清理結果 (92%) ===
    progress(0.92, desc="🔧 正在清理輸出結果...")
    print("\n🔧 正在執行結果清理...")
    cleaned_result = clean_ocr_output(raw_result)
    
    # === 階段 5：完成 (100%) ===
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 處理完成！")
    print(f"   總耗時：{elapsed_time:.2f} 秒")
    print(f"{'=' * 80}\n")
    
    progress(1.0, desc=f"🎉 完成！總耗時 {elapsed_time:.2f} 秒")
    
    return cleaned_result


# ===============================================================================
# 第四部分：Gradio 網頁介面
# ===============================================================================

print("=" * 80)
print("🌐 正在建立 Gradio 網頁介面...")
print("=" * 80)

# 預設提示詞
DEFAULT_PROMPT = "Convert the document to markdown."

# 使用 Blocks 建立自訂介面
with gr.Blocks(title="DeepSeek OCR 網頁應用程式") as web_interface:
    
    # === 標題區域 ===
    gr.Markdown("# 🔍 DeepSeek OCR 網頁應用程式")
    gr.Markdown("### 📊 進度條會在處理時顯示於此區域上方")
    gr.Markdown(
        "上傳您的文件（PDF 或圖片），並提供適當的「提示詞」來指導 OCR 辨識。"
    )
    
    # === 輸入與輸出區域 ===
    with gr.Row():
        # 左側：輸入區
        with gr.Column():
            file_input = gr.File(
                label="📁 上傳檔案",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
            )
            prompt_input = gr.Textbox(
                label="💬 提示詞（Prompt）",
                value=DEFAULT_PROMPT,
                lines=3,
                placeholder="例如：Convert the document to markdown.\n或：Extract all text from the image."
            )
            submit_btn = gr.Button(
                "🚀 開始辨識",
                variant="primary",
                size="lg"
            )
        
        # 右側：輸出區
        with gr.Column():
            output_display = gr.Markdown(
                label="📄 辨識結果",
                value="*辨識結果將顯示於此*"
            )
    
    # === 說明區域 ===
    gr.Markdown("""
    ---
    ### 📍 使用說明
    
    **進度條位置**
    - 進度條會出現在網頁最上方（標題下方）
    - 顯示為藍色或綠色的橫條，附帶百分比和階段說明
    - 處理完成後會自動消失
    
    **處理階段**
    1. 📁 **讀取檔案**（0-20%）
    2. 📄 **轉換 PDF**（僅 PDF 檔案）或 🖼️ **讀取圖片**
    3. 🚀 **開始 OCR 辨識**（25%）
    4. 🔄 **逐頁處理**（25-90%）- 會動態顯示當前進度
    5. 🔧 **清理結果**（92%）
    6. 🎉 **完成**（100%）
    
    **支援的檔案格式**
    - PDF 文件（需要 Poppler 工具）
    - 圖片檔案：PNG、JPG、JPEG、BMP、TIFF
    
    **提示詞範例**
    - `Convert the document to markdown.` - 轉換為 Markdown 格式
    - `Extract all text from the image.` - 提取所有文字
    - `Transcribe the handwritten text.` - 辨識手寫文字
    - `Convert the table to markdown format.` - 將表格轉為 Markdown
    """)
    
    # === 事件綁定 ===
    def process_with_progress(file, prompt, progress=gr.Progress()):
        """
        包裝函數，讓 Gradio 能夠注入進度條物件
        """
        return process_file(file, prompt, model, tokenizer, progress)
    
    submit_btn.click(
        fn=process_with_progress,
        inputs=[file_input, prompt_input],
        outputs=output_display
    )

print("✅ Gradio 介面建立完成")
print()


# ===============================================================================
# 第五部分：應用程式啟動
# ===============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 啟動 DeepSeek OCR 網頁應用程式")
    print("=" * 80)
    print()
    print("📍 請在瀏覽器中開啟以下網址：")
    print("   👉 http://127.0.0.1:7860")
    print()
    print("💡 使用提示：")
    print("   • 上傳 PDF 或圖片檔案")
    print("   • 輸入適當的提示詞（或使用預設值）")
    print("   • 點擊「開始辨識」按鈕")
    print("   • 觀察頁面上方的進度條")
    print("   • 等待辨識完成，結果會顯示在右側")
    print()
    print("=" * 80)
    print()
    
    # 啟動 Gradio 應用程式
    web_interface.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True
    )
