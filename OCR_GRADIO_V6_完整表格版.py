# ===============================================================================
# 檔案名稱：OCR_GRADIO_V6_完整表格版.py
# 說明：DeepSeek OCR 網頁應用程式（支援表格、圖片、文字完整識別）
# 版本：6.0 - 完整表格版
# 最後更新：2025-01-14
# ===============================================================================

"""
程式碼架構說明：
├── 第一部分：匯入套件與環境設定
├── 第二部分：簡繁轉換工具初始化
├── 第三部分：模型載入與初始化
├── 第四部分：核心處理函數
│   ├── 4.1 簡體轉繁體函數
│   ├── 4.2 圖片文字與表格完整識別
│   ├── 4.3 結果清理與格式化
│   └── 4.4 主處理流程
├── 第五部分：Gradio 網頁介面
└── 第六部分：應用程式啟動

特色功能：
1. 完整繁體中文介面，無任何簡體字
2. 辨識結果自動轉換為繁體中文
3. 完整識別文字、表格、圖片說明
4. 表格自動轉換為 Markdown 格式
5. 保留原始排版與段落結構
6. 支援多頁文件批次處理
7. 進度條即時顯示處理狀態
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
print("📦 正在匯入必要的程式套件...")
print("=" * 80)

# -------------------------------------------------------------------------------
# 1.1 簡繁轉換套件載入
# -------------------------------------------------------------------------------
try:
    import opencc
    OPENCC_AVAILABLE = True
    print("✅ OpenCC 簡繁轉換套件載入成功")
except ImportError:
    OPENCC_AVAILABLE = False
    print("⚠️  [警告] 找不到 'opencc-python-reimplemented' 套件")
    print("    簡繁轉換功能將無法使用")
    print("    請執行：pip install opencc-python-reimplemented")

# -------------------------------------------------------------------------------
# 1.2 PDF 處理套件載入
# -------------------------------------------------------------------------------
try:
    from pdf2image import convert_from_path
    from pdf2image.exceptions import PDFInfoNotInstalledError
    PDF_SUPPORT_ENABLED = True
    print("✅ PDF 處理套件 'pdf2image' 載入成功")
except ImportError:
    PDF_SUPPORT_ENABLED = False
    print("⚠️  [警告] 找不到 'pdf2image' 套件")
    print("    PDF 處理功能將無法使用")
    print("    請執行：pip install pdf2image")
except PDFInfoNotInstalledError:
    PDF_SUPPORT_ENABLED = False
    print("=" * 80)
    print("⚠️  [嚴重錯誤] 找不到 'poppler' 工具")
    print("    PDF 處理需要 Poppler 才能運作")
    print("=" * 80)

# -------------------------------------------------------------------------------
# 1.3 深度學習模型套件載入
# -------------------------------------------------------------------------------
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

print("✅ Transformers 深度學習套件載入成功")

# -------------------------------------------------------------------------------
# 1.4 建立暫存目錄
# -------------------------------------------------------------------------------
web_temp_dir = Path("gradio_temp")
web_temp_dir.mkdir(exist_ok=True)
print(f"✅ 暫存目錄建立於：{web_temp_dir.resolve()}")

print("=" * 80)
print()


# ===============================================================================
# 第二部分：簡繁轉換工具初始化
# ===============================================================================

print("=" * 80)
print("🔄 正在初始化簡繁轉換工具...")
print("=" * 80)

if OPENCC_AVAILABLE:
    try:
        s2t_converter = opencc.OpenCC('s2twp')
        print("✅ OpenCC 簡繁轉換器初始化成功")
        print("   轉換模式：簡體中文 → 繁體中文（台灣標準）")
    except Exception as e:
        print(f"⚠️  OpenCC 初始化失敗：{e}")
        OPENCC_AVAILABLE = False
else:
    print("⚠️  OpenCC 不可用，辨識結果可能包含簡體字")

print("=" * 80)
print()


# ===============================================================================
# 第三部分：模型載入與初始化
# ===============================================================================

print("=" * 80)
print("🤖 正在載入 DeepSeek OCR 深度學習模型...")
print("=" * 80)

model_name = 'deepseek-ai/DeepSeek-OCR'

print("📝 步驟 1/2：正在載入 Tokenizer（文字編碼器）...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✅ Tokenizer 載入完成")

print("🔧 步驟 2/2：正在載入 OCR 辨識模型（4-bit 量化版本）...")
print("   此步驟可能需要數分鐘，請耐心等候...")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"✅ 偵測到 GPU：{gpu_name}")
    print(f"   顯示記憶體：{vram_gb:.1f} GB")
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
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
        print("✅ 模型已成功載入至 GPU（使用 4-bit 量化）")
    except Exception as e:
        print(f"\n❌ [GPU 載入失敗] {e}")
        exit()
else:
    print("⚠️  警告：未偵測到 CUDA GPU")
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
# 第四部分：核心處理函數
# ===============================================================================

# -------------------------------------------------------------------------------
# 4.1 簡體轉繁體函數
# -------------------------------------------------------------------------------
def convert_to_traditional_chinese(text):
    """將文字轉換為繁體中文（台灣標準）"""
    if not text or not isinstance(text, str):
        return text
    
    if OPENCC_AVAILABLE:
        try:
            return s2t_converter.convert(text)
        except Exception as e:
            print(f"⚠️  簡繁轉換錯誤：{e}")
            return text
    else:
        # 基本字典轉換（備用）
        simplified_to_traditional = {
            '个': '個', '为': '為', '产': '產', '从': '從', '仅': '僅',
            '书': '書', '买': '買', '们': '們', '会': '會', '体': '體',
            '国': '國', '图': '圖', '时': '時', '间': '間', '说': '說',
            '这': '這', '那': '那', '来': '來', '对': '對', '开': '開',
            '关': '關', '门': '門', '问': '問', '题': '題', '总': '總',
            '结': '結', '构': '構', '应': '應', '该': '該', '当': '當',
            '两': '兩', '表': '表', '格': '格', '数': '數', '据': '據',
        }
        result = text
        for simp, trad in simplified_to_traditional.items():
            result = result.replace(simp, trad)
        return result


# -------------------------------------------------------------------------------
# 4.2 圖片文字與表格完整識別函數
# -------------------------------------------------------------------------------
def run_full_ocr_with_tables(model_obj, tokenizer_obj, image_list, prompt, progress_callback=None):
    """
    對多張圖片執行完整 OCR 識別（包含文字、表格、圖片說明）
    
    功能特色：
    - 完整識別圖片中的所有文字內容
    - 自動識別並轉換表格為 Markdown 格式
    - 識別圖片說明與註解
    - 自動將簡體字轉換為繁體字
    - 保留原始排版結構與段落
    
    提示詞建議：
    - "Convert the document to markdown, preserve all tables and formatting."
    - "Extract all text and convert tables to markdown format."
    - "OCR this document and maintain the original layout including tables."
    """
    all_page_results = []
    
    # 使用專門針對表格優化的提示詞
    if "table" not in prompt.lower() and "表格" not in prompt:
        # 如果使用者的提示詞沒有提到表格，自動加入表格處理指示
        enhanced_prompt = f"{prompt} Preserve all tables and convert them to markdown format."
    else:
        enhanced_prompt = prompt
    
    full_prompt = f"<image>\n<|grounding|>{enhanced_prompt}"
    
    print(f"\n{'=' * 80}")
    print(f"🔍 原始提示詞：{prompt}")
    print(f"📋 增強提示（含表格處理）：{enhanced_prompt}")
    print(f"🔄 簡繁轉換：{'啟用' if OPENCC_AVAILABLE else '部分支援'}")
    print(f"📊 表格識別：啟用")
    print(f"{'=' * 80}\n")
    
    total_pages = len(image_list)
    
    for page_index, img_path_str in enumerate(image_list):
        page_num = page_index + 1
        img_path = Path(img_path_str)
        
        print(f"📄 正在處理第 {page_num}/{total_pages} 頁...")
        print(f"   檔案路徑：{img_path}")
        
        if progress_callback is not None:
            current_progress = 0.25 + (page_index / total_pages) * 0.65
            progress_callback(
                current_progress, 
                desc=f"🔄 正在辨識第 {page_num}/{total_pages} 頁（含表格）並轉換為繁體..."
            )
        
        output_buffer = io.StringIO()
        try:
            with redirect_stdout(output_buffer):
                model_obj.infer(
                    tokenizer_obj,
                    prompt=full_prompt,
                    image_file=str(img_path),
                    output_path=str(web_temp_dir / f"page_{page_num}_result"),
                    base_size=1024,      # 高解析度以確保表格清晰
                    image_size=640,
                    save_results=False,
                    crop_mode='crop'
                )
            
            captured_output = output_buffer.getvalue()
            result_delimiter = "=====================\n"
            last_delimiter_pos = captured_output.rfind(result_delimiter)
            
            page_result = ""
            if last_delimiter_pos != -1:
                page_result = captured_output[last_delimiter_pos + len(result_delimiter):].strip()
            
            if page_result:
                # 轉換為繁體中文
                traditional_result = convert_to_traditional_chinese(page_result)
                
                # 檢查是否包含表格
                has_table = "|" in traditional_result and "---" in traditional_result
                table_indicator = " 📊 (含表格)" if has_table else ""
                
                all_page_results.append(f"## 第 {page_num} 頁{table_indicator}\n\n{traditional_result}")
                print(f"   ✅ 第 {page_num} 頁辨識成功並轉換為繁體{table_indicator}")
                print(f"   📊 識別到 {len(traditional_result)} 個字元")
            else:
                if full_prompt in captured_output:
                    all_page_results.append(f"## 第 {page_num} 頁\n\n*此頁面可能沒有文字內容，或文字無法識別*")
                    print(f"   ⚠️  第 {page_num} 頁：未識別到文字內容")
                else:
                    all_page_results.append(f"## 第 {page_num} 頁\n\n*此頁面辨識結果為空*")
                    print(f"   ⚠️  第 {page_num} 頁：辨識結果為空")
                    
        except Exception as e:
            error_message = f"## 第 {page_num} 頁\n\n**錯誤：辨識失敗**\n\n錯誤訊息：`{str(e)}`"
            all_page_results.append(error_message)
            print(f"   ❌ 第 {page_num} 頁發生錯誤：{e}")
    
    if progress_callback is not None:
        progress_callback(0.9, desc="✅ 所有頁面辨識完成，正在整理表格與繁體結果...")
    
    print(f"\n{'=' * 80}")
    print(f"✅ 完成 {total_pages} 頁的文字與表格辨識")
    print(f"{'=' * 80}\n")
    
    return "\n\n---\n\n".join(all_page_results)


# -------------------------------------------------------------------------------
# 4.3 結果清理與格式化函數
# -------------------------------------------------------------------------------
def clean_and_format_result(raw_text):
    """清理 OCR 辨識結果，移除特殊標記，確保繁體輸出"""
    pattern = re.compile(
        r"<\|det\|>\[\[.*?\]\]<\|/det\|>\s*(.*?)(?=<\|ref\|>|$)", 
        re.DOTALL
    )
    
    matches = pattern.findall(raw_text)
    
    if not matches:
        if "<|ref|>" in raw_text or "<|det|>" in raw_text:
            cleaned = raw_text
            for tag in ["<|det|>", "<|/det|>", "<|ref|>", "<|/ref|>", "<image>", "<|grounding|>"]:
                cleaned = cleaned.replace(tag, "")
            cleaned = re.sub(r'\[\[.*?\]\]', '', cleaned)
            return convert_to_traditional_chinese(cleaned.strip())
        else:
            return convert_to_traditional_chinese(raw_text.strip())
    
    cleaned_text_segments = []
    for text_segment in matches:
        clean_text = text_segment.strip()
        if clean_text and not clean_text.startswith("<|"):
            cleaned_text_segments.append(clean_text)
    
    if cleaned_text_segments:
        merged_text = "\n".join(cleaned_text_segments)
        return convert_to_traditional_chinese(merged_text)
    else:
        return "*（辨識結果經過清理後無有效內容）*"


# -------------------------------------------------------------------------------
# 4.4 主處理流程函數
# -------------------------------------------------------------------------------
def process_uploaded_file(uploaded_file, user_prompt, model_obj, tokenizer_obj, progress=gr.Progress()):
    """處理使用者上傳的檔案，執行 OCR 並確保結果為繁體中文"""
    if uploaded_file is None:
        return "❌ **錯誤：未上傳檔案**\n\n請選擇 PDF 文件或圖片檔案後再進行辨識。"
    
    start_time = time.time()
    
    progress(0, desc="📁 正在讀取上傳的檔案...")
    
    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    shutil.copy(uploaded_file.name, processing_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 收到檔案：{original_filename}")
    print(f"📂 檔案大小：{processing_path.stat().st_size / 1024:.1f} KB")
    print(f"{'=' * 80}\n")
    
    image_file_list = []
    file_extension = processing_path.suffix.lower()
    
    if file_extension == ".pdf":
        print("📄 偵測到 PDF 文件，開始轉換為圖片...")
        progress(0.1, desc="📄 正在將 PDF 轉換為圖片格式...")
        
        if not PDF_SUPPORT_ENABLED:
            return "❌ **PDF 轉換錯誤**\n\nPoppler 工具未正確安裝。"
        
        try:
            pdf_images = convert_from_path(str(processing_path), dpi=200, fmt='png')
            pdf_pages_dir = web_temp_dir / "pdf_pages"
            pdf_pages_dir.mkdir(exist_ok=True)
            
            for page_idx, page_image in enumerate(pdf_images):
                page_number = page_idx + 1
                page_path = pdf_pages_dir / f"page_{page_number:03d}.png"
                page_image.save(page_path, "PNG")
                image_file_list.append(str(page_path))
                print(f"   ✅ 已轉換第 {page_number} 頁")
            
            print(f"\n✅ PDF 轉換完成，共 {len(image_file_list)} 頁")
            progress(0.2, desc=f"✅ PDF 轉換完成（共 {len(image_file_list)} 頁）")
            
        except Exception as e:
            return f"❌ **PDF 轉換錯誤**\n\n```\n{str(e)}\n```"
    
    elif file_extension in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"]:
        print(f"🖼️  偵測到圖片檔案：{file_extension.upper()}")
        progress(0.15, desc="🖼️ 正在讀取圖片檔案...")
        image_file_list.append(str(processing_path))
        progress(0.2, desc="✅ 圖片讀取完成")
    else:
        return f"❌ **不支援的檔案格式：** `{file_extension}`"
    
    if not image_file_list:
        return "❌ **錯誤：沒有可處理的圖片內容**"
    
    print(f"\n{'=' * 80}")
    print(f"🚀 開始執行 OCR 辨識（含表格、繁體轉換）")
    print(f"📋 辨識提示詞：{user_prompt}")
    print(f"📊 待處理頁數：{len(image_file_list)}")
    print(f"⚙️  辨識參數：base_size=1024, image_size=640（高品質模式）")
    print(f"📊 表格識別：啟用")
    print(f"🔄 簡繁轉換：{'啟用 (OpenCC)' if OPENCC_AVAILABLE else '部分支援'}")
    print(f"{'=' * 80}\n")
    
    progress(0.25, desc="🚀 開始執行 OCR 辨識（含表格處理）...")
    
    raw_ocr_result = run_full_ocr_with_tables(
        model_obj, 
        tokenizer_obj, 
        image_file_list, 
        user_prompt, 
        progress
    )
    
    progress(0.92, desc="🔧 正在清理結果並確認繁體轉換...")
    print("\n🔧 正在執行結果清理與繁體確認...")
    
    final_cleaned_result = clean_and_format_result(raw_ocr_result)
    
    end_time = time.time()
    elapsed_seconds = end_time - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 文字與表格辨識完成！")
    print(f"⏱️  總耗時：{elapsed_seconds:.2f} 秒")
    print(f"📊 平均每頁：{elapsed_seconds/len(image_file_list):.2f} 秒")
    print(f"📝 辨識字數：{len(final_cleaned_result)} 字元")
    print(f"{'=' * 80}\n")
    
    progress(1.0, desc=f"🎉 完成！總耗時 {elapsed_seconds:.2f} 秒")
    
    result_header = (
        f"# 📄 OCR 文字與表格辨識結果（繁體中文）\n\n"
        f"**檔案名稱：** {original_filename}\n"
        f"**處理頁數：** {len(image_file_list)} 頁\n"
        f"**處理時間：** {elapsed_seconds:.2f} 秒\n"
        f"**辨識字數：** {len(final_cleaned_result)} 字元\n"
        f"**輸出格式：** 繁體中文（台灣標準）\n"
        f"**表格處理：** ✅ 已啟用（自動轉換為 Markdown）\n"
        f"**簡繁轉換：** {'✅ 已啟用 (OpenCC)' if OPENCC_AVAILABLE else '⚠️ 部分支援'}\n\n"
        f"---\n\n"
    )
    
    return result_header + final_cleaned_result


# ===============================================================================
# 第五部分：Gradio 網頁介面
# ===============================================================================

print("=" * 80)
print("🌐 正在建立 Gradio 網頁使用者介面...")
print("=" * 80)

# 預設提示詞（針對表格優化）
DEFAULT_PROMPT = "Convert the document to markdown, preserve all tables and formatting."

with gr.Blocks(
    title="DeepSeek OCR 完整表格版",
    theme=gr.themes.Soft()
) as web_interface:
    
    gr.Markdown("# 🔍 DeepSeek OCR 文字與表格辨識系統")
    gr.Markdown("## 完整表格版 - 支援文字、表格、圖片完整識別")
    gr.Markdown("### 📊 進度條會在處理時顯示於此區域上方")
    
    gr.Markdown("""
    **功能特色：**
    - ✅ 完整繁體中文介面，無任何簡體字
    - ✅ **辨識結果自動轉換為繁體中文（台灣標準）**
    - ✅ **完整識別表格並轉換為 Markdown 格式** 📊
    - ✅ 識別圖片中的所有文字內容
    - ✅ 識別圖片說明與註解
    - ✅ 保留原始排版與段落結構
    - ✅ 支援 PDF 多頁文件批次處理
    - ✅ 使用 OpenCC 專業簡繁轉換引擎
    """)
    
    if not OPENCC_AVAILABLE:
        gr.Markdown("""
        ---
        ⚠️ **注意：OpenCC 簡繁轉換套件未安裝**
        
        請執行：`pip install opencc-python-reimplemented`
        
        安裝後重新啟動程式即可啟用完整轉換功能。
        ---
        """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="📁 上傳檔案（支援含表格的 PDF 與圖片）",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"],
                file_count="single"
            )
            
            prompt_textbox = gr.Textbox(
                label="💬 辨識提示詞（Prompt）",
                value=DEFAULT_PROMPT,
                lines=5,
                placeholder="針對表格優化的提示詞範例：\n"
                           "- Convert the document to markdown, preserve all tables.\n"
                           "- Extract all text and tables, convert tables to markdown.\n"
                           "- OCR this document including all tables and formatting.\n"
                           "- 將文件轉換為 Markdown，保留所有表格。",
                info="提示詞會影響辨識結果，建議包含 'table' 或 '表格' 關鍵字以優化表格識別"
            )
            
            process_button = gr.Button(
                "🚀 開始辨識（繁體輸出 + 表格）",
                variant="primary",
                size="lg"
            )
            
            gr.Markdown("""
            ---
            **使用說明：**
            1. 上傳含有表格的 PDF 或圖片檔案
            2. 使用預設提示詞（已針對表格優化）
            3. 點擊「開始辨識」執行
            4. **表格自動轉換為 Markdown 格式**
            5. **辨識結果自動轉為繁體中文**
            6. 等待處理完成，查看右側結果
            
            **表格識別提示：**
            - 確保表格圖片清晰
            - 建議 DPI ≥ 200
            - 表格線條清楚完整效果最佳
            """)
        
        with gr.Column(scale=1):
            result_output = gr.Markdown(
                label="📄 辨識結果（繁體中文 + Markdown 表格）",
                value="*辨識結果將顯示於此*\n\n"
                      "表格會自動轉換為 Markdown 格式，方便複製使用。\n\n"
                      "請上傳檔案並開始辨識。"
            )
    
    gr.Markdown("""
    ---
    ## 📊 表格識別說明
    
    ### ✨ 表格處理功能
    
    本程式會自動：
    1. **偵測表格結構** - 識別表格的行列
    2. **提取表格內容** - 識別每個儲存格的文字
    3. **轉換為 Markdown** - 自動轉換為 Markdown 表格格式
    4. **簡繁轉換** - 將表格內容轉換為繁體中文
    
    ### 📋 Markdown 表格範例
    
    **原始表格：**（PDF 或圖片中的表格）
    
    ```
    ┌──────┬──────┬──────┐
    │ 項目 │ 數量 │ 金額 │
    ├──────┼──────┼──────┤
    │ A產品│  10  │ 1000 │
    │ B產品│  20  │ 2000 │
    └──────┴──────┴──────┘
    ```
    
    **辨識結果：**（Markdown 格式）
    
    ```markdown
    | 項目 | 數量 | 金額 |
    |------|------|------|
    | A產品 | 10 | 1000 |
    | B產品 | 20 | 2000 |
    ```
    
    **顯示效果：**
    
    | 項目 | 數量 | 金額 |
    |------|------|------|
    | A產品 | 10 | 1000 |
    | B產品 | 20 | 2000 |
    
    ### 🎯 最佳實踐
    
    **取得最佳表格識別效果：**
    
    1. **圖片品質**
       - 使用高解析度掃描（建議 ≥ 200 DPI）
       - 確保表格線條清晰可見
       - 避免模糊或傾斜的圖片
    
    2. **提示詞優化**
       - 包含 "table" 或 "表格" 關鍵字
       - 明確要求 Markdown 格式
       - 範例：`"Convert all tables to markdown format"`
    
    3. **表格類型**
       - ✅ 支援：規則表格、簡單表格
       - ✅ 支援：合併儲存格（有限支援）
       - ⚠️ 複雜：多層表頭、不規則表格
    
    ### 💬 推薦提示詞
    
    **英文提示詞：**
    - `Convert the document to markdown, preserve all tables and formatting.`
    - `Extract all text and convert tables to markdown format.`
    - `OCR this document including all tables, maintain the table structure.`
    - `Transcribe the document with tables in markdown syntax.`
    
    **繁體中文提示詞：**
    - `將文件轉換為 Markdown 格式，保留所有表格。`
    - `提取所有文字並將表格轉為 Markdown 格式。`
    - `辨識文件中的所有表格並保持表格結構。`
    
    ### 🔧 故障排除
    
    **Q1: 表格沒有被識別出來？**
    - 確認提示詞包含 "table" 或 "表格"
    - 提高圖片解析度
    - 確保表格線條清晰
    
    **Q2: 表格格式不正確？**
    - 檢查原始表格是否規則
    - 嘗試調整掃描角度
    - 使用更明確的提示詞
    
    **Q3: 表格內容有缺漏？**
    - 提高 PDF 轉換 DPI（目前 200）
    - 確保文字清晰可辨
    - 分頁處理大型表格
    
    ### 📝 版本資訊
    
    - **版本：** 6.0 完整表格版
    - **更新日期：** 2025-01-14
    - **模型：** DeepSeek-OCR
    - **轉換引擎：** OpenCC (s2twp)
    - **特色：** 文字、表格、圖片完整識別 + 強制繁體輸出
    """)
    
    def process_with_progress_bar(file, prompt, progress=gr.Progress()):
        return process_uploaded_file(file, prompt, model, tokenizer, progress)
    
    process_button.click(
        fn=process_with_progress_bar,
        inputs=[file_upload, prompt_textbox],
        outputs=result_output
    )

print("✅ Gradio 網頁介面建立完成")
print()


# ===============================================================================
# 第六部分：應用程式啟動
# ===============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 啟動 DeepSeek OCR 完整表格版")
    print("=" * 80)
    print()
    print("📍 請在瀏覽器中開啟以下網址：")
    print("   👉 http://127.0.0.1:7860")
    print()
    print("✨ 功能特色：")
    print("   • 完整繁體中文介面")
    print("   • 辨識結果自動轉換為繁體中文（台灣標準）")
    print("   • **完整識別表格並轉換為 Markdown 格式** 📊")
    print("   • 識別圖片中的所有文字內容")
    print("   • 保留原始排版與段落結構")
    print("   • 使用 OpenCC 專業簡繁轉換引擎")
    print()
    print("📊 表格識別：")
    print("   ✅ 自動偵測表格結構")
    print("   ✅ 轉換為 Markdown 表格格式")
    print("   ✅ 支援多頁 PDF 中的多個表格")
    print("   💡 建議使用高解析度圖片（≥ 200 DPI）")
    print()
    print("🔄 簡繁轉換狀態：")
    if OPENCC_AVAILABLE:
        print("   ✅ OpenCC 已啟用 - 完整支援簡繁轉換")
    else:
        print("   ⚠️  OpenCC 未安裝 - 使用基本轉換")
        print("   💡 建議執行：pip install opencc-python-reimplemented")
    print()
    print("=" * 80)
    print()
    
    web_interface.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True,
        inbrowser=True
    )
