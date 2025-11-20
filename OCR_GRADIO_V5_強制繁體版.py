# ===============================================================================
# 檔案名稱：OCR_GRADIO_V5_強制繁體版.py
# 說明：DeepSeek OCR 網頁應用程式（辨識結果強制轉換為繁體中文）
# 版本：5.0 - 強制繁體版
# 最後更新：2025-01-14
# ===============================================================================

"""
程式碼架構說明：
├── 第一部分：匯入套件與環境設定
├── 第二部分：簡繁轉換工具初始化
├── 第三部分：模型載入與初始化
├── 第四部分：核心處理函數
│   ├── 4.1 簡體轉繁體函數
│   ├── 4.2 圖片文字完整識別函數
│   ├── 4.3 結果清理與繁體轉換
│   └── 4.4 主處理流程
├── 第五部分：Gradio 網頁介面
└── 第六部分：應用程式啟動

特色功能：
1. 完整繁體中文介面，無任何簡體字
2. 辨識結果自動轉換為繁體中文
3. 完整識別圖片中所有文字內容
4. 保留原始排版與段落結構
5. 支援多頁文件批次處理
6. 進度條即時顯示處理狀態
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
    print("    或執行：pip install OpenCC")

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
    print("    ")
    print("    Windows 安裝方式：")
    print("    1. 下載 Poppler：https://github.com/oschwartz10612/poppler-windows/releases")
    print("    2. 解壓縮到 C:\\poppler")
    print("    3. 將 C:\\poppler\\Library\\bin 加入系統 PATH 環境變數")
    print("    4. 重新啟動電腦")
    print("    ")
    print("    macOS 安裝方式：")
    print("    執行指令：brew install poppler")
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
        # 初始化 OpenCC 轉換器（簡體轉繁體台灣標準）
        s2t_converter = opencc.OpenCC('s2twp')  # Simplified to Traditional (Taiwan, with Phrases)
        print("✅ OpenCC 簡繁轉換器初始化成功")
        print("   轉換模式：簡體中文 → 繁體中文（台灣標準）")
    except Exception as e:
        print(f"⚠️  OpenCC 初始化失敗：{e}")
        print("   將使用備用轉換方法")
        OPENCC_AVAILABLE = False
else:
    print("⚠️  OpenCC 不可用，辨識結果可能包含簡體字")
    print("   建議安裝：pip install opencc-python-reimplemented")

print("=" * 80)
print()


# ===============================================================================
# 第三部分：模型載入與初始化
# ===============================================================================

print("=" * 80)
print("🤖 正在載入 DeepSeek OCR 深度學習模型...")
print("=" * 80)

model_name = 'deepseek-ai/DeepSeek-OCR'

# -------------------------------------------------------------------------------
# 3.1 載入 Tokenizer（文字編碼器）
# -------------------------------------------------------------------------------
print("📝 步驟 1/2：正在載入 Tokenizer（文字編碼器）...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✅ Tokenizer 載入完成")

# -------------------------------------------------------------------------------
# 3.2 載入 OCR 模型（支援 4-bit 量化，適用於 6GB 顯示卡）
# -------------------------------------------------------------------------------
print("🔧 步驟 2/2：正在載入 OCR 辨識模型（4-bit 量化版本）...")
print("   此步驟可能需要數分鐘，請耐心等候...")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"✅ 偵測到 GPU：{gpu_name}")
    print(f"   顯示記憶體：{vram_gb:.1f} GB")
    
    # 針對 GTX 1660 及類似顯示卡的最佳化設定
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
        print(f"   模型已設定為評估模式（evaluation mode）")
    except Exception as e:
        print("\n" + "=" * 80)
        print("❌ [GPU 載入失敗]")
        print(f"   錯誤訊息：{e}")
        print("   ")
        print("   可能原因：")
        print("   1. 顯示記憶體不足（建議至少 6GB）")
        print("   2. CUDA 驅動程式版本不相容")
        print("   3. PyTorch 未正確安裝 CUDA 版本")
        print("   ")
        print("   程式即將結束")
        print("=" * 80)
        exit()
else:
    print("⚠️  警告：未偵測到支援 CUDA 的 GPU")
    print("   模型將在 CPU 上運作（速度會非常緩慢）")
    print("   建議使用具備 NVIDIA GPU 的電腦以獲得最佳效能")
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
    """
    將文字轉換為繁體中文（台灣標準）
    
    功能說明：
    - 使用 OpenCC 進行簡繁轉換
    - 支援詞彙級別的轉換（不只是字元轉換）
    - 使用台灣慣用詞彙
    
    參數：
        text: 待轉換的文字（可能包含簡體字）
    
    回傳：
        str: 轉換後的繁體中文文字
    """
    if not text or not isinstance(text, str):
        return text
    
    if OPENCC_AVAILABLE:
        try:
            # 使用 OpenCC 進行轉換
            traditional_text = s2t_converter.convert(text)
            return traditional_text
        except Exception as e:
            print(f"⚠️  簡繁轉換錯誤：{e}")
            print("   回傳原始文字")
            return text
    else:
        # OpenCC 不可用時，使用基本的字元對照表
        # 這裡只處理最常見的簡體字
        simplified_to_traditional = {
            '个': '個', '为': '為', '产': '產', '从': '從', '仅': '僅',
            '书': '書', '买': '買', '乱': '亂', '争': '爭', '于': '於',
            '亏': '虧', '云': '雲', '亚': '亞', '产': '產', '亩': '畝',
            '仅': '僅', '仆': '僕', '仇': '讎', '仍': '仍', '从': '從',
            '仑': '侖', '仓': '倉', '仪': '儀', '们': '們', '价': '價',
            '众': '眾', '优': '優', '伙': '夥', '会': '會', '伛': '傴',
            '传': '傳', '伤': '傷', '伦': '倫', '伪': '偽', '伫': '佇',
            '体': '體', '余': '餘', '佛': '佛', '作': '作', '佣': '傭',
            '佥': '僉', '侠': '俠', '侣': '侶', '侥': '僥', '侦': '偵',
            '侧': '側', '侨': '僑', '侩': '儈', '侪': '儕', '侬': '儂',
            '俣': '俁', '俦': '儔', '俨': '儼', '俩': '倆', '俪': '儷',
            '俭': '儉', '债': '債', '倾': '傾', '偬': '傯', '偻': '僂',
            # ... 可以繼續擴充字典
        }
        
        result = text
        for simp, trad in simplified_to_traditional.items():
            result = result.replace(simp, trad)
        
        return result


# -------------------------------------------------------------------------------
# 4.2 圖片文字完整識別函數
# -------------------------------------------------------------------------------
def run_full_ocr_on_images(model_obj, tokenizer_obj, image_list, prompt, progress_callback=None):
    """
    對多張圖片執行完整 OCR 文字識別（辨識後自動轉為繁體）
    
    功能特色：
    - 完整識別圖片中的所有文字內容
    - 自動將簡體字轉換為繁體字
    - 保留原始排版結構與段落
    - 支援表格、圖表、多欄位等複雜排版
    - 即時顯示處理進度
    
    參數說明：
        model_obj: 已載入的 OCR 模型物件
        tokenizer_obj: 已載入的文字編碼器物件
        image_list: 圖片檔案路徑列表
        prompt: 使用者提供的辨識提示詞
        progress_callback: 進度回呼函數（可選）
    
    回傳值：
        str: 合併後的完整辨識結果（繁體中文 Markdown 格式）
    """
    all_page_results = []
    
    # 建立完整的辨識提示詞（加入模型所需的特殊標記）
    full_prompt = f"<image>\n<|grounding|>{prompt}"
    
    print(f"\n{'=' * 80}")
    print(f"🔍 辨識提示詞：{prompt}")
    print(f"📋 完整提示（含特殊標記）：{full_prompt}")
    print(f"🔄 簡繁轉換：{'啟用' if OPENCC_AVAILABLE else '部分支援'}")
    print(f"{'=' * 80}\n")
    
    total_pages = len(image_list)
    
    # 逐頁進行完整文字識別
    for page_index, img_path_str in enumerate(image_list):
        page_num = page_index + 1
        img_path = Path(img_path_str)
        
        print(f"📄 正在處理第 {page_num}/{total_pages} 頁...")
        print(f"   檔案路徑：{img_path}")
        
        # 更新進度條（處理進度從 25% 到 90%）
        if progress_callback is not None:
            current_progress = 0.25 + (page_index / total_pages) * 0.65
            progress_callback(
                current_progress, 
                desc=f"🔄 正在辨識第 {page_num}/{total_pages} 頁並轉換為繁體..."
            )
        
        # 執行 OCR 文字辨識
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
            
            # 從模型輸出中提取辨識結果
            captured_output = output_buffer.getvalue()
            
            # 尋找結果分隔符號
            result_delimiter = "=====================\n"
            last_delimiter_pos = captured_output.rfind(result_delimiter)
            
            page_result = ""
            if last_delimiter_pos != -1:
                # 提取分隔符號後的所有內容
                page_result = captured_output[last_delimiter_pos + len(result_delimiter):].strip()
            
            # 處理辨識結果
            if page_result:
                # 成功識別到文字內容，轉換為繁體中文
                traditional_result = convert_to_traditional_chinese(page_result)
                all_page_results.append(f"## 第 {page_num} 頁\n\n{traditional_result}")
                print(f"   ✅ 第 {page_num} 頁辨識成功並轉換為繁體")
                print(f"   📊 識別到 {len(traditional_result)} 個字元")
            else:
                # 未識別到明確的文字內容
                if full_prompt in captured_output:
                    all_page_results.append(f"## 第 {page_num} 頁\n\n*此頁面可能沒有文字內容，或文字無法識別*")
                    print(f"   ⚠️  第 {page_num} 頁：未識別到文字內容")
                else:
                    all_page_results.append(f"## 第 {page_num} 頁\n\n*此頁面辨識結果為空*")
                    print(f"   ⚠️  第 {page_num} 頁：辨識結果為空")
                    
        except Exception as e:
            # 處理辨識過程中的錯誤
            error_message = f"## 第 {page_num} 頁\n\n**錯誤：辨識失敗**\n\n錯誤訊息：`{str(e)}`"
            all_page_results.append(error_message)
            print(f"   ❌ 第 {page_num} 頁發生錯誤：{e}")
    
    # 完成所有頁面處理
    if progress_callback is not None:
        progress_callback(0.9, desc="✅ 所有頁面辨識完成，正在整理繁體結果...")
    
    print(f"\n{'=' * 80}")
    print(f"✅ 完成 {total_pages} 頁的文字辨識與繁體轉換")
    print(f"{'=' * 80}\n")
    
    # 合併所有頁面的辨識結果
    return "\n\n---\n\n".join(all_page_results)


# -------------------------------------------------------------------------------
# 4.3 結果清理與繁體轉換函數
# -------------------------------------------------------------------------------
def clean_and_format_result(raw_text):
    """
    清理 OCR 辨識結果，移除模型產生的特殊標記，並確保繁體輸出
    
    功能說明：
    - 移除 <|det|>、<|/det|>、<|ref|> 等特殊標記
    - 保留所有實際的文字內容
    - 維持原始的段落與換行
    - 再次確認簡繁轉換
    
    參數：
        raw_text: 原始 OCR 輸出文字
    
    回傳：
        str: 清理後的繁體中文純文字內容
    """
    # 使用正規表達式移除特殊標記
    pattern = re.compile(
        r"<\|det\|>\[\[.*?\]\]<\|/det\|>\s*(.*?)(?=<\|ref\|>|$)", 
        re.DOTALL
    )
    
    matches = pattern.findall(raw_text)
    
    if not matches:
        # 如果找不到特殊標記模式
        if "<|ref|>" in raw_text or "<|det|>" in raw_text:
            # 仍然包含特殊標記，嘗試簡單移除
            cleaned = raw_text
            for tag in ["<|det|>", "<|/det|>", "<|ref|>", "<|/ref|>", "<image>", "<|grounding|>"]:
                cleaned = cleaned.replace(tag, "")
            cleaned = re.sub(r'\[\[.*?\]\]', '', cleaned)
            # 轉換為繁體
            return convert_to_traditional_chinese(cleaned.strip())
        else:
            # 沒有特殊標記，直接轉換為繁體
            return convert_to_traditional_chinese(raw_text.strip())
    
    # 提取所有清理後的文字片段
    cleaned_text_segments = []
    for text_segment in matches:
        clean_text = text_segment.strip()
        if clean_text and not clean_text.startswith("<|"):
            cleaned_text_segments.append(clean_text)
    
    # 合併所有文字片段
    if cleaned_text_segments:
        merged_text = "\n".join(cleaned_text_segments)
        # 轉換為繁體中文
        return convert_to_traditional_chinese(merged_text)
    else:
        return "*（辨識結果經過清理後無有效內容）*"


# -------------------------------------------------------------------------------
# 4.4 主處理流程函數
# -------------------------------------------------------------------------------
def process_uploaded_file(uploaded_file, user_prompt, model_obj, tokenizer_obj, progress=gr.Progress()):
    """
    處理使用者上傳的檔案，執行 OCR 並確保結果為繁體中文
    
    處理流程：
    1. 驗證上傳的檔案
    2. 讀取並轉換檔案格式
    3. 執行完整 OCR 文字辨識
    4. 轉換為繁體中文
    5. 清理與格式化結果
    6. 回傳最終繁體辨識結果
    
    參數說明：
        uploaded_file: Gradio 上傳的檔案物件
        user_prompt: 使用者輸入的辨識提示詞
        model_obj: OCR 模型物件
        tokenizer_obj: 文字編碼器物件
        progress: Gradio 進度條物件
    
    回傳值：
        str: 完整的繁體中文辨識結果（Markdown 格式）
    """
    # ===================================================================
    # 階段 0：檔案驗證
    # ===================================================================
    if uploaded_file is None:
        return "❌ **錯誤：未上傳檔案**\n\n請選擇 PDF 文件或圖片檔案後再進行辨識。"
    
    start_time = time.time()
    
    # ===================================================================
    # 階段 1：讀取檔案（進度 0%）
    # ===================================================================
    progress(0, desc="📁 正在讀取上傳的檔案...")
    
    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    
    shutil.copy(uploaded_file.name, processing_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 收到檔案：{original_filename}")
    print(f"📂 檔案大小：{processing_path.stat().st_size / 1024:.1f} KB")
    print(f"💾 暫存路徑：{processing_path}")
    print(f"{'=' * 80}\n")
    
    image_file_list = []
    
    # ===================================================================
    # 階段 2：檔案格式處理（進度 10-20%）
    # ===================================================================
    file_extension = processing_path.suffix.lower()
    
    if file_extension == ".pdf":
        print("📄 偵測到 PDF 文件，開始轉換為圖片...")
        progress(0.1, desc="📄 正在將 PDF 轉換為圖片格式...")
        
        if not PDF_SUPPORT_ENABLED:
            error_msg = (
                "❌ **PDF 轉換錯誤**\n\n"
                "Poppler 工具未正確安裝，無法處理 PDF 檔案。\n\n"
                "**解決方式：**\n"
                "1. Windows：下載並安裝 Poppler，將 bin 資料夾加入 PATH\n"
                "2. macOS：執行 `brew install poppler`\n"
                "3. 重新啟動程式\n"
            )
            return error_msg
        
        try:
            pdf_images = convert_from_path(
                str(processing_path), 
                dpi=200,
                fmt='png'
            )
            
            pdf_pages_dir = web_temp_dir / "pdf_pages"
            pdf_pages_dir.mkdir(exist_ok=True)
            
            for page_idx, page_image in enumerate(pdf_images):
                page_number = page_idx + 1
                page_filename = f"page_{page_number:03d}.png"
                page_path = pdf_pages_dir / page_filename
                page_image.save(page_path, "PNG")
                image_file_list.append(str(page_path))
                print(f"   ✅ 已轉換第 {page_number} 頁")
            
            total_pages = len(image_file_list)
            print(f"\n✅ PDF 轉換完成，共 {total_pages} 頁")
            progress(0.2, desc=f"✅ PDF 轉換完成（共 {total_pages} 頁）")
            
        except Exception as e:
            error_msg = (
                f"❌ **PDF 轉換錯誤**\n\n"
                f"無法轉換 PDF 檔案。\n\n"
                f"**錯誤訊息：**\n"
                f"```\n{str(e)}\n```\n"
            )
            return error_msg
    
    elif file_extension in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"]:
        print(f"🖼️  偵測到圖片檔案：{file_extension.upper()}")
        progress(0.15, desc="🖼️ 正在讀取圖片檔案...")
        
        image_file_list.append(str(processing_path))
        
        print(f"✅ 圖片讀取完成")
        progress(0.2, desc="✅ 圖片讀取完成")
    
    else:
        error_msg = (
            f"❌ **不支援的檔案格式**\n\n"
            f"檔案格式：`{file_extension}`\n\n"
            f"**支援的格式：**\n"
            f"- PDF 文件：`.pdf`\n"
            f"- 圖片檔案：`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.gif`, `.webp`\n"
        )
        return error_msg
    
    if not image_file_list:
        return "❌ **錯誤：沒有可處理的圖片內容**"
    
    # ===================================================================
    # 階段 3：執行 OCR 並轉換為繁體（進度 25-90%）
    # ===================================================================
    print(f"\n{'=' * 80}")
    print(f"🚀 開始執行 OCR 文字辨識（含繁體轉換）")
    print(f"📋 辨識提示詞：{user_prompt}")
    print(f"📊 待處理頁數：{len(image_file_list)}")
    print(f"⚙️  辨識參數：base_size=1024, image_size=640（高品質模式）")
    print(f"🔄 簡繁轉換：{'啟用 (OpenCC)' if OPENCC_AVAILABLE else '部分支援'}")
    print(f"{'=' * 80}\n")
    
    progress(0.25, desc="🚀 開始執行 OCR 辨識並轉換為繁體...")
    
    # 執行完整 OCR 辨識（自動轉繁體）
    raw_ocr_result = run_full_ocr_on_images(
        model_obj, 
        tokenizer_obj, 
        image_file_list, 
        user_prompt, 
        progress
    )
    
    # ===================================================================
    # 階段 4：清理與再次確認繁體（進度 92%）
    # ===================================================================
    progress(0.92, desc="🔧 正在清理結果並確認繁體轉換...")
    print("\n🔧 正在執行結果清理與繁體確認...")
    
    final_cleaned_result = clean_and_format_result(raw_ocr_result)
    
    # ===================================================================
    # 階段 5：處理完成（進度 100%）
    # ===================================================================
    end_time = time.time()
    elapsed_seconds = end_time - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 文字辨識與繁體轉換完成！")
    print(f"⏱️  總耗時：{elapsed_seconds:.2f} 秒")
    print(f"📊 平均每頁：{elapsed_seconds/len(image_file_list):.2f} 秒")
    print(f"📝 辨識字數：{len(final_cleaned_result)} 字元")
    print(f"🔄 輸出格式：繁體中文（台灣標準）")
    print(f"{'=' * 80}\n")
    
    progress(1.0, desc=f"🎉 完成！總耗時 {elapsed_seconds:.2f} 秒")
    
    # 在結果前加上處理資訊
    result_header = (
        f"# 📄 OCR 文字辨識結果（繁體中文）\n\n"
        f"**檔案名稱：** {original_filename}\n"
        f"**處理頁數：** {len(image_file_list)} 頁\n"
        f"**處理時間：** {elapsed_seconds:.2f} 秒\n"
        f"**辨識字數：** {len(final_cleaned_result)} 字元\n"
        f"**輸出格式：** 繁體中文（台灣標準）\n"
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

DEFAULT_PROMPT = "Convert the document to markdown."

with gr.Blocks(
    title="DeepSeek OCR 強制繁體版",
    theme=gr.themes.Soft()
) as web_interface:
    
    gr.Markdown("# 🔍 DeepSeek OCR 文字辨識系統")
    gr.Markdown("## 強制繁體中文版 - 辨識結果自動轉換為繁體")
    gr.Markdown("### 📊 進度條會在處理時顯示於此區域上方")
    
    gr.Markdown("""
    **功能特色：**
    - ✅ 完整繁體中文介面，無任何簡體字
    - ✅ **辨識結果自動轉換為繁體中文（台灣標準）**
    - ✅ 使用 OpenCC 專業簡繁轉換引擎
    - ✅ 完整識別圖片中的所有文字內容
    - ✅ 保留原始排版與段落結構
    - ✅ 支援 PDF 多頁文件批次處理
    - ✅ 即時進度條顯示處理狀態
    """)
    
    if not OPENCC_AVAILABLE:
        gr.Markdown("""
        ---
        ⚠️ **注意：OpenCC 簡繁轉換套件未安裝**
        
        目前使用基本轉換方法，可能無法完整轉換所有簡體字。
        
        **安裝方式：**
        ```bash
        pip install opencc-python-reimplemented
        ```
        或
        ```bash
        pip install OpenCC
        ```
        安裝後重新啟動程式即可啟用完整轉換功能。
        ---
        """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="📁 上傳檔案",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"],
                file_count="single"
            )
            
            prompt_textbox = gr.Textbox(
                label="💬 辨識提示詞（Prompt）",
                value=DEFAULT_PROMPT,
                lines=4,
                placeholder="輸入辨識提示詞，例如：\n- Convert the document to markdown.\n- Extract all text from the image.\n- 將文件轉換為 Markdown 格式。",
                info="提示詞會影響辨識結果的格式與內容"
            )
            
            process_button = gr.Button(
                "🚀 開始辨識（繁體輸出）",
                variant="primary",
                size="lg"
            )
            
            gr.Markdown("""
            ---
            **使用說明：**
            1. 點擊「上傳檔案」選擇 PDF 或圖片
            2. 可自訂提示詞（或使用預設值）
            3. 點擊「開始辨識」執行
            4. **辨識結果自動轉為繁體中文**
            5. 等待處理完成，查看右側結果
            """)
        
        with gr.Column(scale=1):
            result_output = gr.Markdown(
                label="📄 辨識結果（繁體中文）",
                value="*辨識結果將顯示於此（自動轉換為繁體中文）*\n\n請上傳檔案並開始辨識。"
            )
    
    gr.Markdown("""
    ---
    ## 📖 簡繁轉換說明
    
    ### 🔄 轉換方式
    
    本程式使用 **OpenCC（Open Chinese Convert）** 進行簡繁轉換：
    
    - **轉換模式：** 簡體中文 → 繁體中文（台灣標準）
    - **轉換級別：** 詞彙級別（不只是單字轉換）
    - **台灣慣用詞：** 自動使用台灣常用詞彙
    
    ### ✨ 轉換範例
    
    | 簡體 | 繁體（本程式輸出） |
    |------|-------------------|
    | 计算机 | 電腦 |
    | 软件 | 軟體 |
    | 网络 | 網路 |
    | 信息 | 資訊 |
    | 鼠标 | 滑鼠 |
    | 硬盘 | 硬碟 |
    | 打印机 | 印表機 |
    | 激光 | 雷射 |
    
    ### 🎯 支援的檔案格式
    
    **PDF 文件：**
    - 格式：`.pdf`
    - 說明：支援多頁 PDF，每頁會分別進行辨識與轉換
    
    **圖片檔案：**
    - 格式：`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.gif`, `.webp`
    - 說明：支援各種常見圖片格式
    
    ### 💬 提示詞範例
    
    **英文提示詞：**
    - `Convert the document to markdown.` - 轉換為 Markdown 格式
    - `Extract all text from the image.` - 提取所有文字
    - `Preserve the original layout.` - 保留原始排版
    
    **繁體中文提示詞：**
    - `將文件轉換為 Markdown 格式。`
    - `提取圖片中的所有文字內容。`
    - `保留原始排版與格式。`
    
    ### 📝 版本資訊
    
    - **版本：** 5.0 強制繁體中文版
    - **更新日期：** 2025-01-14
    - **模型：** DeepSeek-OCR
    - **轉換引擎：** OpenCC (s2twp)
    - **特色：** 辨識結果強制轉換為繁體中文（台灣標準）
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
    print("🚀 啟動 DeepSeek OCR 強制繁體中文版")
    print("=" * 80)
    print()
    print("📍 請在瀏覽器中開啟以下網址：")
    print("   👉 http://127.0.0.1:7860")
    print()
    print("✨ 功能特色：")
    print("   • 完整繁體中文介面，無任何簡體字")
    print("   • **辨識結果自動轉換為繁體中文（台灣標準）**")
    print("   • 使用 OpenCC 專業簡繁轉換引擎")
    print("   • 完整識別圖片中的所有文字內容")
    print("   • 保留原始排版與段落結構")
    print()
    print("🔄 簡繁轉換狀態：")
    if OPENCC_AVAILABLE:
        print("   ✅ OpenCC 已啟用 - 完整支援簡繁轉換")
        print("   📋 轉換模式：s2twp (簡體 → 繁體台灣標準)")
    else:
        print("   ⚠️  OpenCC 未安裝 - 使用基本轉換")
        print("   💡 建議執行：pip install opencc-python-reimplemented")
    print()
    print("💡 使用提示：")
    print("   1. 上傳 PDF 文件或圖片檔案")
    print("   2. 輸入適當的辨識提示詞")
    print("   3. 點擊「開始辨識（繁體輸出）」")
    print("   4. 等待處理完成")
    print("   5. 查看繁體中文辨識結果")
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
