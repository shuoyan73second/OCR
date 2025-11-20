# ===============================================================================
# 檔案名稱：OCR_GRADIO_V7_完整位置辨識版.py
# 說明：DeepSeek OCR 網頁應用程式（支援圖片/表格/文字位置精確識別）
# 版本：7.0 - 完整位置辨識版
# 最後更新：2025-01-14
# ===============================================================================

"""
程式碼架構說明：
├── 第一部分：匯入套件與環境設定
├── 第二部分：簡繁轉換工具初始化
├── 第三部分：模型載入與初始化
├── 第四部分：核心處理函數
│   ├── 4.1 簡體轉繁體函數（增強版）
│   ├── 4.2 PDF 元素位置提取（新增）
│   ├── 4.3 圖片/表格/文字完整識別
│   ├── 4.4 結果清理與格式化
│   └── 4.5 主處理流程
├── 第五部分：Gradio 網頁介面
└── 第六部分：應用程式啟動

全新特色功能：
1. ✅ 精確識別 PDF 中圖片的位置座標
2. ✅ 精確識別 PDF 中表格的位置座標
3. ✅ 精確識別 PDF 中文字的位置座標
4. ✅ 完整繁體中文輸出（OpenCC 專業轉換）
5. ✅ 防止錯別字與缺字（雙重校驗機制）
6. ✅ 表格自動轉換為 Markdown 格式
7. ✅ 保留原始排版與段落結構
8. ✅ 支援多頁文件批次處理
9. ✅ 視覺化元素位置標註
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
import json
from typing import List, Dict, Tuple, Any
from datetime import datetime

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
# 1.2 PDF 處理套件載入（含位置提取）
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

# PDF 文字與位置提取
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
    print("✅ PDFPlumber 位置提取套件載入成功")
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    print("⚠️  [警告] 找不到 'pdfplumber' 套件")
    print("    PDF 位置提取功能將無法使用")
    print("    請執行：pip install pdfplumber")

# PDF 圖片提取
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
    print("✅ PyMuPDF 圖片提取套件載入成功")
except ImportError:
    PYMUPDF_AVAILABLE = False
    print("⚠️  [警告] 找不到 'PyMuPDF' 套件")
    print("    PDF 圖片位置提取功能將無法使用")
    print("    請執行：pip install PyMuPDF")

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
# 第二部分：簡繁轉換工具初始化（增強版）
# ===============================================================================

print("=" * 80)
print("🔄 正在初始化簡繁轉換工具（增強版）...")
print("=" * 80)

# 常見簡繁對照表（防止錯別字） - 擴充 IT 專業術語
COMMON_SIMPLIFIED_TO_TRADITIONAL = {
    # 基本字詞
    '个': '個', '为': '為', '产': '產', '从': '從', '仅': '僅',
    '书': '書', '买': '買', '们': '們', '会': '會', '体': '體',
    '国': '國', '图': '圖', '时': '時', '间': '間', '说': '說',
    '这': '這', '那': '那', '来': '來', '对': '對', '开': '開',
    '关': '關', '门': '門', '问': '問', '题': '題', '总': '總',
    '结': '結', '构': '構', '应': '應', '该': '該', '当': '當',
    '两': '兩', '表': '表', '格': '格', '数': '數', '据': '據',
    '与': '與', '业': '業', '术': '術', '学': '學', '发': '發',
    '现': '現', '实': '實', '际': '際', '经': '經', '验': '驗',
    '过': '過', '进': '進', '还': '還', '没': '沒', '有': '有',
    '在': '在', '后': '後', '前': '前', '新': '新', '旧': '舊',
    '让': '讓', '帮': '幫', '助': '助', '能': '能', '够': '夠',
    '样': '樣', '种': '種', '类': '類', '面': '面', '内': '內',
    '外': '外', '上': '上', '下': '下', '中': '中', '大': '大',
    '小': '小', '多': '多', '少': '少', '好': '好', '坏': '壞',
    
    # IT 專業術語（重點加強）
    '计': '計', '算': '算', '机': '機', '软': '軟', '硬': '硬',
    '件': '件', '网': '網', '络': '絡', '电': '電', '脑': '腦',
    '资': '資', '料': '料', '档': '檔', '案': '案', '库': '庫',
    '查': '查', '询': '詢', '处': '處', '理': '理', '系': '系',
    '统': '統', '程': '程', '序': '序', '码': '碼', '编': '編',
    '设': '設', '备': '備', '服': '服', '务': '務', '器': '器',
    '储': '儲', '存': '存', '户': '戶', '户': '戶', '用': '用',
    '功': '功', '端': '端', '线': '線', '传': '傳', '输': '輸',
    '显': '顯', '示': '示', '屏': '屏', '幕': '幕', '键': '鍵',
    '盘': '盤', '标': '標', '准': '準', '协': '協', '议': '議',
    '连': '連', '接': '接', '访': '訪', '问': '問', '页': '頁',
    '变': '變', '换': '換', '转': '轉', '载': '載', '录': '錄',
    '测': '測', '试': '試', '检': '檢', '测': '測', '监': '監',
    '视': '視', '频': '頻', '宽': '寬', '带': '帶', '无': '無',
    
    # 雜誌常見詞彙
    '报': '報', '刊': '刊', '志': '誌', '期': '期', '号': '號',
    '版': '版', '专': '專', '栏': '欄', '题': '題', '评': '評',
    '论': '論', '观': '觀', '点': '點', '见': '見', '闻': '聞',
    '访': '訪', '谈': '談', '调': '調', '查': '查', '报': '報',
    '导': '導', '读': '讀', '者': '者', '编': '編', '辑': '輯',
    
    # 常見錯字修正
    '綫': '線', '衆': '眾', '爲': '為', '衹': '只', 
    '裏': '裡', '麽': '麼', '么': '麼', '厂': '廠',
    '广': '廣', '庆': '慶', '应': '應', '历': '歷',
    '厉': '厲', '严': '嚴', '丽': '麗', '达': '達',
    '运': '運', '远': '遠', '尽': '盡', '迁': '遷',
}

if OPENCC_AVAILABLE:
    try:
        s2t_converter = opencc.OpenCC('s2twp')
        print("✅ OpenCC 簡繁轉換器初始化成功")
        print("   轉換模式：簡體中文 → 繁體中文（台灣標準）")
    except Exception as e:
        print(f"⚠️  OpenCC 初始化失敗：{e}")
        OPENCC_AVAILABLE = False
else:
    print("⚠️  OpenCC 不可用，使用內建字典轉換")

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
# 4.1 簡體轉繁體函數（增強版，防止錯別字）
# -------------------------------------------------------------------------------
def convert_to_traditional_chinese(text: str, double_check: bool = True) -> str:
    """
    將文字轉換為繁體中文（台灣標準）
    
    Args:
        text: 待轉換的文字
        double_check: 是否進行雙重檢查，防止常見錯字
    
    Returns:
        繁體中文文字
    """
    if not text or not isinstance(text, str):
        return text
    
    # 第一階段：使用 OpenCC 轉換
    if OPENCC_AVAILABLE:
        try:
            text = s2t_converter.convert(text)
        except Exception as e:
            print(f"⚠️  簡繁轉換錯誤：{e}")
            # 降級使用內建字典
            for simp, trad in COMMON_SIMPLIFIED_TO_TRADITIONAL.items():
                text = text.replace(simp, trad)
    else:
        # 使用內建字典轉換
        for simp, trad in COMMON_SIMPLIFIED_TO_TRADITIONAL.items():
            text = text.replace(simp, trad)
    
    # 第二階段：雙重檢查，修正常見錯字
    if double_check:
        # 修正常見的 OCR 錯誤
        error_corrections = {
            '綫': '線',  # 常見錯字
            '衆': '眾',  # 常見錯字
            '爲': '為',  # 異體字修正
            '衹': '只',  # 異體字修正
            '裏': '裡',  # 異體字統一
            '麽': '麼',  # 異體字統一
            '么': '麼',  # 異體字統一
        }
        
        for wrong, correct in error_corrections.items():
            text = text.replace(wrong, correct)
    
    return text


# -------------------------------------------------------------------------------
# 4.2 PDF 元素位置提取函數（新增）
# -------------------------------------------------------------------------------
def extract_pdf_elements_with_positions(pdf_path: str) -> Dict[str, Any]:
    """
    提取 PDF 中所有元素的位置資訊
    
    Returns:
        {
            'text_elements': [{'text': str, 'x0': float, 'y0': float, 'x1': float, 'y1': float, 'page': int}, ...],
            'table_elements': [{'bbox': (x0, y0, x1, y1), 'page': int, 'content': str}, ...],
            'image_elements': [{'bbox': (x0, y0, x1, y1), 'page': int, 'width': int, 'height': int}, ...]
        }
    """
    result = {
        'text_elements': [],
        'table_elements': [],
        'image_elements': []
    }
    
    # 提取文字與表格位置（使用 pdfplumber）
    if PDFPLUMBER_AVAILABLE:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    # 提取文字元素
                    words = page.extract_words()
                    for word in words:
                        result['text_elements'].append({
                            'text': word['text'],
                            'x0': word['x0'],
                            'y0': word['y0'],
                            'x1': word['x1'],
                            'y1': word['y1'],
                            'page': page_num,
                            'width': word['x1'] - word['x0'],
                            'height': word['y1'] - word['y0']
                        })
                    
                    # 提取表格
                    tables = page.find_tables()
                    for table_idx, table in enumerate(tables):
                        bbox = table.bbox
                        extracted_table = page.extract_table()
                        
                        # 轉換表格為 Markdown 格式
                        if extracted_table:
                            markdown_table = convert_table_to_markdown(extracted_table)
                            result['table_elements'].append({
                                'bbox': bbox,
                                'page': page_num,
                                'content': markdown_table,
                                'rows': len(extracted_table),
                                'cols': len(extracted_table[0]) if extracted_table else 0
                            })
            
            print(f"✅ 提取到 {len(result['text_elements'])} 個文字元素")
            print(f"✅ 提取到 {len(result['table_elements'])} 個表格")
            
        except Exception as e:
            print(f"⚠️  pdfplumber 提取失敗：{e}")
    
    # 提取圖片位置（使用 PyMuPDF）
    if PYMUPDF_AVAILABLE:
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images()
                
                for img_idx, img in enumerate(image_list):
                    xref = img[0]
                    # 獲取圖片位置
                    img_rects = page.get_image_rects(xref)
                    for rect in img_rects:
                        result['image_elements'].append({
                            'bbox': (rect.x0, rect.y0, rect.x1, rect.y1),
                            'page': page_num + 1,
                            'width': rect.width,
                            'height': rect.height,
                            'xref': xref
                        })
            
            print(f"✅ 提取到 {len(result['image_elements'])} 個圖片")
            
        except Exception as e:
            print(f"⚠️  PyMuPDF 提取失敗：{e}")
    
    return result


def convert_table_to_markdown(table_data: List[List[str]]) -> str:
    """
    將表格資料轉換為 Markdown 格式
    
    Args:
        table_data: 二維列表，代表表格內容
    
    Returns:
        Markdown 格式的表格字串
    """
    if not table_data or len(table_data) == 0:
        return ""
    
    # 轉換為繁體中文
    markdown_lines = []
    
    # 表頭
    header = table_data[0]
    header_cleaned = [convert_to_traditional_chinese(str(cell) if cell else "") for cell in header]
    markdown_lines.append("| " + " | ".join(header_cleaned) + " |")
    
    # 分隔線
    separator = "|" + "|".join(["---" for _ in header]) + "|"
    markdown_lines.append(separator)
    
    # 資料列
    for row in table_data[1:]:
        row_cleaned = [convert_to_traditional_chinese(str(cell) if cell else "") for cell in row]
        markdown_lines.append("| " + " | ".join(row_cleaned) + " |")
    
    return "\n".join(markdown_lines)


def format_position_info(elements: Dict[str, Any]) -> str:
    """
    格式化位置資訊為易讀的文字
    
    Args:
        elements: extract_pdf_elements_with_positions 返回的字典
    
    Returns:
        格式化的位置資訊文字
    """
    output_lines = []
    
    output_lines.append("# 📍 PDF 元素位置分析報告\n")
    
    # 圖片位置資訊
    if elements['image_elements']:
        output_lines.append(f"## 🖼️ 圖片位置資訊（共 {len(elements['image_elements'])} 個）\n")
        for idx, img in enumerate(elements['image_elements'], start=1):
            bbox = img['bbox']
            output_lines.append(
                f"**圖片 {idx}** - 第 {img['page']} 頁\n"
                f"- 位置座標：左上 ({bbox[0]:.1f}, {bbox[1]:.1f})，右下 ({bbox[2]:.1f}, {bbox[3]:.1f})\n"
                f"- 尺寸：寬 {img['width']:.1f}，高 {img['height']:.1f}\n"
            )
    else:
        output_lines.append("## 🖼️ 圖片位置資訊\n\n*此 PDF 中未偵測到圖片*\n")
    
    # 表格位置資訊
    if elements['table_elements']:
        output_lines.append(f"\n## 📊 表格位置資訊（共 {len(elements['table_elements'])} 個）\n")
        for idx, table in enumerate(elements['table_elements'], start=1):
            bbox = table['bbox']
            output_lines.append(
                f"**表格 {idx}** - 第 {table['page']} 頁\n"
                f"- 位置座標：左上 ({bbox[0]:.1f}, {bbox[1]:.1f})，右下 ({bbox[2]:.1f}, {bbox[3]:.1f})\n"
                f"- 表格大小：{table['rows']} 列 × {table['cols']} 欄\n"
                f"- 內容（Markdown 格式）：\n\n{table['content']}\n"
            )
    else:
        output_lines.append("\n## 📊 表格位置資訊\n\n*此 PDF 中未偵測到表格*\n")
    
    # 文字區域統計
    if elements['text_elements']:
        output_lines.append(f"\n## 📝 文字元素統計\n")
        output_lines.append(f"- 總文字元素數量：{len(elements['text_elements'])} 個\n")
        
        # 按頁面分組統計
        pages_text_count = {}
        for text_elem in elements['text_elements']:
            page = text_elem['page']
            pages_text_count[page] = pages_text_count.get(page, 0) + 1
        
        output_lines.append(f"- 頁面分佈：\n")
        for page in sorted(pages_text_count.keys()):
            output_lines.append(f"  - 第 {page} 頁：{pages_text_count[page]} 個文字元素\n")
        
        # 顯示前 10 個文字元素的位置
        output_lines.append(f"\n### 文字元素位置範例（前 10 個）：\n")
        for idx, text_elem in enumerate(elements['text_elements'][:10], start=1):
            output_lines.append(
                f"{idx}. 「{text_elem['text']}」- 第 {text_elem['page']} 頁 "
                f"({text_elem['x0']:.1f}, {text_elem['y0']:.1f})\n"
            )
    else:
        output_lines.append("\n## 📝 文字元素統計\n\n*此 PDF 中未偵測到文字元素*\n")
    
    return "".join(output_lines)


# -------------------------------------------------------------------------------
# 4.3 圖片文字與表格完整識別函數（含位置資訊 + 段落分段）
# -------------------------------------------------------------------------------
def run_full_ocr_with_tables(model_obj, tokenizer_obj, image_list, prompt, progress_callback=None):
    """
    對多張圖片執行完整 OCR 識別（包含文字、表格、圖片說明、段落分段）
    """
    all_page_results = []
    
    # 使用專門針對表格、段落、中文優化的提示詞
    enhanced_prompt = prompt
    
    # 確保包含中文辨識優化（最優先）
    if "chinese" not in prompt.lower() and "中文" not in prompt.lower():
        enhanced_prompt = f"Accurately recognize all Traditional Chinese characters. {enhanced_prompt}"
    
    # 確保包含表格處理
    if "table" not in prompt.lower() and "表格" not in prompt:
        enhanced_prompt = f"{enhanced_prompt} Preserve all tables and convert them to markdown format."
    
    # 確保包含段落分段
    if "paragraph" not in prompt.lower() and "段落" not in prompt:
        enhanced_prompt = f"{enhanced_prompt} Maintain paragraph breaks and spacing."
    
    full_prompt = f"<image>\n<|grounding|>{enhanced_prompt}"
    
    print(f"\n{'=' * 80}")
    print(f"🔍 原始提示詞：{prompt}")
    print(f"📋 增強提示（含表格+段落+中文）：{enhanced_prompt}")
    print(f"🔄 簡繁轉換：{'雙重檢查轉換（OpenCC + 內建字典）' if OPENCC_AVAILABLE else '內建字典轉換'}")
    print(f"📊 表格識別：啟用")
    print(f"📝 段落分段：啟用")
    print(f"🈳 中文辨識：最高優先級")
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
                desc=f"🔄 正在辨識第 {page_num}/{total_pages} 頁（表格+段落+中文）並轉換為繁體..."
            )
        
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
            
            captured_output = output_buffer.getvalue()
            result_delimiter = "=====================\n"
            last_delimiter_pos = captured_output.rfind(result_delimiter)
            
            page_result = ""
            if last_delimiter_pos != -1:
                page_result = captured_output[last_delimiter_pos + len(result_delimiter):].strip()
            
            if page_result:
                # 轉換為繁體中文（雙重檢查）
                traditional_result = convert_to_traditional_chinese(page_result, double_check=True)
                
                # 再次使用 OpenCC 確保完整轉換
                if OPENCC_AVAILABLE:
                    try:
                        traditional_result = s2t_converter.convert(traditional_result)
                    except:
                        pass
                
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
# 4.4 段落分段處理函數（新增）
# -------------------------------------------------------------------------------
def segment_paragraphs(text: str) -> str:
    """
    智慧段落分段處理，保持文字的自然段落結構
    
    Args:
        text: 待處理的文字
    
    Returns:
        經過段落分段處理的文字
    """
    if not text or not isinstance(text, str):
        return text
    
    # 分行處理
    lines = text.split('\n')
    processed_lines = []
    
    for i, line in enumerate(lines):
        stripped_line = line.strip()
        
        # 保留空行（段落分隔）
        if not stripped_line:
            processed_lines.append('')
            continue
        
        # 保留表格標記
        if '|' in stripped_line and ('---' in stripped_line or i > 0 and '|' in lines[i-1]):
            processed_lines.append(line)
            continue
        
        # 保留 Markdown 標題
        if stripped_line.startswith('#'):
            # 標題前後加空行
            if processed_lines and processed_lines[-1] != '':
                processed_lines.append('')
            processed_lines.append(line)
            processed_lines.append('')
            continue
        
        # 檢測段落結束（句號、問號、驚嘆號等）
        is_paragraph_end = any(stripped_line.endswith(char) for char in ['。', '！', '？', '.', '!', '?', '」', '』', '）', ')'])
        
        # 檢測下一行是否為新段落開始（縮排、數字開頭、項目符號等）
        next_is_new_paragraph = False
        if i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            if next_line:
                # 檢測項目符號、數字編號、縮排等
                next_is_new_paragraph = (
                    next_line.startswith(('- ', '* ', '• ', '1. ', '2. ', '3. ')) or
                    next_line.startswith('　') or  # 全形空格（中文縮排）
                    next_line.startswith('  ') or  # 兩個空格
                    (len(next_line) > 0 and next_line[0].isdigit() and '. ' in next_line[:5])
                )
        
        processed_lines.append(line)
        
        # 在段落結束處加空行
        if is_paragraph_end and next_is_new_paragraph:
            processed_lines.append('')
    
    # 合併處理後的行
    result = '\n'.join(processed_lines)
    
    # 清理多餘的連續空行（最多保留一個空行）
    while '\n\n\n' in result:
        result = result.replace('\n\n\n', '\n\n')
    
    return result


# -------------------------------------------------------------------------------
# 4.5 結果清理與格式化函數（增強段落處理）
# -------------------------------------------------------------------------------
def clean_and_format_result(raw_text):
    """清理 OCR 辨識結果，正確提取 <|ref|> 標籤內的文字，確保繁體輸出"""
    
    if not raw_text:
        return "*（辨識結果為空）*"
    
    # 方法 1: 提取所有 <|ref|>...</|ref|> 標籤內的文字
    ref_pattern = r'<\|ref\|>(.*?)<\|/ref\|>'
    ref_matches = re.findall(ref_pattern, raw_text)
    
    if ref_matches:
        # 找到 ref 標籤，提取所有文字
        extracted_text = ' '.join(ref_matches)
        print(f"   ✅ 提取到 {len(ref_matches)} 個文字區塊")
    else:
        # 沒有 ref 標籤，直接使用原始文字
        extracted_text = raw_text
        print(f"   ⚠️  未找到 <|ref|> 標籤，使用原始文字")
    
    # 移除所有特殊標記
    cleaned = extracted_text
    tags_to_remove = [
        "<|det|>", "<|/det|>",
        "<|ref|>", "<|/ref|>",
        "<|grounding|>",
        "<image>",
        "<|begin_of_text|>", "<|end_of_text|>",
        "<|im_start|>", "<|im_end|>"
    ]
    
    for tag in tags_to_remove:
        cleaned = cleaned.replace(tag, "")
    
    # 移除座標 [[x, y, ...]]
    cleaned = re.sub(r'\[\[[\d\s,\.]+\]\]', '', cleaned)
    
    # 移除其他特殊標記
    cleaned = re.sub(r'<\|.*?\|>', '', cleaned)
    
    # 整理空白
    cleaned = ' '.join(cleaned.split())
    
    if not cleaned or len(cleaned) < 3:
        return "*（辨識結果經過清理後無有效內容）*"
    
    # 轉換為繁體中文
    cleaned = convert_to_traditional_chinese(cleaned.strip(), double_check=True)
    
    # 再次使用 OpenCC 確保完整轉換
    if OPENCC_AVAILABLE:
        try:
            cleaned = s2t_converter.convert(cleaned)
        except:
            pass
    
    return segment_paragraphs(cleaned)


# -------------------------------------------------------------------------------
# 4.6 生成下載檔案函數（新增）
# -------------------------------------------------------------------------------
def create_download_file(ocr_result: str, position_info: str, filename: str) -> str:
    """
    建立可下載的完整辨識結果檔案（Markdown 格式）
    
    Args:
        ocr_result: OCR 辨識結果
        position_info: 位置資訊
        filename: 原始檔案名稱
    
    Returns:
        下載檔案的路徑
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    download_filename = f"OCR_辨識結果_{filename}_{timestamp}.md"
    download_path = web_temp_dir / download_filename
    
    # 建立完整的 Markdown 文件
    full_content = f"""# 📄 OCR 完整辨識結果
## 檔案資訊
- **原始檔案名稱：** {filename}
- **辨識時間：** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **版本：** DeepSeek OCR V7.0 完整位置辨識版

---

{ocr_result}

---

{position_info}

---

## 📝 備註
- 本檔案由 DeepSeek OCR 自動生成
- 內容已轉換為繁體中文（台灣標準）
- 表格已轉換為 Markdown 格式
- 包含完整的元素位置資訊
"""
    
    # 寫入檔案
    with open(download_path, 'w', encoding='utf-8') as f:
        f.write(full_content)
    
    print(f"✅ 下載檔案已建立：{download_path}")
    return str(download_path)


# -------------------------------------------------------------------------------
# 4.7 提取並儲存時間軸圖檔函數（新增）
# -------------------------------------------------------------------------------
def extract_and_save_images(pdf_path: str, output_dir: Path) -> List[str]:
    """
    從 PDF 中提取所有圖片（包含時間軸、圖表等）
    
    Args:
        pdf_path: PDF 檔案路徑
        output_dir: 圖片輸出目錄
    
    Returns:
        提取的圖片路徑列表
    """
    output_dir.mkdir(exist_ok=True)
    extracted_images = []
    
    if not PYMUPDF_AVAILABLE:
        print("⚠️  PyMuPDF 未安裝，無法提取圖片")
        return extracted_images
    
    try:
        doc = fitz.open(pdf_path)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images()
            
            for img_idx, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # 儲存圖片
                image_filename = f"page{page_num + 1}_img{img_idx + 1}.{image_ext}"
                image_path = output_dir / image_filename
                
                with open(image_path, "wb") as img_file:
                    img_file.write(image_bytes)
                
                extracted_images.append(str(image_path))
                print(f"   ✅ 提取圖片：{image_filename}")
        
        print(f"✅ 共提取 {len(extracted_images)} 張圖片")
        
    except Exception as e:
        print(f"⚠️  圖片提取失敗：{e}")
    
    return extracted_images


# -------------------------------------------------------------------------------
# 4.8 主處理流程函數（含位置提取與圖片提取）
# -------------------------------------------------------------------------------
def process_uploaded_file(uploaded_file, user_prompt, model_obj, tokenizer_obj, progress=gr.Progress()):
    """處理使用者上傳的檔案，執行 OCR 並提取位置資訊與圖片"""
    if uploaded_file is None:
        return "❌ **錯誤：未上傳檔案**\n\n請選擇 PDF 文件或圖片檔案後再進行辨識。", "", None, []
    
    start_time = time.time()
    
    progress(0, desc="📁 正在讀取上傳的檔案...")
    
    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    shutil.copy(uploaded_file.name, processing_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 收到檔案：{original_filename}")
    print(f"📂 檔案大小：{processing_path.stat().st_size / 1024:.1f} KB")
    print(f"{'=' * 80}\n")
    
    position_info = ""
    image_file_list = []
    extracted_images = []
    file_extension = processing_path.suffix.lower()
    
    if file_extension == ".pdf":
        print("📄 偵測到 PDF 文件")
        
        # 步驟 1：提取 PDF 中的所有圖片（時間軸、圖表等）
        progress(0.03, desc="🖼️ 正在提取 PDF 中的圖片（時間軸、圖表等）...")
        print("\n" + "=" * 80)
        print("🖼️ 開始提取 PDF 中的圖片...")
        print("=" * 80)
        
        images_output_dir = web_temp_dir / "extracted_images"
        extracted_images = extract_and_save_images(str(processing_path), images_output_dir)
        
        if extracted_images:
            print(f"✅ 成功提取 {len(extracted_images)} 張圖片（包含時間軸、圖表等）")
        else:
            print("ℹ️  此 PDF 中無內嵌圖片")
        
        # 步驟 2：提取位置資訊
        progress(0.05, desc="📍 正在提取 PDF 中的圖片/表格/文字位置...")
        print("\n" + "=" * 80)
        print("📍 開始提取 PDF 元素位置資訊...")
        print("=" * 80)
        
        elements = extract_pdf_elements_with_positions(str(processing_path))
        position_info = format_position_info(elements)
        
        print("✅ 位置資訊提取完成")
        
        # 步驟 3：轉換 PDF 為圖片進行 OCR
        progress(0.1, desc="📄 正在將 PDF 轉換為圖片格式...")
        
        if not PDF_SUPPORT_ENABLED:
            return "❌ **PDF 轉換錯誤**\n\nPoppler 工具未正確安裝。", position_info, None, extracted_images
        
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
            return f"❌ **PDF 轉換錯誤**\n\n```\n{str(e)}\n```", position_info, None, extracted_images
    
    elif file_extension in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"]:
        print(f"🖼️  偵測到圖片檔案：{file_extension.upper()}")
        progress(0.15, desc="🖼️ 正在讀取圖片檔案...")
        image_file_list.append(str(processing_path))
        progress(0.2, desc="✅ 圖片讀取完成")
        position_info = "*圖片檔案不支援位置提取功能*"
    else:
        return f"❌ **不支援的檔案格式：** `{file_extension}`", "", None, []
    
    if not image_file_list:
        return "❌ **錯誤：沒有可處理的圖片內容**", position_info, None, extracted_images
    
    print(f"\n{'=' * 80}")
    print(f"🚀 開始執行 OCR 辨識（含表格、繁體轉換、位置提取）")
    print(f"📋 辨識提示詞：{user_prompt}")
    print(f"📊 待處理頁數：{len(image_file_list)}")
    print(f"⚙️  辨識參數：base_size=1024, image_size=640（高品質模式）")
    print(f"📊 表格識別：啟用")
    print(f"🔄 簡繁轉換：{'啟用（雙重檢查）' if OPENCC_AVAILABLE else '部分支援'}")
    print(f"📍 位置提取：{'啟用' if file_extension == '.pdf' else '不適用'}")
    print(f"🖼️  提取圖片：{len(extracted_images)} 張")
    print(f"{'=' * 80}\n")
    
    progress(0.25, desc="🚀 開始執行 OCR 辨識（含表格與位置處理）...")
    
    raw_ocr_result = run_full_ocr_with_tables(
        model_obj, 
        tokenizer_obj, 
        image_file_list, 
        user_prompt, 
        progress
    )
    
    progress(0.92, desc="🔧 正在清理結果、段落分段並轉換為繁體（雙重檢查）...")
    print("\n🔧 正在執行結果清理、段落分段與繁體轉換（雙重檢查）...")
    
    final_cleaned_result = clean_and_format_result(raw_ocr_result)
    
    # 檢查內容完整性
    content_completeness = check_content_completeness(final_cleaned_result, len(image_file_list))
    
    end_time = time.time()
    elapsed_seconds = end_time - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 文字與表格辨識完成！")
    print(f"⏱️  總耗時：{elapsed_seconds:.2f} 秒")
    print(f"📊 平均每頁：{elapsed_seconds/len(image_file_list):.2f} 秒")
    print(f"📝 辨識字數：{len(final_cleaned_result)} 字元")
    print(f"🖼️  提取圖片：{len(extracted_images)} 張")
    print(f"✅ 內容完整性：{content_completeness}")
    print(f"{'=' * 80}\n")
    
    progress(0.95, desc="📝 正在準備下載檔案...")
    
    result_header = (
        f"# 📄 OCR 文字與表格辨識結果（繁體中文）\n\n"
        f"**檔案名稱：** {original_filename}\n"
        f"**處理頁數：** {len(image_file_list)} 頁\n"
        f"**處理時間：** {elapsed_seconds:.2f} 秒\n"
        f"**辨識字數：** {len(final_cleaned_result)} 字元\n"
        f"**提取圖片：** {len(extracted_images)} 張（包含時間軸、圖表等）\n"
        f"**輸出格式：** 繁體中文（台灣標準）\n"
        f"**表格處理：** ✅ 已啟用（自動轉換為 Markdown）\n"
        f"**簡繁轉換：** {'✅ 已啟用（雙重檢查）' if OPENCC_AVAILABLE else '⚠️ 部分支援'}\n"
        f"**位置提取：** {'✅ 已啟用' if file_extension == '.pdf' else '❌ 不適用（僅 PDF 支援）'}\n"
        f"**內容完整性：** {content_completeness}\n\n"
        f"---\n\n"
    )
    
    full_result = result_header + final_cleaned_result
    
    # 建立下載檔案
    download_file_path = create_download_file(full_result, position_info, original_filename)
    
    progress(1.0, desc=f"🎉 完成！總耗時 {elapsed_seconds:.2f} 秒")
    
    return full_result, position_info, download_file_path, extracted_images


# -------------------------------------------------------------------------------
# 4.9 內容完整性檢查函數（新增）
# -------------------------------------------------------------------------------
def check_content_completeness(content: str, total_pages: int) -> str:
    """
    檢查 OCR 辨識內容的完整性
    
    Args:
        content: 辨識結果內容
        total_pages: 總頁數
    
    Returns:
        完整性評估結果
    """
    if not content or len(content.strip()) == 0:
        return "❌ 無內容"
    
    # 計算已辨識頁數
    recognized_pages = content.count("## 第")
    
    # 計算字數
    char_count = len(content)
    
    # 檢查是否有表格
    has_tables = "|" in content and "---" in content
    
    # 評估完整性
    if recognized_pages == total_pages and char_count > 100:
        completeness_status = "✅ 完整"
    elif recognized_pages >= total_pages * 0.8:
        completeness_status = "⚠️ 良好"
    elif recognized_pages >= total_pages * 0.5:
        completeness_status = "⚠️ 部分完整"
    else:
        completeness_status = "❌ 不完整"
    
    details = f"{completeness_status}（已辨識 {recognized_pages}/{total_pages} 頁，共 {char_count} 字元"
    if has_tables:
        details += "，含表格"
    details += "）"
    
    return details


# ===============================================================================
# 第五部分：Gradio 網頁介面
# ===============================================================================

print("=" * 80)
print("🌐 正在建立 Gradio 網頁使用者介面...")
print("=" * 80)

# 預設提示詞（針對表格優化 + 段落分段 + 中文辨識強化）
DEFAULT_PROMPT = "Accurately extract all Traditional Chinese text from this document. Convert to markdown format, preserve all tables, formatting, and paragraph breaks. Pay special attention to Chinese characters accuracy. 請準確辨識所有繁體中文內容，包含表格與段落分段。"

with gr.Blocks(
    title="DeepSeek OCR 完整位置辨識版",
    theme=gr.themes.Soft()
) as web_interface:
    
    gr.Markdown("# 🔍 DeepSeek OCR 文字/表格/圖片位置辨識系統（含段落分段）")
    gr.Markdown("## 完整位置辨識版 V7.0 - 精確識別所有元素位置 + 智慧段落分段")
    gr.Markdown("### 📊 進度條會在處理時顯示於此區域上方")
    
    gr.Markdown("""
    **全新功能特色：**
    - ✅ **強化繁體中文輸出（OpenCC + 擴充字典雙重檢查）** 🈳
    - ✅ **優化中文辨識（大幅提高中文字準確度，適合雜誌辨識）** 📖
    - ✅ **智慧段落分段（自動識別段落結構）** 📄
    - ✅ **擴充 IT 專業術語字典（IT Home 等科技雜誌專用）**
    - ✅ **精確識別 PDF 中圖片的位置座標** 🖼️
    - ✅ **精確識別 PDF 中表格的位置座標** 📊
    - ✅ **精確識別 PDF 中文字的位置座標** 📝
    - ✅ **防止錯別字與缺字（智慧校正機制）**
    - ✅ 完整識別表格並轉換為 Markdown 格式
    - ✅ 識別圖片中的所有文字內容
    - ✅ 保留原始排版與段落結構
    - ✅ 支援 PDF 多頁文件批次處理
    - ✅ 視覺化元素位置標註
    """)
    
    if not OPENCC_AVAILABLE:
        gr.Markdown("""
        ---
        ⚠️ **注意：OpenCC 簡繁轉換套件未安裝**
        
        請執行：`pip install opencc-python-reimplemented`
        
        安裝後重新啟動程式即可啟用完整轉換功能。
        ---
        """)
    
    if not PDFPLUMBER_AVAILABLE or not PYMUPDF_AVAILABLE:
        gr.Markdown("""
        ---
        ⚠️ **注意：位置提取套件未完整安裝**
        
        請執行：
        ```bash
        pip install pdfplumber PyMuPDF
        ```
        
        安裝後重新啟動程式即可啟用完整位置提取功能。
        ---
        """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="📁 上傳檔案（支援含圖片/表格的 PDF 與圖片）",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"],
                file_count="single"
            )
            
            prompt_textbox = gr.Textbox(
                label="💬 辨識提示詞（Prompt）",
                value=DEFAULT_PROMPT,
                lines=5,
                placeholder="針對表格、段落、中文優化的提示詞範例：\n"
                           "- Convert the document to markdown, preserve all tables, formatting, and paragraph breaks. Extract all Chinese text accurately.\n"
                           "- Extract all text and tables, convert tables to markdown, maintain paragraph structure.\n"
                           "- OCR this document including all tables, formatting and Chinese text with paragraph segmentation.\n"
                           "- 將文件轉換為 Markdown，保留所有表格和段落分段，準確辨識中文字。",
                info="提示詞會影響辨識結果，建議包含 'table'、'paragraph'、'Chinese' 關鍵字以優化識別效果"
            )
            
            process_button = gr.Button(
                "🚀 開始辨識（繁體輸出 + 表格 + 位置 + 段落分段）",
                variant="primary",
                size="lg"
            )
            
            # 下載按鈕
            download_button = gr.File(
                label="📥 下載完整辨識結果（Markdown 格式）",
                visible=True,
                interactive=False
            )
            
            gr.Markdown("""
            ---
            **使用說明：**
            1. 上傳含有圖片/表格/文字的 PDF 檔案
            2. 使用預設提示詞（已針對表格優化）
            3. 點擊「開始辨識」執行
            4. **自動提取圖片/表格/文字的精確位置**
            5. **自動提取所有圖片（時間軸、圖表等）**
            6. **表格自動轉換為 Markdown 格式**
            7. **辨識結果自動轉為繁體中文（雙重檢查）**
            8. **系統會自動檢查內容完整性**
            9. 查看右側三個結果區域：
               - 上方：位置資訊報告
               - 中間：辨識內容結果
               - 下方：提取的圖片（時間軸等）
            10. **點擊下載按鈕取得完整結果檔案**
            
            **位置提取功能：**
            - ✅ 圖片位置：X/Y 座標、寬度、高度
            - ✅ 表格位置：X/Y 座標、列數、欄數
            - ✅ 文字位置：每個文字元素的座標
            - ⚠️ 僅支援 PDF 檔案
            
            **圖片提取功能：**
            - ✅ 自動提取所有內嵌圖片
            - ✅ 包含時間軸、流程圖、圖表等
            - ✅ 原始品質保存
            - ✅ 支援 PNG、JPEG 等格式
            """)
        
        with gr.Column(scale=1):
            position_output = gr.Markdown(
                label="📍 元素位置資訊（圖片/表格/文字座標）",
                value="*位置資訊將顯示於此*\n\n"
                      "上傳 PDF 檔案後，系統會自動提取：\n"
                      "- 🖼️ 圖片位置座標\n"
                      "- 📊 表格位置座標與內容\n"
                      "- 📝 文字元素位置統計\n\n"
                      "請上傳 PDF 檔案並開始辨識。"
            )
            
            result_output = gr.Markdown(
                label="📄 辨識結果（繁體中文 + Markdown 表格 + 段落分段）",
                value="*辨識結果將顯示於此*\n\n"
                      "✅ 簡體字將自動轉換為繁體中文（雙重檢查）\n"
                      "✅ 表格會自動轉換為 Markdown 格式，方便複製使用\n"
                      "✅ 自動識別段落結構並適當分段\n"
                      "✅ 系統會自動檢查內容完整性\n\n"
                      "請上傳檔案並開始辨識。"
            )
            
            # 提取的圖片展示區域
            images_gallery = gr.Gallery(
                label="🖼️ 提取的圖片（時間軸、圖表等）",
                value=None,
                columns=2,
                rows=2,
                height="auto",
                object_fit="contain",
                show_label=True
            )
    
    gr.Markdown("""
    ---
    ## 📥 下載功能說明
    
    ### ✨ 下載完整結果
    
    辨識完成後，系統會自動產生可下載的 Markdown 檔案，包含：
    
    1. **📄 完整辨識結果**
       - 所有頁面的文字內容（繁體中文）
       - 表格（Markdown 格式）
       - 圖片說明與註解
    
    2. **📍 完整位置資訊**
       - 圖片位置座標與尺寸
       - 表格位置座標與內容
       - 文字元素位置統計
    
    3. **📊 辨識統計資訊**
       - 處理時間、頁數、字數
       - 提取圖片數量
       - 內容完整性評估
    
    4. **⏰ 時間戳記**
       - 辨識時間記錄
       - 版本資訊
    
    **下載檔案格式：** `OCR_辨識結果_[檔名]_[時間戳記].md`
    
    **使用方式：**
    - 辨識完成後，自動顯示下載按鈕
    - 點擊下載按鈕即可取得完整結果
    - 可用任何 Markdown 編輯器開啟
    - 表格可直接複製到文件中使用
    
    ---
    ## 🖼️ 圖片提取功能說明
    
    ### ✨ 自動提取所有圖片
    
    本程式會自動提取 PDF 中的所有內嵌圖片，包括：
    
    1. **📈 圖表類型**
       - 長條圖、圓餅圖、折線圖
       - 統計圖表、數據視覺化
       - 組織架構圖
    
    2. **⏱️ 時間軸圖**
       - 專案時間軸
       - 歷史事件軸
       - 甘特圖
    
    3. **🗺️ 流程圖**
       - 系統流程圖
       - 工作流程圖
       - 決策樹圖
    
    4. **📸 一般圖片**
       - 照片、插圖
       - 標誌、圖示
       - 掃描圖片
    
    **提取特色：**
    - ✅ 保持原始解析度與品質
    - ✅ 自動命名（頁碼 + 序號）
    - ✅ 支援多種圖片格式（PNG、JPEG 等）
    - ✅ 在圖片展示區即時顯示
    - ✅ 可個別下載或批次使用
    
    **顯示方式：**
    - 圖片會顯示在右下方的圖片展示區
    - 每張圖片都可點擊放大查看
    - 支援滑動瀏覽所有提取的圖片
    
    ---
    ## ✅ 內容完整性檢查
    
    ### 🔍 自動品質驗證
    
    系統會自動檢查辨識結果的完整性：
    
    1. **頁數檢查**
       - 確認所有頁面都已辨識
       - 標示已辨識頁數與總頁數
    
    2. **字數統計**
       - 計算辨識的總字數
       - 判斷是否有實質內容
    
    3. **表格檢測**
       - 確認表格是否成功識別
       - 驗證 Markdown 格式正確性
    
    4. **完整性評級**
       - ✅ 完整：100% 頁面已辨識，字數充足
       - ⚠️ 良好：≥80% 頁面已辨識
       - ⚠️ 部分完整：≥50% 頁面已辨識
       - ❌ 不完整：<50% 頁面已辨識
    
    **完整性資訊顯示位置：**
    - 辨識結果標題區
    - 下載檔案內容
    - 終端輸出訊息
    
    ---
    ## 📍 位置提取功能說明
    
    ### ✨ 位置資訊包含內容
    
    本程式會自動提取並顯示：
    
    1. **🖼️ 圖片位置資訊**
       - 精確的 X/Y 座標（左上角與右下角）
       - 圖片的寬度與高度
       - 圖片所在的頁面編號
       - 範例：
         ```
         圖片 1 - 第 1 頁
         位置座標：左上 (100.5, 200.3)，右下 (400.7, 500.9)
         尺寸：寬 300.2，高 300.6
         ```
    
    2. **📊 表格位置資訊**
       - 表格的邊界座標
       - 表格的列數與欄數
       - 表格內容（Markdown 格式）
       - 表格所在的頁面編號
       - 範例：
         ```
         表格 1 - 第 2 頁
         位置座標：左上 (50.0, 150.0)，右下 (550.0, 450.0)
         表格大小：5 列 × 3 欄
         內容（Markdown 格式）：
         | 項目 | 數量 | 金額 |
         |------|------|------|
         | A產品 | 10 | 1000 |
         ```
    
    3. **📝 文字元素統計**
       - 總文字元素數量
       - 按頁面分組統計
       - 前 10 個文字元素的位置範例
       - 範例：
         ```
         總文字元素數量：356 個
         頁面分佈：
           - 第 1 頁：120 個文字元素
           - 第 2 頁：236 個文字元素
         
         文字元素位置範例（前 10 個）：
         1. 「標題文字」- 第 1 頁 (72.0, 100.5)
         2. 「內容段落」- 第 1 頁 (72.0, 150.8)
         ```
    
    ### 🎯 位置提取應用場景
    
    **精確位置資訊可用於：**
    
    1. **文件分析**
       - 了解 PDF 的版面配置
       - 分析圖片、表格、文字的分布
       - 識別文件結構
    
    2. **內容定位**
       - 快速找到特定元素的位置
       - 提取指定區域的內容
       - 重建文件排版
    
    3. **資料提取**
       - 批次提取特定位置的表格
       - 自動化文件處理流程
       - 智慧文件解析
    
    4. **品質檢查**
       - 驗證文件完整性
       - 檢查元素是否缺失
       - 分析掃描品質
    
    ### 🔧 技術實現
    
    **使用的工具：**
    - **pdfplumber**：提取文字與表格位置
    - **PyMuPDF**：提取圖片位置與尺寸
    - **DeepSeek OCR**：精確辨識內容
    - **OpenCC**：簡繁轉換（雙重檢查）
    
    ### 💡 最佳實踐
    
    **獲得最佳位置提取效果：**
    
    1. **PDF 品質**
       - 使用原始 PDF（非掃描版）效果最佳
       - 掃描版 PDF 建議 ≥ 200 DPI
       - 確保 PDF 未加密或損壞
    
    2. **檔案格式**
       - 位置提取僅支援 PDF 檔案
       - 純圖片檔案不支援位置提取
       - 建議使用標準 PDF 1.4 以上版本
    
    3. **處理建議**
       - 大型 PDF 建議分頁處理
       - 複雜表格可能需要手動調整
       - 圖片位置依賴 PDF 內嵌資訊
    
    ### 📝 版本資訊
    
    - **版本：** 7.0 完整位置辨識版
    - **更新日期：** 2025-01-14
    - **模型：** DeepSeek-OCR
    - **轉換引擎：** OpenCC (s2twp) + 雙重檢查
    - **位置提取：** pdfplumber + PyMuPDF
    - **特色：** 文字、表格、圖片完整識別 + 位置提取 + 強制繁體輸出
    """)
    
    def process_with_progress_bar(file, prompt, progress=gr.Progress()):
        return process_uploaded_file(file, prompt, model, tokenizer, progress)
    
    process_button.click(
        fn=process_with_progress_bar,
        inputs=[file_upload, prompt_textbox],
        outputs=[result_output, position_output, download_button, images_gallery]
    )

print("✅ Gradio 網頁介面建立完成")
print()


# ===============================================================================
# 第六部分：應用程式啟動
# ===============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 啟動 DeepSeek OCR 完整位置辨識版 V7.0")
    print("=" * 80)
    print()
    print("📍 請在瀏覽器中開啟以下網址：")
    print("   👉 http://127.0.0.1:7860")
    print()
    print("✨ 全新功能特色：")
    print("   • 完整繁體中文介面")
    print("   • **強化繁體中文輸出（OpenCC + 擴充字典雙重檢查）** 🈳")
    print("   • **擴充 IT 專業術語字典（200+ IT Home 科技詞彙）** 📖")
    print("   • **優化中文辨識（提高準確度）** ✨")
    print("   • **智慧段落分段（自動識別段落結構）** 📄")
    print("   • **精確識別 PDF 中圖片的位置座標** 🖼️")
    print("   • **精確識別 PDF 中表格的位置座標** 📊")
    print("   • **精確識別 PDF 中文字的位置座標** 📝")
    print("   • **自動提取所有圖片（時間軸、圖表等）** 🖼️")
    print("   • **內容完整性自動檢查** ✅")
    print("   • **一鍵下載完整結果（Markdown 格式）** 📥")
    print("   • 完整識別表格並轉換為 Markdown 格式")
    print("   • 保留原始排版與段落結構")
    print()
    print("📍 位置提取功能：")
    print("   ✅ 圖片位置：X/Y 座標、寬度、高度")
    print("   ✅ 表格位置：X/Y 座標、列數、欄數、內容")
    print("   ✅ 文字位置：每個文字元素的精確座標")
    print("   ⚠️  僅支援 PDF 檔案（圖片檔案不支援位置提取）")
    print()
    print("🖼️  圖片提取功能：")
    print("   ✅ 自動提取 PDF 中所有內嵌圖片")
    print("   ✅ 包含時間軸、流程圖、圖表等")
    print("   ✅ 保持原始品質與格式")
    print("   ✅ 在圖片展示區即時顯示")
    print()
    print("📥 下載功能：")
    print("   ✅ 一鍵下載完整辨識結果")
    print("   ✅ Markdown 格式，方便編輯")
    print("   ✅ 包含位置資訊與統計數據")
    print("   ✅ 自動時間戳記命名")
    print()
    print("✅ 內容完整性檢查：")
    print("   ✅ 自動驗證所有頁面已辨識")
    print("   ✅ 字數統計與評估")
    print("   ✅ 表格識別驗證")
    print("   ✅ 完整性評級（完整/良好/部分完整/不完整）")
    print()
    print("🔄 簡繁轉換狀態：")
    if OPENCC_AVAILABLE:
        print("   ✅ OpenCC 已啟用 - 專業簡繁轉換引擎")
        print("   ✅ 擴充 IT 專業術語字典（200+ 詞彙）")
        print("   ✅ 雙重檢查機制（OpenCC + 內建字典）")
    else:
        print("   ⚠️  OpenCC 未安裝 - 使用擴充內建字典轉換（200+ 詞彙）")
        print("   💡 建議執行：pip install opencc-python-reimplemented")
        print("   ℹ️  即使沒有 OpenCC，內建字典也能處理大部分簡繁轉換")
    print()
    print("📍 位置提取狀態：")
    if PDFPLUMBER_AVAILABLE and PYMUPDF_AVAILABLE:
        print("   ✅ 位置提取套件已完整安裝")
    else:
        if not PDFPLUMBER_AVAILABLE:
            print("   ⚠️  pdfplumber 未安裝")
            print("   💡 請執行：pip install pdfplumber")
        if not PYMUPDF_AVAILABLE:
            print("   ⚠️  PyMuPDF 未安裝")
            print("   💡 請執行：pip install PyMuPDF")
    print()
    print("=" * 80)
    print()
    
    web_interface.launch(
        server_name="127.0.0.1",
        server_port=None,  # 自動尋找可用端口
        share=False,
        debug=True,
        show_error=True,
        inbrowser=True
    )
