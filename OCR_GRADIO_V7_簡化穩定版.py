# ===============================================================================
# 檔案名稱：OCR_GRADIO_V7_簡化穩定版.py
# 說明：DeepSeek OCR 網頁應用程式（精簡穩定版）
# 版本：7.0 - 簡化穩定版
# 最後更新：2025-01-17
# ===============================================================================

"""
簡化版本特色：
- 移除複雜的位置提取功能（避免錯誤）
- 保留核心 OCR 辨識功能
- 簡單可靠的簡繁轉換
- 完整的表格識別
- 段落保留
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

# 簡繁轉換套件
try:
    import opencc
    OPENCC_AVAILABLE = True
    print("✅ OpenCC 簡繁轉換套件載入成功")
except ImportError:
    OPENCC_AVAILABLE = False
    print("⚠️  OpenCC 未安裝，將使用基本轉換")

# PDF 處理套件
try:
    from pdf2image import convert_from_path
    PDF_SUPPORT_ENABLED = True
    print("✅ PDF 處理套件載入成功")
except ImportError:
    PDF_SUPPORT_ENABLED = False
    print("⚠️  PDF 處理套件未安裝")

from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# 建立暫存目錄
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
    except Exception as e:
        print(f"⚠️  OpenCC 初始化失敗：{e}")
        OPENCC_AVAILABLE = False

print("=" * 80)
print()

# ===============================================================================
# 第三部分：模型載入與初始化
# ===============================================================================

print("=" * 80)
print("🤖 正在載入 DeepSeek OCR 深度學習模型...")
print("=" * 80)

model_name = 'deepseek-ai/DeepSeek-OCR'

print("📝 步驟 1/2：正在載入 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✅ Tokenizer 載入完成")

print("🔧 步驟 2/2：正在載入 OCR 辨識模型...")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ 偵測到 GPU：{gpu_name}")
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )
    
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=quantization_config,
        torch_dtype=torch.float32,
        device_map="auto",
    )
    model = model.eval()
    print("✅ 模型已成功載入至 GPU")
else:
    print("⚠️  未偵測到 GPU，使用 CPU")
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

def convert_to_traditional_chinese(text: str) -> str:
    """
    簡單可靠的簡繁轉換
    """
    if not text or not isinstance(text, str):
        return text
    
    if OPENCC_AVAILABLE:
        try:
            return s2t_converter.convert(text)
        except Exception as e:
            print(f"⚠️  簡繁轉換錯誤：{e}")
            return text
    else:
        return text


def run_ocr_on_images(model_obj, tokenizer_obj, image_list, prompt, progress_callback=None):
    """
    對多張圖片執行 OCR 識別
    """
    all_page_results = []
    
    # 優化提示詞
    if "table" not in prompt.lower() and "表格" not in prompt:
        enhanced_prompt = f"{prompt} Preserve all tables and convert them to markdown format."
    else:
        enhanced_prompt = prompt
    
    full_prompt = f"<image>\n<|grounding|>{enhanced_prompt}"
    
    print(f"\n{'=' * 80}")
    print(f"📋 提示詞：{enhanced_prompt}")
    print(f"🔄 簡繁轉換：{'啟用' if OPENCC_AVAILABLE else '停用'}")
    print(f"{'=' * 80}\n")
    
    total_pages = len(image_list)
    
    for page_index, img_path_str in enumerate(image_list):
        page_num = page_index + 1
        img_path = Path(img_path_str)
        
        print(f"📄 正在處理第 {page_num}/{total_pages} 頁...")
        
        if progress_callback is not None:
            current_progress = 0.25 + (page_index / total_pages) * 0.65
            progress_callback(current_progress, desc=f"🔄 正在辨識第 {page_num}/{total_pages} 頁...")
        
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
                # 轉換為繁體中文
                traditional_result = convert_to_traditional_chinese(page_result)
                
                # 檢查是否包含表格
                has_table = "|" in traditional_result and "---" in traditional_result
                table_indicator = " 📊" if has_table else ""
                
                all_page_results.append(f"## 第 {page_num} 頁{table_indicator}\n\n{traditional_result}")
                print(f"   ✅ 第 {page_num} 頁辨識成功")
            else:
                all_page_results.append(f"## 第 {page_num} 頁\n\n*此頁面無法識別文字內容*")
                print(f"   ⚠️  第 {page_num} 頁：無內容")
                    
        except Exception as e:
            error_message = f"## 第 {page_num} 頁\n\n**錯誤：** {str(e)}"
            all_page_results.append(error_message)
            print(f"   ❌ 第 {page_num} 頁發生錯誤：{e}")
    
    print(f"\n{'=' * 80}")
    print(f"✅ 完成 {total_pages} 頁的辨識")
    print(f"{'=' * 80}\n")
    
    return "\n\n---\n\n".join(all_page_results)


def clean_result(raw_text):
    """清理 OCR 辨識結果"""
    pattern = re.compile(
        r"<\|det\|>\[\[.*?\]\]<\|/det\|>\s*(.*?)(?=<\|ref\|>|$)", 
        re.DOTALL
    )
    
    matches = pattern.findall(raw_text)
    
    if not matches:
        # 移除特殊標記
        cleaned = raw_text
        for tag in ["<|det|>", "<|/det|>", "<|ref|>", "<|/ref|>", "<image>", "<|grounding|>"]:
            cleaned = cleaned.replace(tag, "")
        cleaned = re.sub(r'\[\[.*?\]\]', '', cleaned)
        return convert_to_traditional_chinese(cleaned.strip())
    
    cleaned_segments = []
    for segment in matches:
        clean_text = segment.strip()
        if clean_text and not clean_text.startswith("<|"):
            cleaned_segments.append(clean_text)
    
    if cleaned_segments:
        merged = "\n".join(cleaned_segments)
        return convert_to_traditional_chinese(merged)
    else:
        return "*（辨識結果為空）*"


def process_file(uploaded_file, user_prompt, model_obj, tokenizer_obj, progress=gr.Progress()):
    """處理上傳的檔案"""
    if uploaded_file is None:
        return "❌ 未上傳檔案"
    
    start_time = time.time()
    
    progress(0, desc="📁 正在讀取檔案...")
    
    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    shutil.copy(uploaded_file.name, processing_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 檔案：{original_filename}")
    print(f"{'=' * 80}\n")
    
    image_file_list = []
    file_extension = processing_path.suffix.lower()
    
    if file_extension == ".pdf":
        print("📄 PDF 文件")
        
        if not PDF_SUPPORT_ENABLED:
            return "❌ PDF 處理套件未安裝"
        
        progress(0.1, desc="📄 正在轉換 PDF...")
        
        try:
            pdf_images = convert_from_path(str(processing_path), dpi=200, fmt='png')
            pdf_pages_dir = web_temp_dir / "pdf_pages"
            pdf_pages_dir.mkdir(exist_ok=True)
            
            for page_idx, page_image in enumerate(pdf_images):
                page_number = page_idx + 1
                page_path = pdf_pages_dir / f"page_{page_number:03d}.png"
                page_image.save(page_path, "PNG")
                image_file_list.append(str(page_path))
            
            print(f"✅ PDF 轉換完成，共 {len(image_file_list)} 頁")
            progress(0.2, desc=f"✅ PDF 轉換完成（{len(image_file_list)} 頁）")
            
        except Exception as e:
            return f"❌ PDF 轉換錯誤：{str(e)}"
    
    elif file_extension in [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"]:
        print(f"🖼️  圖片檔案")
        image_file_list.append(str(processing_path))
        progress(0.2, desc="✅ 圖片讀取完成")
    else:
        return f"❌ 不支援的檔案格式：{file_extension}"
    
    if not image_file_list:
        return "❌ 沒有可處理的內容"
    
    print(f"\n{'=' * 80}")
    print(f"🚀 開始 OCR 辨識")
    print(f"📊 待處理：{len(image_file_list)} 頁")
    print(f"{'=' * 80}\n")
    
    progress(0.25, desc="🚀 開始 OCR 辨識...")
    
    raw_result = run_ocr_on_images(
        model_obj, 
        tokenizer_obj, 
        image_file_list, 
        user_prompt, 
        progress
    )
    
    progress(0.92, desc="🔧 正在清理結果...")
    print("\n🔧 正在清理結果...")
    
    final_result = clean_result(raw_result)
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 辨識完成！")
    print(f"⏱️  耗時：{elapsed:.2f} 秒")
    print(f"{'=' * 80}\n")
    
    result_header = (
        f"# 📄 OCR 辨識結果\n\n"
        f"**檔案：** {original_filename}\n"
        f"**頁數：** {len(image_file_list)} 頁\n"
        f"**耗時：** {elapsed:.2f} 秒\n"
        f"**字數：** {len(final_result)} 字元\n"
        f"**簡繁轉換：** {'✅ 已啟用' if OPENCC_AVAILABLE else '❌ 未啟用'}\n\n"
        f"---\n\n"
    )
    
    full_result = result_header + final_result
    
    progress(1.0, desc=f"🎉 完成！耗時 {elapsed:.2f} 秒")
    
    return full_result


# ===============================================================================
# 第五部分：Gradio 網頁介面
# ===============================================================================

print("=" * 80)
print("🌐 正在建立網頁介面...")
print("=" * 80)

DEFAULT_PROMPT = "Extract all text from this document, preserve tables and convert them to markdown format. 請辨識所有文字與表格。"

with gr.Blocks(
    title="DeepSeek OCR 簡化穩定版",
    theme=gr.themes.Soft()
) as web_interface:
    
    gr.Markdown("# 🔍 DeepSeek OCR 辨識系統（簡化穩定版）")
    gr.Markdown("## V7.0 - 精簡穩定，可靠辨識")
    
    gr.Markdown("""
    **功能特色：**
    - ✅ 完整 OCR 文字辨識
    - ✅ 表格自動轉換為 Markdown
    - ✅ 自動簡繁轉換（需安裝 OpenCC）
    - ✅ 支援 PDF 多頁處理
    - ✅ 支援各種圖片格式
    - ✅ 穩定可靠，移除複雜功能
    """)
    
    if not OPENCC_AVAILABLE:
        gr.Markdown("""
        ---
        ⚠️ **建議安裝 OpenCC 以啟用簡繁轉換：**
        ```bash
        pip install opencc-python-reimplemented
        ```
        ---
        """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="📁 上傳檔案（PDF 或圖片）",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"],
                file_count="single"
            )
            
            prompt_textbox = gr.Textbox(
                label="💬 辨識提示詞",
                value=DEFAULT_PROMPT,
                lines=4,
                placeholder="例如：Extract all text and tables from this document.",
            )
            
            process_button = gr.Button(
                "🚀 開始辨識",
                variant="primary",
                size="lg"
            )
            
            gr.Markdown("""
            ---
            **使用說明：**
            1. 上傳 PDF 或圖片檔案
            2. 使用預設提示詞即可
            3. 點擊「開始辨識」
            4. 等待辨識完成（會顯示進度）
            5. 查看右側辨識結果
            
            **提示：**
            - PDF 會自動轉換為圖片後辨識
            - 表格會自動轉換為 Markdown 格式
            - 建議安裝 OpenCC 以啟用簡繁轉換
            """)
        
        with gr.Column(scale=1):
            result_output = gr.Markdown(
                label="📄 辨識結果",
                value="*辨識結果將顯示於此*\n\n請上傳檔案並開始辨識。"
            )
    
    def process_with_progress(file, prompt, progress=gr.Progress()):
        return process_file(file, prompt, model, tokenizer, progress)
    
    process_button.click(
        fn=process_with_progress,
        inputs=[file_upload, prompt_textbox],
        outputs=[result_output]
    )

print("✅ 網頁介面建立完成")
print()

# ===============================================================================
# 第六部分：應用程式啟動
# ===============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 啟動 DeepSeek OCR 簡化穩定版")
    print("=" * 80)
    print()
    print("📍 請在瀏覽器開啟：http://127.0.0.1:7860")
    print()
    print("✨ 功能特色：")
    print("   • 完整 OCR 文字辨識")
    print("   • 表格自動轉 Markdown")
    print("   • 自動簡繁轉換（需 OpenCC）")
    print("   • 支援 PDF 多頁處理")
    print("   • 精簡穩定，可靠運行")
    print()
    print("🔄 簡繁轉換：", "✅ 已啟用" if OPENCC_AVAILABLE else "❌ 未啟用（建議安裝 opencc-python-reimplemented）")
    print("📄 PDF 支援：", "✅ 已啟用" if PDF_SUPPORT_ENABLED else "❌ 未啟用（需安裝 pdf2image）")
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
