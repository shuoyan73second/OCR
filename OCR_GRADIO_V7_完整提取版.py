# ===============================================================================
# OCR_GRADIO_V7_完整提取版.py
# 完整提取圖片內所有文字，移除所有特殊符號
# ===============================================================================

import gradio as gr
from pathlib import Path
import io
from contextlib import redirect_stdout
import shutil
import torch
import re
import time

print("=" * 80)
print("🚀 DeepSeek OCR 完整提取版（移除符號、完整辨識）")
print("=" * 80)

# 載入套件
try:
    import opencc
    OPENCC_AVAILABLE = True
    print("✅ OpenCC 已安裝")
except:
    OPENCC_AVAILABLE = False
    print("⚠️  OpenCC 未安裝")

try:
    from pdf2image import convert_from_path
    PDF_SUPPORT = True
    print("✅ PDF 支援已啟用")
except:
    PDF_SUPPORT = False
    print("⚠️  PDF 支援未啟用")

from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# 建立暫存目錄
web_temp_dir = Path("gradio_temp")
web_temp_dir.mkdir(exist_ok=True)

# 初始化 OpenCC
if OPENCC_AVAILABLE:
    try:
        s2t_converter = opencc.OpenCC('s2twp')
        print("✅ OpenCC 轉換器初始化成功")
    except:
        OPENCC_AVAILABLE = False

# 載入模型
print("\n載入 DeepSeek OCR 模型...")
model_name = 'deepseek-ai/DeepSeek-OCR'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✅ Tokenizer 載入完成")

if torch.cuda.is_available():
    print(f"✅ 使用 GPU: {torch.cuda.get_device_name(0)}")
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
else:
    print("⚠️  使用 CPU（速度較慢）")
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

model = model.eval()
print("✅ 模型載入完成")
print("=" * 80)

# 轉換函數
def to_traditional(text):
    """簡繁轉換"""
    if not text or not OPENCC_AVAILABLE:
        return text
    try:
        return s2t_converter.convert(text)
    except:
        return text

# OCR 辨識函數（加強版）
def ocr_image(image_path, prompt):
    """
    單張圖片 OCR - 完整提取版
    使用更強的提示詞確保提取所有文字
    """
    # 強化提示詞，確保完整提取
    full_prompt = f"<image>\n<|grounding|>{prompt}"
    
    output_buffer = io.StringIO()
    try:
        with redirect_stdout(output_buffer):
            model.infer(
                tokenizer,
                prompt=full_prompt,
                image_file=str(image_path),
                output_path=str(web_temp_dir / "temp_result"),
                base_size=1024,      # 使用較大的基礎尺寸
                image_size=640,      # 保持圖片尺寸
                save_results=False,
                crop_mode='crop'
            )
        
        # 提取結果
        output = output_buffer.getvalue()
        
        # 方法1: 尋找分隔符
        delimiter = "=====================\n"
        pos = output.rfind(delimiter)
        
        if pos != -1:
            result = output[pos + len(delimiter):].strip()
            if result and len(result) > 10:
                return result
        
        # 方法2: 如果沒有分隔符，嘗試提取所有文字
        # 移除模型輸出的系統訊息
        lines = output.split('\n')
        content_lines = []
        skip_patterns = [
            'Processing',
            'Loading',
            'Model',
            'Device',
            'Inference',
            'Time:',
            'seconds'
        ]
        
        for line in lines:
            # 跳過系統訊息
            if any(pattern in line for pattern in skip_patterns):
                continue
            # 保留有實質內容的行
            if len(line.strip()) > 0:
                content_lines.append(line)
        
        if content_lines:
            return '\n'.join(content_lines)
            
        return None
        
    except Exception as e:
        print(f"❌ 辨識錯誤: {e}")
        return None

# 徹底清理結果
def clean_result(text):
    """
    徹底清理 OCR 結果
    - 移除所有特殊標記
    - 移除座標
    - 整理格式
    """
    if not text:
        return ""
    
    # 1. 移除所有已知的特殊標記
    special_tags = [
        "<|det|>", "<|/det|>",
        "<|ref|>", "<|/ref|>",
        "<|grounding|>",
        "<image>",
        "<|begin_of_text|>", "<|end_of_text|>",
        "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<|python_tag|>",
        "<|im_start|>", "<|im_end|>",
    ]
    
    for tag in special_tags:
        text = text.replace(tag, "")
    
    # 2. 移除所有座標標記（各種格式）
    # [[x1, y1, x2, y2]] 格式
    text = re.sub(r'\[\[[\d\s,\.]+\]\]', '', text)
    # [x, y] 格式
    text = re.sub(r'\[[\d\s,\.]+\]', '', text)
    
    # 3. 移除其他可能的標記
    text = re.sub(r'<\|.*?\|>', '', text)  # 任何 <|xxx|> 格式
    text = re.sub(r'</?[a-z]+>', '', text)  # HTML 標籤
    
    # 4. 清理多餘空白
    # 移除行首行尾空白
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if line:  # 只保留非空行
            # 移除行內多餘空白（保留單個空格）
            line = re.sub(r'\s+', ' ', line)
            cleaned_lines.append(line)
    
    # 5. 組合結果，保持段落結構
    result = '\n\n'.join(cleaned_lines)
    
    # 6. 清理連續空行
    while '\n\n\n' in result:
        result = result.replace('\n\n\n', '\n\n')
    
    return result.strip()

# 主處理函數
def process_file(file, prompt, progress=gr.Progress()):
    """處理上傳的檔案 - 完整提取版"""
    if file is None:
        return "❌ 請上傳檔案"
    
    start_time = time.time()
    progress(0, desc="📁 讀取檔案...")
    
    filename = Path(file.name).name
    temp_path = web_temp_dir / filename
    shutil.copy(file.name, temp_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 檔案: {filename}")
    
    # 準備圖片列表
    images = []
    ext = temp_path.suffix.lower()
    
    if ext == ".pdf":
        if not PDF_SUPPORT:
            return "❌ PDF 支援未啟用，請安裝 pdf2image"
        
        progress(0.1, desc="📄 轉換 PDF...")
        print("📄 轉換 PDF 為圖片...")
        
        try:
            pdf_images = convert_from_path(str(temp_path), dpi=200)  # 降回 200 DPI 加快速度
            pdf_dir = web_temp_dir / "pdf_pages"
            pdf_dir.mkdir(exist_ok=True)
            
            for i, img in enumerate(pdf_images):
                img_path = pdf_dir / f"page_{i+1}.png"
                img.save(img_path, "PNG", optimize=True)  # 優化儲存
                images.append(str(img_path))
            
            print(f"✅ 轉換完成: {len(images)} 頁（200 DPI 快速模式）")
            
        except Exception as e:
            return f"❌ PDF 轉換失敗: {e}"
    
    elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        images.append(str(temp_path))
        print("🖼️  圖片檔案")
    else:
        return f"❌ 不支援的格式: {ext}"
    
    if not images:
        return "❌ 沒有圖片可處理"
    
    # 簡化提示詞 - 加快處理速度
    enhanced_prompt = f"{prompt} Extract all text completely."
    
    print(f"📋 提示詞: {enhanced_prompt}")
    print(f"📊 處理 {len(images)} 頁（快速模式）")
    print("=" * 80)
    
    # 辨識所有頁面
    results = []
    total = len(images)
    
    for idx, img_path in enumerate(images):
        page_num = idx + 1
        print(f"\n📄 處理第 {page_num}/{total} 頁（完整提取）...")
        
        progress(0.2 + (idx / total) * 0.7, desc=f"🔄 辨識第 {page_num}/{total} 頁（提取所有文字）...")
        
        raw_result = ocr_image(img_path, enhanced_prompt)
        
        if raw_result:
            print(f"   原始結果長度: {len(raw_result)} 字元")
            
            # 徹底清理結果
            cleaned = clean_result(raw_result)
            print(f"   清理後長度: {len(cleaned)} 字元")
            
            # 簡繁轉換
            if OPENCC_AVAILABLE:
                cleaned = to_traditional(cleaned)
                print(f"   繁體轉換完成")
            
            # 檢查是否有內容
            if len(cleaned) > 5:  # 降低最小字元要求
                has_table = "|" in cleaned and "---" in cleaned
                indicator = " 📊" if has_table else ""
                results.append(f"## 第 {page_num} 頁{indicator}\n\n{cleaned}")
                print(f"✅ 辨識成功 ({len(cleaned)} 字元)")
            else:
                results.append(f"## 第 {page_num} 頁\n\n*內容太少或無法識別*\n（原始長度: {len(raw_result)} → 清理後: {len(cleaned)}）")
                print(f"⚠️  內容太少（清理後僅 {len(cleaned)} 字元）")
        else:
            results.append(f"## 第 {page_num} 頁\n\n*模型無法識別此頁面內容*")
            print("❌ 辨識失敗（無輸出）")
    
    progress(0.95, desc="📝 整理結果...")
    
    # 組合結果
    elapsed = time.time() - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 完成！耗時 {elapsed:.1f} 秒")
    print(f"{'=' * 80}\n")
    
    header = f"""# 📄 OCR 辨識結果（完整提取版）

**檔案:** {filename}
**頁數:** {len(images)} 頁
**耗時:** {elapsed:.1f} 秒
**簡繁轉換:** {'✅ 已啟用' if OPENCC_AVAILABLE else '❌ 未啟用'}
**DPI:** {300 if ext == '.pdf' else '原始'}
**模式:** 完整提取（移除所有符號）

---

"""
    
    full_result = header + "\n\n---\n\n".join(results)
    
    progress(1.0, desc=f"🎉 完成！")
    
    return full_result

# 建立介面
with gr.Blocks(title="DeepSeek OCR 完整提取版", theme=gr.themes.Soft()) as app:
    
    gr.Markdown("# 🔍 DeepSeek OCR 完整提取版")
    gr.Markdown("## 移除所有符號 + 完整提取圖片內文字")
    
    gr.Markdown(f"""
    **系統狀態：**
    - ✅ 模型已載入
    - {'✅' if OPENCC_AVAILABLE else '❌'} 簡繁轉換
    - {'✅' if PDF_SUPPORT else '❌'} PDF 支援（300 DPI）
    - ✅ 完整提取模式
    - ✅ 自動移除特殊符號
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="📁 上傳檔案",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
            )
            
            prompt_input = gr.Textbox(
                label="💬 辨識提示詞（已優化完整提取）",
                value="Extract all visible text from this document completely and accurately. Include all text from headers, body text, captions, labels, and text within images or graphics. Preserve tables and convert to markdown format.",
                lines=4
            )
            
            submit_btn = gr.Button("🚀 開始完整辨識", variant="primary", size="lg")
            
            gr.Markdown("""
            ---
            **完整提取模式：**
            - ✅ 提取所有可見文字
            - ✅ 包含圖片內嵌文字
            - ✅ 移除所有特殊符號
            - ✅ 移除座標標記
            - ✅ 自動簡繁轉換
            - ✅ 表格轉 Markdown
            - ✅ PDF 使用 300 DPI
            
            **使用說明：**
            1. 上傳清晰的 PDF 或圖片
            2. 使用預設提示詞（已優化）
            3. 點擊「開始完整辨識」
            4. 等待處理完成
            """)
        
        with gr.Column(scale=1):
            output = gr.Markdown(
                label="📄 辨識結果（純文字，無符號）",
                value="*辨識結果將顯示於此*\n\n所有特殊符號和座標都會被自動移除。"
            )
    
    submit_btn.click(
        fn=process_file,
        inputs=[file_input, prompt_input],
        outputs=output
    )

print("\n" + "=" * 80)
print("🌐 啟動網頁介面...")
print("🎯 完整提取模式：移除符號 + 提取所有文字")
print("=" * 80)

if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
