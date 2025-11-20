# ===============================================================================
# OCR_GRADIO_V7_完整工作版.py
# 基於測試成功的版本，加入完整辨識功能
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
print("🚀 DeepSeek OCR 完整工作版")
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

# OCR 辨識函數
def ocr_image(image_path, prompt, progress_callback=None):
    """單張圖片 OCR"""
    full_prompt = f"<image>\n<|grounding|>{prompt}"
    
    output_buffer = io.StringIO()
    try:
        with redirect_stdout(output_buffer):
            model.infer(
                tokenizer,
                prompt=full_prompt,
                image_file=str(image_path),
                output_path=str(web_temp_dir / "temp_result"),
                base_size=1024,
                image_size=640,
                save_results=False,
                crop_mode='crop'
            )
        
        # 提取結果
        output = output_buffer.getvalue()
        delimiter = "=====================\n"
        pos = output.rfind(delimiter)
        
        if pos != -1:
            result = output[pos + len(delimiter):].strip()
            if result:
                return result
        
        # 如果沒有找到分隔符，嘗試直接使用輸出
        if len(output) > 100:
            return output
            
        return None
        
    except Exception as e:
        print(f"錯誤: {e}")
        return None

# 清理結果
def clean_result(text):
    """徹底清理 OCR 結果，移除所有特殊符號"""
    if not text:
        return ""
    
    # 移除所有特殊標記
    tags_to_remove = [
        "<|det|>", "<|/det|>", 
        "<|ref|>", "<|/ref|>", 
        "<|grounding|>",
        "<image>",
        "<|begin_of_text|>", "<|end_of_text|>",
        "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<|python_tag|>",
    ]
    
    for tag in tags_to_remove:
        text = text.replace(tag, "")
    
    # 移除所有座標標記 [[x1, y1, x2, y2]]
    text = re.sub(r'\[\[[\d\s,\.]+\]\]', '', text)
    
    # 移除多餘空白但保留換行
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if line:  # 只保留非空行
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)

# 主處理函數
def process_file(file, prompt, progress=gr.Progress()):
    """處理上傳的檔案"""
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
            pdf_images = convert_from_path(str(temp_path), dpi=200)
            pdf_dir = web_temp_dir / "pdf_pages"
            pdf_dir.mkdir(exist_ok=True)
            
            for i, img in enumerate(pdf_images):
                img_path = pdf_dir / f"page_{i+1}.png"
                img.save(img_path, "PNG")
                images.append(str(img_path))
            
            print(f"✅ 轉換完成: {len(images)} 頁")
            
        except Exception as e:
            return f"❌ PDF 轉換失敗: {e}"
    
    elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        images.append(str(temp_path))
        print("🖼️  圖片檔案")
    else:
        return f"❌ 不支援的格式: {ext}"
    
    if not images:
        return "❌ 沒有圖片可處理"
    
    # 優化提示詞 - 強調完整提取
    if "table" not in prompt.lower():
        enhanced_prompt = f"{prompt} Extract every single word and character visible in the image, including text in graphics and diagrams. Convert tables to markdown."
    else:
        enhanced_prompt = f"{prompt} Extract all text completely and accurately."
    
    print(f"📋 提示詞: {enhanced_prompt}")
    print(f"📊 處理 {len(images)} 頁")
    print("=" * 80)
    
    # 辨識所有頁面
    results = []
    total = len(images)
    
    for idx, img_path in enumerate(images):
        page_num = idx + 1
        print(f"\n📄 處理第 {page_num}/{total} 頁...")
        
        progress(0.2 + (idx / total) * 0.7, desc=f"🔄 辨識第 {page_num}/{total} 頁...")
        
        raw_result = ocr_image(img_path, enhanced_prompt)
        
        if raw_result:
            # 清理結果
            cleaned = clean_result(raw_result)
            
            # 簡繁轉換
            if OPENCC_AVAILABLE:
                cleaned = to_traditional(cleaned)
            
            # 檢查是否有內容
            if len(cleaned) > 10:
                has_table = "|" in cleaned and "---" in cleaned
                indicator = " 📊" if has_table else ""
                results.append(f"## 第 {page_num} 頁{indicator}\n\n{cleaned}")
                print(f"✅ 辨識成功 ({len(cleaned)} 字元)")
            else:
                results.append(f"## 第 {page_num} 頁\n\n*內容太少或無法識別*")
                print("⚠️  內容太少")
        else:
            results.append(f"## 第 {page_num} 頁\n\n*無法識別內容*")
            print("❌ 辨識失敗")
    
    progress(0.95, desc="📝 整理結果...")
    
    # 組合結果
    elapsed = time.time() - start_time
    
    print(f"\n{'=' * 80}")
    print(f"✅ 完成！耗時 {elapsed:.1f} 秒")
    print(f"{'=' * 80}\n")
    
    header = f"""# 📄 OCR 辨識結果

**檔案:** {filename}
**頁數:** {len(images)} 頁
**耗時:** {elapsed:.1f} 秒
**簡繁轉換:** {'✅ 已啟用' if OPENCC_AVAILABLE else '❌ 未啟用'}

---

"""
    
    full_result = header + "\n\n---\n\n".join(results)
    
    progress(1.0, desc=f"🎉 完成！")
    
    return full_result

# 建立介面
with gr.Blocks(title="DeepSeek OCR 完整版", theme=gr.themes.Soft()) as app:
    
    gr.Markdown("# 🔍 DeepSeek OCR 辨識系統（完整工作版）")
    gr.Markdown("## ✅ 測試成功版本 - 穩定可靠")
    
    gr.Markdown(f"""
    **系統狀態：**
    - ✅ 模型已載入
    - {'✅' if OPENCC_AVAILABLE else '❌'} 簡繁轉換
    - {'✅' if PDF_SUPPORT else '❌'} PDF 支援
    - ✅ 表格識別
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="📁 上傳檔案",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
            )
            
            prompt_input = gr.Textbox(
                label="💬 辨識提示詞",
                value="Extract all visible text from this document completely and accurately. Preserve all content including headers, body text, captions, and any text within images. Convert tables to markdown format.",
                lines=4
            )
            
            submit_btn = gr.Button("🚀 開始辨識", variant="primary", size="lg")
            
            gr.Markdown("""
            ---
            **使用說明：**
            1. 上傳 PDF 或圖片檔案
            2. 使用預設提示詞（已優化完整提取）
            3. 點擊「開始辨識」
            4. 等待辨識完成
            
            **提示：**
            - 建議圖片解析度 ≥ 200 DPI
            - PDF 會自動轉換為圖片
            - 表格會轉為 Markdown 格式
            - 自動移除所有特殊符號
            - 完整提取圖片內所有可見文字
            """)
        
        with gr.Column(scale=1):
            output = gr.Markdown(
                label="📄 辨識結果",
                value="*辨識結果將顯示於此*"
            )
    
    submit_btn.click(
        fn=process_file,
        inputs=[file_input, prompt_input],
        outputs=output
    )

print("\n" + "=" * 80)
print("🌐 啟動網頁介面...")
print("=" * 80)

if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
