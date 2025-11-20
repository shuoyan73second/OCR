# ===============================================================================
# OCR_GRADIO_除錯診斷版.py
# 診斷為什麼圖片無法辨識，顯示詳細除錯資訊
# ===============================================================================

import gradio as gr
import time
from pathlib import Path
import io
from contextlib import redirect_stdout
import shutil
import torch
import re

print("=" * 80)
print("🔍 DeepSeek OCR 除錯診斷版")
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
from PIL import Image

# 建立暫存目錄
web_temp_dir = Path("gradio_temp")
web_temp_dir.mkdir(exist_ok=True)
print(f"✅ 暫存目錄：{web_temp_dir.resolve()}")
print("=" * 80)

# 初始化 OpenCC
if OPENCC_AVAILABLE:
    try:
        s2t_converter = opencc.OpenCC('s2twp')
        print("✅ OpenCC 轉換器初始化成功")
    except:
        OPENCC_AVAILABLE = False

# 載入模型
print("\n🤖 正在載入 DeepSeek OCR 模型...")
model_name = 'deepseek-ai/DeepSeek-OCR'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print("✅ Tokenizer 載入完成")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ 使用 GPU: {gpu_name}")
    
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
    print("⚠️  使用 CPU")
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

model = model.eval()
print("✅ 模型載入完成")
print("=" * 80)

# 簡繁轉換
def to_traditional(text):
    if not text or not OPENCC_AVAILABLE:
        return text
    try:
        return s2t_converter.convert(text)
    except:
        return text

# 除錯版 OCR - 顯示所有輸出
def debug_ocr(image_path, prompt):
    """除錯版 OCR - 顯示完整輸出"""
    
    # 檢查圖片
    try:
        img = Image.open(image_path)
        print(f"\n📊 圖片資訊：")
        print(f"   尺寸：{img.size}")
        print(f"   格式：{img.format}")
        print(f"   模式：{img.mode}")
    except Exception as e:
        print(f"❌ 無法讀取圖片：{e}")
        return None, f"無法讀取圖片：{e}"
    
    full_prompt = f"<image>\n<|grounding|>{prompt}"
    
    print(f"\n📋 提示詞：{prompt}")
    print(f"🔧 完整提示：{full_prompt}")
    print(f"🖼️  圖片路徑：{image_path}")
    
    output_buffer = io.StringIO()
    
    try:
        print("\n⏳ 開始推理...")
        start = time.time()
        
        with redirect_stdout(output_buffer):
            model.infer(
                tokenizer,
                prompt=full_prompt,
                image_file=str(image_path),
                output_path=str(web_temp_dir / "debug_result"),
                base_size=1024,
                image_size=640,
                save_results=False,
                crop_mode='crop'
            )
        
        elapsed = time.time() - start
        print(f"✅ 推理完成，耗時：{elapsed:.2f} 秒")
        
        # 獲取完整輸出
        full_output = output_buffer.getvalue()
        
        print(f"\n📊 輸出統計：")
        print(f"   總字元數：{len(full_output)}")
        print(f"   總行數：{len(full_output.split(chr(10)))}")
        
        # 顯示原始輸出前 500 字元
        print(f"\n📝 原始輸出（前 500 字元）：")
        print("=" * 80)
        print(full_output[:500])
        print("=" * 80)
        
        # 尋找分隔符
        delimiter = "=====================\n"
        pos = full_output.rfind(delimiter)
        
        print(f"\n🔍 分隔符位置：{pos}")
        
        if pos != -1:
            result = full_output[pos + len(delimiter):].strip()
            print(f"✅ 找到結果（從分隔符後）")
            print(f"   結果長度：{len(result)}")
            print(f"   結果前 200 字元：")
            print("   " + result[:200])
        else:
            print(f"⚠️  未找到分隔符，使用全部輸出")
            result = full_output.strip()
        
        # 檢查結果
        if not result:
            print(f"\n❌ 結果為空！")
            debug_info = f"""
### 除錯資訊

**推理時間：** {elapsed:.2f} 秒  
**輸出長度：** {len(full_output)} 字元  
**分隔符位置：** {pos}  
**結果：** 空

**完整輸出：**
```
{full_output}
```
"""
            return None, debug_info
        
        if len(result) < 10:
            print(f"\n⚠️  結果太短：{len(result)} 字元")
            print(f"   內容：{result}")
        
        return result, full_output
        
    except Exception as e:
        error_msg = f"❌ 推理錯誤：{e}"
        print(f"\n{error_msg}")
        import traceback
        traceback.print_exc()
        return None, error_msg

# 主處理函數
def process_file_debug(file, prompt, progress=gr.Progress()):
    if file is None:
        return "❌ 請上傳檔案"
    
    start_time = time.time()
    progress(0, desc="📁 讀取檔案...")
    
    filename = Path(file.name).name
    temp_path = web_temp_dir / filename
    shutil.copy(file.name, temp_path)
    
    print(f"\n{'=' * 80}")
    print(f"📥 檔案：{filename}")
    print(f"📂 路徑：{temp_path}")
    print(f"📊 大小：{temp_path.stat().st_size / 1024:.1f} KB")
    print(f"{'=' * 80}")
    
    images = []
    ext = temp_path.suffix.lower()
    
    if ext == ".pdf":
        if not PDF_SUPPORT:
            return "❌ PDF 支援未啟用"
        
        progress(0.1, desc="📄 轉換 PDF...")
        
        try:
            pdf_images = convert_from_path(str(temp_path), dpi=200)
            pdf_dir = web_temp_dir / "pdf_pages"
            pdf_dir.mkdir(exist_ok=True)
            
            for i, img in enumerate(pdf_images):
                page_path = pdf_dir / f"page_{i+1}.png"
                img.save(page_path, "PNG")
                images.append(str(page_path))
            
            print(f"✅ PDF 轉換完成：{len(images)} 頁")
            
        except Exception as e:
            return f"❌ PDF 轉換失敗：{e}"
    
    elif ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        images.append(str(temp_path))
        print(f"🖼️  圖片檔案")
    else:
        return f"❌ 不支援：{ext}"
    
    # 開始除錯辨識
    results = []
    
    for idx, img_path in enumerate(images):
        page_num = idx + 1
        
        print(f"\n{'=' * 80}")
        print(f"🔍 除錯辨識第 {page_num} 頁")
        print(f"{'=' * 80}")
        
        progress(0.3 + (idx / len(images)) * 0.6, desc=f"🔍 除錯辨識 {page_num}/{len(images)}...")
        
        result, debug_info = debug_ocr(img_path, prompt)
        
        if result:
            traditional = to_traditional(result)
            results.append(f"## 第 {page_num} 頁 ✅\n\n{traditional}")
            print(f"\n✅ 第 {page_num} 頁辨識成功")
        else:
            results.append(f"## 第 {page_num} 頁 ❌\n\n{debug_info}")
            print(f"\n❌ 第 {page_num} 頁辨識失敗")
    
    elapsed = time.time() - start_time
    
    header = f"""# 🔍 OCR 除錯診斷結果

**檔案：** {filename}
**頁數：** {len(images)} 頁
**耗時：** {elapsed:.2f} 秒
**模式：** 除錯診斷版

---

"""
    
    return header + "\n\n---\n\n".join(results)

# 建立介面
with gr.Blocks(title="DeepSeek OCR 除錯版", theme=gr.themes.Soft()) as app:
    
    gr.Markdown("# 🔍 DeepSeek OCR 除錯診斷版")
    gr.Markdown("## 診斷為什麼圖片無法辨識")
    
    gr.Markdown(f"""
    **除錯版特色：**
    - 🔍 顯示完整推理過程
    - 📊 顯示圖片資訊
    - 📝 顯示原始輸出
    - 🐛 詳細錯誤訊息
    - ⏱️ 顯示處理時間
    
    **系統狀態：**
    - ✅ 模型已載入
    - {'✅' if OPENCC_AVAILABLE else '❌'} 簡繁轉換
    - {'✅' if PDF_SUPPORT else '❌'} PDF 支援
    """)
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(
                label="📁 上傳圖片進行診斷",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
            )
            
            prompt_input = gr.Textbox(
                label="💬 提示詞",
                value="Extract all visible text from this image.",
                lines=3
            )
            
            submit_btn = gr.Button("🔍 開始除錯診斷", variant="primary", size="lg")
            
            gr.Markdown("""
            ---
            **除錯診斷說明：**
            
            🔍 **診斷項目**
            1. 圖片讀取檢查
            2. 圖片尺寸、格式
            3. 模型推理過程
            4. 原始輸出內容
            5. 結果提取過程
            
            📊 **輸出資訊**
            - 完整輸出長度
            - 分隔符位置
            - 結果內容預覽
            - 錯誤詳細訊息
            
            **如何使用：**
            1. 上傳無法辨識的圖片
            2. 點擊「開始除錯診斷」
            3. 查看詳細除錯資訊
            4. 根據資訊判斷問題
            """)
        
        with gr.Column():
            output = gr.Markdown(
                label="📄 除錯結果",
                value="""**除錯診斷版**

將顯示：
- 🖼️ 圖片資訊
- ⏱️ 處理時間
- 📝 原始輸出
- 🔍 結果提取過程
- ❌ 錯誤詳情

上傳圖片開始診斷。"""
            )
    
    submit_btn.click(
        fn=process_file_debug,
        inputs=[file_input, prompt_input],
        outputs=output
    )
    
    gr.Markdown("""
    ---
    ## 🐛 常見問題診斷
    
    ### 問題 1：顯示「此頁面可能沒有文字內容」
    
    **可能原因：**
    1. **輸出為空** - 模型沒有返回結果
    2. **分隔符問題** - 無法正確提取結果
    3. **圖片問題** - 圖片無法讀取或格式錯誤
    4. **提示詞問題** - 提示詞不當導致無輸出
    
    **除錯方法：**
    - 查看「原始輸出」是否有內容
    - 查看「分隔符位置」是否為 -1
    - 查看「圖片資訊」是否正常
    - 查看「推理時間」是否正常
    
    ---
    
    ### 問題 2：推理時間過長
    
    **可能原因：**
    1. 圖片太大
    2. GPU 記憶體不足
    3. 模型卡住
    
    **解決方法：**
    - 縮小圖片
    - 降低 DPI
    - 重啟程式
    
    ---
    
    ### 問題 3：結果亂碼或不完整
    
    **可能原因：**
    1. 字元編碼問題
    2. 提取邏輯錯誤
    3. 清理過度
    
    **解決方法：**
    - 查看原始輸出
    - 調整提取邏輯
    - 減少清理步驟
    
    ---
    
    **使用除錯版找出問題後，再使用正常版辨識！**
    """)

print("\n" + "=" * 80)
print("🌐 啟動除錯診斷介面...")
print("🔍 診斷版：顯示完整除錯資訊")
print("=" * 80)

if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
