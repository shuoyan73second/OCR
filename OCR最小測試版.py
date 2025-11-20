# ===============================================================================
# 最小測試版 - 用來診斷問題
# ===============================================================================

import gradio as gr
from pathlib import Path
import time

print("=" * 80)
print("🧪 OCR 最小測試版")
print("=" * 80)

# 測試 1: 基本套件
print("\n測試 1: 檢查基本套件...")
try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
except:
    print("❌ PyTorch 未安裝")

try:
    from transformers import AutoModel, AutoTokenizer
    print("✅ Transformers 已安裝")
except:
    print("❌ Transformers 未安裝")

# 測試 2: GPU
print("\n測試 2: 檢查 GPU...")
try:
    import torch
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  使用 CPU")
except:
    print("❌ 無法檢查 GPU")

# 測試 3: 載入模型
print("\n測試 3: 載入模型...")
print("這可能需要幾分鐘...")

try:
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    import torch
    
    model_name = 'deepseek-ai/DeepSeek-OCR'
    
    # 載入 tokenizer
    print("載入 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print("✅ Tokenizer OK")
    
    # 載入模型
    print("載入模型（這會花一些時間）...")
    if torch.cuda.is_available():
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
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
    
    model = model.eval()
    print("✅ 模型載入成功")
    
    MODEL_LOADED = True
    
except Exception as e:
    print(f"❌ 模型載入失敗：{e}")
    MODEL_LOADED = False
    model = None
    tokenizer = None

# 測試 4: 建立簡單介面
print("\n測試 4: 建立測試介面...")

def simple_test(file):
    """簡單測試函數"""
    if file is None:
        return "❌ 沒有上傳檔案"
    
    if not MODEL_LOADED:
        return "❌ 模型未載入成功，請檢查上面的錯誤訊息"
    
    try:
        filename = Path(file.name).name
        return f"""
# 測試結果

**檔案名稱：** {filename}
**檔案路徑：** {file.name}
**模型狀態：** ✅ 已載入

---

## 下一步

如果看到這個訊息，表示：
1. ✅ 檔案上傳成功
2. ✅ 模型已載入
3. ✅ 程式運行正常

**現在的問題可能是：**
- OCR 辨識流程有問題
- 提示詞不正確
- 圖片處理有問題

**請提供：**
1. 您上傳的是什麼類型的檔案？（PDF/圖片）
2. 檔案內容是什麼？（文字/表格/圖表）
3. 終端顯示了什麼錯誤訊息？
"""
    except Exception as e:
        return f"❌ 錯誤：{str(e)}"

# 建立介面
with gr.Blocks(title="OCR 測試") as demo:
    gr.Markdown("# 🧪 OCR 最小測試版")
    gr.Markdown("## 用來診斷為什麼辨識失敗")
    
    if MODEL_LOADED:
        gr.Markdown("### ✅ 模型已成功載入")
    else:
        gr.Markdown("### ❌ 模型載入失敗，請檢查上面的錯誤訊息")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="上傳測試檔案")
            test_btn = gr.Button("測試上傳", variant="primary")
        
        with gr.Column():
            output = gr.Markdown(label="測試結果")
    
    test_btn.click(fn=simple_test, inputs=file_input, outputs=output)
    
    gr.Markdown("""
    ---
    ## 🔍 診斷步驟
    
    1. **檢查上面的載入訊息**
       - 如果有 ❌，請先解決該問題
       - 所有項目都要是 ✅
    
    2. **上傳一個測試檔案**
       - 可以是 PDF 或圖片
       - 點擊「測試上傳」
    
    3. **查看測試結果**
       - 如果看到檔案資訊，表示上傳成功
       - 如果看到錯誤，請回報錯誤訊息
    
    4. **提供資訊**
       - 終端視窗顯示的所有訊息
       - 上傳的檔案類型
       - 錯誤截圖
    """)

print("\n=" * 80)
print("啟動測試介面...")
print("=" * 80)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )
