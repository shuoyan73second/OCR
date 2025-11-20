# -------------------------------------------------------------------------------
# 檔名：app.py (Florence-2 最終版)
#
# 說明：
# 1. 拋棄 DeepSeek-OCR，改用 Microsoft Florence-2-base-ft 模型。
# 2. 此模型更小、更快，專為 float16 優化，完美相容 GTX 1660 6GB VRAM。
# 3. 解決了 VRAM 不足和 "Half/Float" 程式碼 Bug 的所有問題。
# -------------------------------------------------------------------------------

# --- 0. 載入所有需要的函式庫 ---
import gradio as gr
import time
from pathlib import Path
import os
import shutil
import torch
from PIL import Image

# 檢查 PDF 支援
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
    print("   請在您的電腦上手動安裝 Poppler，然後『重新啟動 VSCode』。")
    print("="*50)
    pass

# 載入 Florence-2 需要的 transformers 函式庫
try:
    from transformers import AutoModelForCausalLM, AutoProcessor
    print("✅ 'transformers' 載入成功。")
except ImportError:
    print("❌ 找不到 'transformers'。請在您的 conda 環境中執行：")
    print("   pip install transformers einops accelerate")
    exit()


# --- 1. [模型載入] 載入 Florence-2 (輕量、高效) ---
print("="*50)
print("🤖 正在載入 Microsoft Florence-2-base-ft 模型...")

# 確保 CUDA 可用
if not torch.cuda.is_available():
    print("❌ 錯誤: 未偵測到 CUDA (GPU)。此程式需要 GPU 才能運行。")
    print("   請檢查您的 NVIDIA 驅動程式和 PyTorch 安裝。")
    exit()

print(f"檢測到 GPU: {torch.cuda.get_device_name(0)}")

try:
    model_path = "microsoft/Florence-2-base-ft"
    
    # 載入模型，指定使用 float16 (Half)，並移至 GPU
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        trust_remote_code=True,
        torch_dtype=torch.float16 
    ).to("cuda")
    model = model.eval() # 設定為評估 (推論) 模式

    # 載入處理器 (Processor)，它會處理圖片和文字
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    
    print("✅ Florence-2 模型和處理器載入 GPU 成功！")
    print("   VRAM 佔用極低，相容性極佳。")

except Exception as e:
    print("\n" + "="*50)
    print("❌ [模型載入失敗] 錯誤:", e)
    print("   請檢查您的網路連線 (是否能連上 Hugging Face)。")
    print("="*50)
    exit()

print("="*50)


# --- 2. [暫存目錄] (與之前相同) ---
web_temp_dir = Path("gradio_temp") 
web_temp_dir.mkdir(exist_ok=True)
print(f"✅ 暫存目錄建立於: {web_temp_dir.resolve()}")


# --- 3. [核心 OCR 函式] (Florence-2 的全新推論邏輯) ---
def run_florence_ocr(model_obj, processor_obj, image_pil, task_prompt):
    """
    使用 Florence-2 執行單張圖片的 OCR 任務。
    
    Args:
        model_obj: 載入的 Florence-2 模型
        processor_obj: 載入的 Florence-2 處理器
        image_pil: 一張 PIL Image 物件
        task_prompt: Florence-2 的任務指令 (例如 "<OCR>")
    
    Returns:
        辨識出的文字 (str)
    """
    try:
        # 1. 準備輸入：處理器會將「任務指令」和「圖片」打包
        inputs = processor_obj(
            text=task_prompt, 
            images=image_pil, 
            return_tensors="pt"
        ).to("cuda") # 將輸入資料移至 GPU

        # 2. 生成 token (模型推論)
        # --- [!!! 錯誤修正 !!!] ---
        # 舊的 beam search (num_beams=3) 在處理繁體中文時可能導致亂碼。
        # 我們改用更直接、更保守的 greedy search (num_beams=1)，並增加 token 儲備。
        generated_ids = model_obj.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"].to(torch.float16), # 確保圖片資料是 float16
            max_new_tokens=4096, # [修正] 增加到 4096 以處理超高密度文字
            num_beams=1,         # [修正] 改用 greedy search (num_beams=1)
            do_sample=False,     # [修正] 確保關閉採樣
            early_stopping=False # [修正] 關閉 early stopping，讓它完整生成
        )
        # --- [修正結束] ---

        # 3. 解碼 token
        generated_text = processor_obj.batch_decode(generated_ids, skip_special_tokens=False)[0]

        # 4. [關鍵] 後處理：使用處理器解析模型輸出的 token，轉換為易讀的格式
        result = processor_obj.post_process_generation(
            generated_text, 
            task=task_prompt, 
            image_size=image_pil.size
        )

        # 5. 提取結果
        if task_prompt == "<OCR>":
            # 返回 OCR 辨識出的完整文字
            # 格式: {'<OCR>': '辨識出的文字...'}
            return result.get('<OCR>', "無法解析結果。")
        
        elif task_prompt == "<OCR_WITH_BOX>":
            # 返回帶有邊界框的 OCR (我們這裡只提取文字，並用換行符號隔開)
            # 格式: {'<OCR_WITH_BOX>': {'quad_boxes': [...], 'labels': [...]}}
            labels = result.get('<OCR_WITH_BOX>', {}).get('labels', [])
            if not labels:
                return "未偵測到任何文字。"
            return "\n".join(labels) # 將每一行文字用換行符號組合

    except Exception as e:
        print(f"[推論失敗] 錯誤: {e}")
        return f"[推論時發生錯誤]: {e}"
    
    return "[錯誤] 未知的任務提示。"


# --- 4. [Gradio 主函式] (與之前類似，但現在使用 PIL Image) ---
def process_file(uploaded_file, task_prompt):
    if uploaded_file is None:
        return "[錯誤] 沒有上傳檔案。"

    start_time = time.time()
    
    # 複製檔案到暫存區 (與之前相同)
    original_filename = Path(uploaded_file.name).name
    processing_path = web_temp_dir / original_filename
    shutil.copy(uploaded_file.name, processing_path)

    print(f"收到檔案: {processing_path}")
    image_list_pil = [] # 我們現在儲存 PIL Image 物件，而不是路徑

    try:
        if processing_path.suffix.lower() == ".pdf":
            print("偵測到 PDF，正在轉換...")
            if not PDF_SUPPORT_ENABLED:
                return "[PDF 轉換錯誤]: Poppler 未正確安裝，無法處理 PDF。"
            
            # [關鍵修改] convert_from_path 直接返回 PIL Image 列表
            # [!!! 錯誤修正 !!!] 確保所有頁面都轉換為 RGB
            images_from_pdf = convert_from_path(str(processing_path), dpi=200)
            for img in images_from_pdf:
                image_list_pil.append(img.convert("RGB"))
            # [修正結束]
            print(f"PDF 轉換完成，共 {len(image_list_pil)} 頁。")
            
        elif processing_path.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]:
            print("偵測到單張圖片。")
            # [關鍵修改] 直接開啟為 PIL Image
            # [!!! 錯誤修正 !!!] 確保圖片轉換為 RGB，以處理 4-channel PNG 或 1-channel 灰階
            image_list_pil.append(Image.open(processing_path).convert("RGB"))
            # [修正結束]
            
        else:
            return f"[錯誤] 不支援的檔案格式: {processing_path.suffix}"

        if not image_list_pil:
            return "[錯誤] 沒有任何圖片可供處理。"

        print(f"開始執行 OCR 推論，使用任務: {task_prompt}")
        
        all_markdown_results = []
        # 迴圈處理每一張 PIL Image
        for i, pil_image in enumerate(image_list_pil):
            page_num = i + 1
            print(f"--- 正在處理頁面 {page_num} / {len(image_list_pil)} ---")
            
            # [關鍵修改] 呼叫 Florence-2 的核心函式
            # (model 和 processor 是從全域變數傳入)
            page_text = run_florence_ocr(model, processor, pil_image, task_prompt)
            
            # 增加頁碼標題，方便閱讀
            all_markdown_results.append(f"## 頁面 {page_num}\n\n{page_text}")
            
            # 處理完畢，關閉圖片檔案
            pil_image.close()

        # 清理上傳的暫存檔案
        os.remove(processing_path)
            
        end_time = time.time()
        print(f"總共耗時: {end_time - start_time:.2f} 秒")
        
        # 返回所有頁面的 Markdown 總和
        return "\n\n---\n\n".join(all_markdown_results)

    except Exception as e:
        # 清理，以防出錯
        if 'image_list_pil' in locals():
            for img in image_list_pil:
                img.close()
        if os.path.exists(processing_path):
            os.remove(processing_path)
            
        print(f"[嚴重錯誤] {e}")
        return f"[處理檔案時發生嚴重錯誤]: {e}"


# --- 5. [啟動 Gradio 介面] (使用下拉選單) ---
print("正在建立 Gradio 介面...")

# 定義 Florence-2 支援的 OCR 任務
# <OCR>: 快速辨識，將所有文字視為一個區塊
# <OCR_WITH_BOX>: 逐行辨識，更精確，但可能較慢
supported_tasks = ["<OCR>", "<OCR_WITH_BOX>"]

iface = gr.Interface(
    # [關鍵修改] fn 捕捉全域的 model 和 processor
    fn=process_file, 

    inputs=[
        gr.File(label="上傳 PDF 或圖片檔案 (png, jpg, webp)"),
        # [關鍵修改] 改用下拉選單，防止使用者輸入無效 Prompt
        gr.Dropdown(
            label="選擇辨識任務 (Prompt)",
            choices=supported_tasks,
            value="<OCR>" # 預設使用標準 OCR
        )
    ],
    outputs=gr.Markdown(label="辨識結果 (Markdown)"),
    title="🚀 Florence-2 OCR 網頁應用 (GTX 1660 優化版)",
    description="上傳您的文件 (PDF/PNG/JPG)，選擇一個任務，模型將在您的 GPU 上本地運行。",
    allow_flagging="never"
)

# 啟動 App！
print("🚀 Web App 啟動中...")
print("請點擊下方的本地 URL (通常是 http://127.0.0.1:7860) 在瀏覽器中開啟")
iface.launch(share=False, debug=False) # 設置 debug=False 以獲得更乾淨的日誌