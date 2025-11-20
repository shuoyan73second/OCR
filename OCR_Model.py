import torch
import torchvision
import transformers

print(torch.__version__)       # 2.9.0
print(torchvision.__version__) # 0.24.0
print(transformers.__version__) # 4.43.0

from transformers import AutoTokenizer, AutoModel
import torch

model_name = "deepseek-ai/DeepSeek-OCR"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
).eval()

print("✅ DeepSeek-OCR 載入成功（不依賴 vLLM）")

from transformers import AutoTokenizer, AutoModel
from PIL import Image
import torch
from transformers import AutoProcessor
# 載入模型
model_name = "deepseek-ai/DeepSeek-OCR"
# 正確：Processor 知道如何處理圖片和文字
processor = AutoProcessor.from_pretrained("microsoft/trocr-base-handwritten")
# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).eval()

# ✅ 本機圖片
img_path = r"C:\Users\003902\Desktop\OCR_Test_IMG.png"
# img_path = r"C:\Users\003902\Desktop\開發使用python\OCR_Test_IMG.png"
img = Image.open(img_path).convert("RGB")

# ✅ 輸入模型（如果 tokenizer 支援圖像）
# inputs = tokenizer(images=img, return_tensors="pt")
# 這樣 processor 就會正確地使用內部的 ImageProcessor 來處理圖片
inputs = processor(images=img, return_tensors="pt")

# ✅ 推論
with torch.no_grad():
    outputs = model(**inputs)

print(outputs)
# import torch
# from transformers import AutoTokenizer, AutoModel

# # ----------------------------
# # 1️⃣ 環境與版本確認
# # ----------------------------
# print("Torch:", torch.__version__)
# import torchvision, transformers
# print("Torchvision:", torchvision.__version__)
# print("Transformers:", transformers.__version__)

# # ----------------------------
# # 2️⃣ 載入 DeepSeek-OCR 模型
# # ----------------------------
# model_name = "deepseek-ai/DeepSeek-OCR"

# print(f"📦 正在載入模型：{model_name}")
# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# model = AutoModel.from_pretrained(
#     model_name,
#     trust_remote_code=True,
#     torch_dtype=torch.bfloat16
# ).eval()

# print("✅ DeepSeek-OCR 模型載入成功！")

# # ----------------------------
# # 3️⃣ 設定要測試的圖片（本機檔案）
# # ----------------------------
# # ⚠️ 請修改為你自己的圖片路徑
# image_file = r"C:\Users\003902\Desktop\ocr_document_scan02_output.webp"

# # ----------------------------
# # 4️⃣ 設定 OCR 任務的 prompt
# # ----------------------------
# prompt = "<image>\n<|grounding|>Extract all text from the document."

# # ----------------------------
# # 5️⃣ 推論 (OCR)
# # ----------------------------
# print("🧠 開始推論中...")

# with torch.no_grad():
#     res = model.infer(
#         tokenizer,
#         prompt=prompt,
#         image_file=image_file,
#         output_path="./output",    # 輸出目錄，可自行修改
#         base_size=1024,            # 影像基底尺寸
#         image_size=640,            # OCR 處理大小
#         crop_mode=True,            # 是否進行裁切補償
#         save_results=True,         # 是否儲存 OCR 結果
#         test_compress=True         # 壓縮測試圖像（加速用）
#     )

# print("✅ OCR 結果：")
# print(res)
