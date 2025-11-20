"""
OCR 問題診斷腳本
執行此腳本來檢查為什麼 OCR 辨識失敗
"""

import sys
print("=" * 80)
print("🔍 OCR 問題診斷開始")
print("=" * 80)
print()

# 檢查 1: Python 版本
print("1️⃣ 檢查 Python 版本...")
print(f"   Python 版本：{sys.version}")
print()

# 檢查 2: 必要套件
print("2️⃣ 檢查必要套件...")
packages_to_check = [
    'torch',
    'transformers', 
    'gradio',
    'opencc',
    'pdf2image',
    'PIL'
]

for package in packages_to_check:
    try:
        __import__(package)
        print(f"   ✅ {package} 已安裝")
    except ImportError:
        print(f"   ❌ {package} 未安裝")
print()

# 檢查 3: GPU 可用性
print("3️⃣ 檢查 GPU...")
try:
    import torch
    if torch.cuda.is_available():
        print(f"   ✅ GPU 可用：{torch.cuda.get_device_name(0)}")
        print(f"   ✅ CUDA 版本：{torch.version.cuda}")
    else:
        print("   ⚠️  GPU 不可用，將使用 CPU（速度較慢）")
except Exception as e:
    print(f"   ❌ 檢查失敗：{e}")
print()

# 檢查 4: 測試簡單的 OCR
print("4️⃣ 測試載入 OCR 模型...")
try:
    from transformers import AutoTokenizer
    model_name = 'deepseek-ai/DeepSeek-OCR'
    print(f"   正在載入 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print(f"   ✅ Tokenizer 載入成功")
except Exception as e:
    print(f"   ❌ 載入失敗：{e}")
    print(f"   💡 建議：檢查網路連線，模型需要從網路下載")
print()

# 檢查 5: 測試檔案路徑
print("5️⃣ 檢查工作目錄...")
import os
from pathlib import Path
current_dir = Path.cwd()
print(f"   目前目錄：{current_dir}")

# 檢查 gradio_temp 目錄
temp_dir = current_dir / "gradio_temp"
if temp_dir.exists():
    print(f"   ✅ 暫存目錄存在：{temp_dir}")
    files = list(temp_dir.glob("*"))
    print(f"   暫存檔案數量：{len(files)}")
else:
    print(f"   ⚠️  暫存目錄不存在，將會自動建立")
print()

# 檢查 6: 測試簡單的辨識
print("6️⃣ 測試簡單辨識流程...")
print("   請上傳一個測試檔案看看是否能正常辨識")
print("   如果還是失敗，請提供以下資訊：")
print("   - 終端顯示的錯誤訊息")
print("   - 上傳的檔案類型（PDF/圖片）")
print("   - 檔案大小")
print()

print("=" * 80)
print("🔍 診斷完成")
print("=" * 80)
print()

print("💡 常見問題解決：")
print()
print("問題 1: 模型載入失敗")
print("   解決：確認網路連線，首次使用會下載 2-3GB 模型")
print()
print("問題 2: PDF 無法處理")
print("   解決：pip install pdf2image")
print("   Windows 需額外安裝 Poppler")
print()
print("問題 3: 辨識結果為空")
print("   解決：檢查上傳的圖片是否清晰")
print("   建議解析度 >= 200 DPI")
print()
print("問題 4: 程式閃退")
print("   解決：檢查 GPU 記憶體是否足夠")
print("   或使用 CPU 模式")
print()
