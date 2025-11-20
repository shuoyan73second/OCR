import gradio as gr
import time

# 方法1: 使用進度條 (Progress)
def process_with_progress(text, progress=gr.Progress()):
    """使用 Gradio Progress 組件顯示加載進度"""
    progress(0, desc="開始處理...")
    time.sleep(1)
    
    progress(0.3, desc="處理中...")
    time.sleep(1)
    
    progress(0.6, desc="快完成了...")
    time.sleep(1)
    
    progress(1.0, desc="完成!")
    return f"處理完成: {text}"

# 方法2: 使用狀態和自動 loading
def slow_process(text):
    """模擬耗時操作，Gradio 會自動顯示 loading 動畫"""
    time.sleep(3)  # 模擬耗時操作
    return f"處理結果: {text.upper()}"

# 方法3: 使用迭代器實現流式輸出
def streaming_process(text):
    """使用生成器實現流式輸出效果"""
    words = text.split()
    result = ""
    for word in words:
        result += word + " "
        time.sleep(0.5)
        yield result.strip()

# 方法4: 多步驟處理
def multi_step_process(number):
    """多步驟處理，顯示中間狀態"""
    yield "步驟 1: 初始化..."
    time.sleep(1)
    
    yield "步驟 2: 計算平方..."
    time.sleep(1)
    squared = number ** 2
    
    yield "步驟 3: 計算立方..."
    time.sleep(1)
    cubed = number ** 3
    
    yield f"完成!\n平方: {squared}\n立方: {cubed}"

# 創建 Gradio 界面
with gr.Blocks(title="Gradio Loading 功能示例") as demo:
    gr.Markdown("# Gradio Loading 功能示例")
    gr.Markdown("展示多種實現 loading 效果的方法")
    
    # Tab 1: 進度條
    with gr.Tab("進度條 Loading"):
        gr.Markdown("### 使用 gr.Progress() 顯示詳細進度")
        with gr.Row():
            input1 = gr.Textbox(label="輸入文字", value="測試文字")
            output1 = gr.Textbox(label="輸出結果")
        btn1 = gr.Button("開始處理 (帶進度條)", variant="primary")
        btn1.click(process_with_progress, inputs=input1, outputs=output1)
    
    # Tab 2: 自動 Loading
    with gr.Tab("自動 Loading"):
        gr.Markdown("### Gradio 會自動顯示 loading 動畫")
        with gr.Row():
            input2 = gr.Textbox(label="輸入文字", value="hello world")
            output2 = gr.Textbox(label="輸出結果")
        btn2 = gr.Button("開始處理 (自動 loading)", variant="primary")
        btn2.click(slow_process, inputs=input2, outputs=output2)
    
    # Tab 3: 流式輸出
    with gr.Tab("流式輸出"):
        gr.Markdown("### 使用生成器實現流式輸出")
        with gr.Row():
            input3 = gr.Textbox(label="輸入文字", value="這 是 一 個 流式 輸出 示例")
            output3 = gr.Textbox(label="輸出結果")
        btn3 = gr.Button("開始流式處理", variant="primary")
        btn3.click(streaming_process, inputs=input3, outputs=output3)
    
    # Tab 4: 多步驟處理
    with gr.Tab("多步驟處理"):
        gr.Markdown("### 顯示處理過程中的各個步驟")
        with gr.Row():
            input4 = gr.Number(label="輸入數字", value=5)
            output4 = gr.Textbox(label="處理狀態", lines=5)
        btn4 = gr.Button("開始多步驟處理", variant="primary")
        btn4.click(multi_step_process, inputs=input4, outputs=output4)
    
    # Tab 5: 組合示例 - 實際應用場景
    with gr.Tab("實際應用示例"):
        gr.Markdown("### 模擬文件處理場景")
        
        def process_file(file_content, progress=gr.Progress()):
            steps = [
                "正在讀取文件...",
                "正在分析內容...",
                "正在提取關鍵信息...",
                "正在生成報告...",
                "處理完成!"
            ]
            
            for i, step in enumerate(steps):
                progress((i + 1) / len(steps), desc=step)
                time.sleep(1)
            
            # 模擬處理結果
            word_count = len(file_content.split())
            char_count = len(file_content)
            
            return f"""
處理報告
========
字數統計: {word_count} 個詞
字符統計: {char_count} 個字符
處理時間: {len(steps)} 秒
狀態: ✅ 成功
"""
        
        with gr.Row():
            input5 = gr.Textbox(
                label="文件內容", 
                lines=5, 
                value="這是一個示例文本，用於演示 Gradio 的 loading 功能。"
            )
            output5 = gr.Textbox(label="處理報告", lines=10)
        btn5 = gr.Button("處理文件", variant="primary")
        btn5.click(process_file, inputs=input5, outputs=output5)

# 啟動應用
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
