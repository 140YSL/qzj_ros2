#!/usr/bin/env python3
"""PaddleOCR 3.7.0 测试脚本 —— 绕过 PaddlePaddle 3.3.1 OneDNN PIR Bug"""

import os
# 必须在任何 paddle 相关导入之前设置！
os.environ['FLAGS_enable_pir_api'] = '0'

import sys
import numpy as np
import cv2

# ========== 1. 测试 PaddlePaddle 核心 ==========
print("=" * 50)
print("Step 1: 测试 PaddlePaddle 核心...")
import paddle
print(f"  Paddle 版本: {paddle.__version__}")

# ========== 2. 测试 PaddleOCR ==========
print("=" * 50)
print("Step 2: 测试 PaddleOCR 3.7.0...")

from paddleocr import PaddleOCR

# 生成测试图
img = np.zeros((100, 400, 3), dtype=np.uint8)
cv2.putText(img, "12345", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4)
test_path = "/tmp/paddle_test_12345.png"
cv2.imwrite(test_path, img)
print(f"  测试图已生成: {test_path}")

# 初始化：禁用 OneDNN 和 PIR
ocr = PaddleOCR(
    lang='en',
    enable_mkldnn=False,
)

# 识别
print("  正在识别...")
result = ocr.predict(test_path)

print("  识别结果:")
found = False

if result:
    # PaddleOCR 3.7.0 predict() 返回的是字典（或包含字典的列表）
    data = result[0] if isinstance(result, list) else result
    
    if isinstance(data, dict):
        # 直接从顶层字段提取（3.7.0 格式）
        texts = data.get('rec_texts', [])
        scores = data.get('rec_scores', [])
        boxes = data.get('rec_boxes', [])
        
        # 统一转为列表处理（兼容 list / numpy array / 标量）
        if not isinstance(texts, list):
            texts = [texts]
        if not isinstance(scores, list):
            scores = scores.tolist() if hasattr(scores, 'tolist') else [scores]
        if hasattr(boxes, 'tolist'):
            boxes = boxes.tolist()
        elif not isinstance(boxes, list):
            boxes = [boxes]
        
        for i, (text, score) in enumerate(zip(texts, scores)):
            print(f"    文字: '{text}'  置信度: {float(score):.4f}")
            if i < len(boxes):
                print(f"    位置框: {boxes[i]}")
            found = True
            
    # 兼容旧版列表格式（如果未来遇到）
    elif isinstance(data, list):
        for line in data:
            if len(line) == 2:
                box, (text, score) = line
                print(f"    文字: '{text}'  置信度: {score:.4f}")
                found = True

if not found:
    print("    未识别到文字")

print("=" * 50)
print("如果看到 '12345' 的识别结果，说明环境已可用！")