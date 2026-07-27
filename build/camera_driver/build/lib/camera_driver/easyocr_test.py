#!/usr/bin/env python3
"""极简 EasyOCR 环境测试脚本"""

import sys
import numpy as np
import cv2

# ========== 1. 检查 PyTorch ==========
print("=" * 50)
print("Step 1: 检查 PyTorch...")
import torch
print(f"  PyTorch 版本: {torch.__version__}")
print(f"  CUDA 可用: {torch.cuda.is_available()}")

# ========== 2. 检查 EasyOCR ==========
print("=" * 50)
print("Step 2: 检查 EasyOCR...")
import easyocr
print(f"  EasyOCR 版本: {easyocr.__version__}")

# ========== 3. 生成测试图并识别 ==========
print("=" * 50)
print("Step 3: 生成测试图并识别...")

# 黑底白字，生成 "12345"
img = np.zeros((100, 400, 3), dtype=np.uint8)
cv2.putText(img, "12345", (50, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4)
test_path = "/tmp/easyocr_test_12345.png"
cv2.imwrite(test_path, img)
print(f"  测试图已生成: {test_path}")


def test_readtext_interface(reader, image_path):
    print("  测试 readtext() 接口...")
    result = reader.readtext(image_path)

    print("  readtext() 识别结果:")
    if result:
        for r in result:
            text, conf = r[1], r[2]
            print(f"    文字: '{text}'  置信度: {conf:.4f}")
    else:
        print("    未识别到文字")


def test_recognize_interface(reader, image_bgr):
    print("  测试 recognize() 接口...")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    result = reader.recognize(
        gray,
        horizontal_list=[[0, width, 0, height]],
        free_list=[],
        allowlist="12345",
        detail=1,
        reformat=False,
    )

    print("  recognize() 识别结果:")
    if result:
        for r in result:
            text, conf = r[1], r[2]
            print(f"    文字: '{text}'  置信度: {float(conf):.4f}")
    else:
        print("    未识别到文字")

# 初始化 Reader（英文数字，首次会自动下载模型到 ~/.EasyOCR/）
print("  正在加载模型（首次会自动下载，请等待）...")
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

test_readtext_interface(reader, test_path)
print("-" * 50)
test_recognize_interface(reader, img)

print("=" * 50)
print("如果两个接口都能看到 '12345' 的识别结果，说明 EasyOCR 环境正常！")
