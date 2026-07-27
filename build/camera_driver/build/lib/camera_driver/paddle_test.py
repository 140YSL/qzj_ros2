#!/usr/bin/env python3
"""测试 PaddleOCR 经典接口 ocr.ocr(det=False) 是否可用"""

import os
os.environ['FLAGS_enable_pir_api'] = '0'

import sys
import numpy as np
import cv2

print("=" * 50)
print("Step 1: 初始化 PaddleOCR...")
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    lang='en',
    enable_mkldnn=False,
)
print("  初始化完成")

# ========== 生成测试图：单个数字 1（模拟你的低分辨率场景） ==========
print("=" * 50)
print("Step 2: 生成测试图...")
img = np.full((120, 100, 3), 128, dtype=np.uint8)  # 灰色背景
cv2.putText(img, "1", (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 5)  # 黑色数字1
test_path = "/tmp/paddle_test_detfalse_1.png"
cv2.imwrite(test_path, img)
print(f"  测试图已保存: {test_path}")

# ========== 测试 1: predict()（你当前用的接口） ==========
print("=" * 50)
print("Step 3: 测试 predict()...")
try:
    result_predict = ocr.predict(test_path)
    print(f"  predict() 返回类型: {type(result_predict)}")
    print(f"  predict() 返回: {result_predict}")
except Exception as e:
    print(f"  predict() 失败: {e}")

# ========== 测试 2: ocr.ocr(det=False)（经典接口） ==========
print("=" * 50)
print("Step 4: 测试 ocr.ocr(det=False)...")

try:
    # det=False 表示跳过检测，直接对整图做识别
    result_detfalse = ocr.ocr(img, det=False, rec=True, cls=False)
    print(f"  ocr(det=False) 返回类型: {type(result_detfalse)}")
    print(f"  ocr(det=False) 返回内容:\n{result_detfalse}")
    
    # 尝试解析
    if result_detfalse:
        print("\n  解析结果:")
        for line in result_detfalse:
            if line is None:
                continue
            print(f"    line 类型: {type(line)}")
            for item in line:
                print(f"      item 类型: {type(item)} | 内容: {item}")
                # 常见格式: ('1', 0.95)
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    text = str(item[0]).strip()
                    conf = float(item[1])
                    print(f"      --> 识别到: '{text}' 置信度: {conf:.4f}")
    else:
        print("  返回为空，未识别到文字")

except AttributeError as e:
    print(f"  [错误] ocr.ocr() 方法不存在: {e}")
    print("  说明当前 PaddleOCR 版本只支持 predict()，不支持经典 ocr() 接口")
except Exception as e:
    print(f"  [错误] ocr(det=False) 调用失败: {type(e).__name__}: {e}")

# ========== 测试 3: ocr.ocr(det=True)（完整流程，对比用） ==========
print("=" * 50)
print("Step 5: 测试 ocr.ocr(det=True)（检测+识别）...")
try:
    result_full = ocr.ocr(img, det=True, rec=True, cls=False)
    print(f"  ocr(det=True) 返回类型: {type(result_full)}")
    print(f"  ocr(det=True) 返回内容:\n{result_full}")
except Exception as e:
    print(f"  ocr(det=True) 失败: {type(e).__name__}: {e}")

print("=" * 50)
print("测试结束。如果 Step 4 有识别结果，说明 det=False 可用；")
print("如果 Step 4 报 AttributeError，说明当前版本不支持经典 ocr() 接口。")