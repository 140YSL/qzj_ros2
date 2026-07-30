#!/usr/bin/env python3
"""
roi_viewer.py
可视化验证当前 ROI 配置
用法: python3 roi_viewer.py <图像路径> <配置文件路径>
"""
import sys
import json
import cv2
import numpy as np


def main():
    if len(sys.argv) < 3:
        print("用法: python3 roi_viewer.py <图像路径> <配置文件路径>")
        sys.exit(1)

    img_path = sys.argv[1]
    config_path = sys.argv[2]

    img = cv2.imread(img_path)
    if img is None:
        print(f"无法读取图像: {img_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rois = data.get("rois", [])
    colors = [(0,255,0), (255,0,0), (0,0,255), (0,255,255), (255,0,255)]

    vis = img.copy()
    for i, roi in enumerate(rois):
        color = colors[i % len(colors)]
        pts = np.array(roi, dtype=np.int32)

        # 绘制四边形
        cv2.polylines(vis, [pts], True, color, 2)

        # 填充半透明
        overlay = vis.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.2, vis, 0.8, 0, vis)

        # 角点编号
        for j, (x, y) in enumerate(roi):
            cv2.circle(vis, (x, y), 5, (255, 255, 255), -1)
            cv2.circle(vis, (x, y), 3, color, -1)
            cv2.putText(vis, str(j+1), (x+8, y-8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 中心标签
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        label = f"ROI {i+1}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(vis, (cx-tw//2-5, cy-th//2-5), (cx+tw//2+5, cy+th//2+5), (0,0,0), -1)
        cv2.putText(vis, label, (cx-tw//2, cy+th//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

    # 保存预览图
    preview_path = config_path.replace(".json", "_preview.png")
    cv2.imwrite(preview_path, vis)
    print(f"预览图已保存: {preview_path}")

    cv2.imshow("ROI Preview", vis)
    print("按任意键关闭窗口")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
