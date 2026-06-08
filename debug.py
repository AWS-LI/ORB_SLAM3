#!/usr/bin/env python3
"""
调试脚本 - 检查数据
"""

import cv2
import numpy as np
from pathlib import Path
from map_preprocessor import SatelliteMapPreprocessor


def check_map_processing():
    print("=== 检查地图预处理 ===")

    # 生成简单测试地图
    size = 300
    map_img = np.ones((size, size, 3), dtype=np.uint8) * 220

    # 绘制简单图形
    for i in range(5, 16):
        cv2.circle(map_img, (i*20, i*20), 8, (100, 100, 200), -1)

    cv2.rectangle(map_img, (0, 0), (100, 100), (50, 50, 50), -1)

    # 临时保存
    Path("debug").mkdir(exist_ok=True)
    cv2.imwrite("debug/test_map.png", map_img)

    # 预处理
    preprocessor = SatelliteMapPreprocessor(gsd=1.0)
    preprocessor.load_map("debug/test_map.png")
    preprocessor.extract_features(method="orb", max_features=500)
    preprocessor.create_grid_map(obstacle_threshold=200)

    # 检查
    print(f"  地图形状: {preprocessor.map_image.shape}")
    print(f"  特征点数量: {len(preprocessor.map_features)}")
    print(f"  描述子形状: {preprocessor.map_descriptors.shape if preprocessor.map_descriptors is not None else None}")
    print(f"  栅格地图形状: {preprocessor.grid_map.shape if preprocessor.grid_map is not None else None}")

    # 可视化特征
    vis = cv2.drawKeypoints(
        preprocessor.map_image, preprocessor.map_features, None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    cv2.imwrite("debug/features.png", vis)

    # 可视化栅格地图
    if preprocessor.grid_map is not None:
        cv2.imwrite("debug/grid_map.png", preprocessor.grid_map)
        print(f"  栅格地图 - 可通行点: {np.sum(preprocessor.grid_map == 0)}")
        print(f"  栅格地图 - 障碍物: {np.sum(preprocessor.grid_map == 255)}")

    print(f"  调试图片已保存到 debug/")

    # 检查测试查询
    query_img = map_img[50:150, 50:150].copy()

    from visual_localizer import VisualLocalizer
    localizer = VisualLocalizer(preprocessor)
    query_kp, query_des = localizer.extract_features(query_img)
    print(f"\n  查询图像特征: {len(query_kp)}")

    matches = localizer.match_features(query_des)
    print(f"  匹配点数量: {len(matches)}")

    if len(matches) > 0:
        vis_matches = localizer.visualize_matches(query_img, matches)
        cv2.imwrite("debug/matches.png", vis_matches)

    return preprocessor


if __name__ == "__main__":
    check_map_processing()

