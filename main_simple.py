#!/usr/bin/env python3
"""
简化版演示 - 功能验证
"""

import cv2
import numpy as np
from pathlib import Path

from map_preprocessor import SatelliteMapPreprocessor
from visual_localizer import VisualLocalizer
from path_planner import PathPlanner


def main():
    print("=== 生成测试地图 ===")
    size = 400
    map_img = np.ones((size, size, 3), dtype=np.uint8) * 220

    # 绘制道路网络
    cv2.rectangle(map_img, (0, size//2 - 25), (size, size//2 + 25), (180, 180, 180), -1)
    cv2.rectangle(map_img, (size//2 - 25, 0), (size//2 + 25, size), (180, 180, 180), -1)

    # 绘制特征地标（圆形)
    centers = []
    for i in range(8):
        x = (i + 1) * 45
        y = size // 2
        centers.append((x, y))
        cv2.circle(map_img, (x, y), 12, (200, 80, 80), -1)

    for i in range(8):
        x = size // 2
        y = (i + 1) * 45
        centers.append((x, y))
        cv2.circle(map_img, (x, y), 12, (80, 200, 80), -1)

    # 保存
    Path("data").mkdir(exist_ok=True)
    cv2.imwrite("data/simple_map.png", map_img)
    print("  测试地图保存到 data/simple_map.png")

    print("\n=== 预处理地图 ===")
    preprocessor = SatelliteMapPreprocessor(gsd=1.0)
    preprocessor.load_map("data/simple_map.png")
    preprocessor.extract_features(method="orb", max_features=500)
    preprocessor.create_grid_map(obstacle_threshold=200)
    print("  完成！")
    print(f"  特征点数量: {len(preprocessor.map_features)}")

    print("\n=== 测试 1: 定位 ===")
    # 从地图中间截取一块
    crop_x = size // 2 - 75
    crop_y = size // 2 - 75
    query_img = map_img[crop_y:crop_y+150, crop_x:crop_x+150].copy()
    true_center = (crop_x + 75, crop_y + 75)
    print(f"  真实位置: {true_center}")

    # 定位
    localizer = VisualLocalizer(preprocessor)
    query_kp, query_des = localizer.extract_features(query_img)
    matches = localizer.match_features(query_des)
    success, H, mask, q_pts, m_pts = localizer.estimate_pose(query_kp, matches, min_matches=4)

    if success and H is not None:
        query_center = (query_img.shape[1]//2, query_img.shape[0]//2)
        est_pos = localizer.get_position_from_homography(H, query_center)
        error = np.sqrt((true_center[0] - est_pos[0])**2 + (true_center[1] - est_pos[1])**2)
        print(f"  估计位置: {est_pos}")
        print(f"  定位误差: {error:.1f} 像素 = {error*preprocessor.gsd:.1f} 米")

        # 可视化匹配
        vis = localizer.visualize_matches(query_img, matches, mask)
        cv2.imwrite("data/localization_result.png", vis)
        print("  匹配结果保存到 data/localization_result.png")

    else:
        print("  定位失败")

    print("\n=== 测试 2: 路径规划 ===")
    # 使用简单的全通行地图
    simple_grid = np.zeros((size, size), dtype=np.uint8)
    planner = PathPlanner(simple_grid, preprocessor.gsd)

    start = (50, 50)
    goal = (350, 350)

    path = planner.plan(start, goal)

    if path:
        print("  路径规划成功！")
        print(f"  路径点数量: {len(path)}")

        # 绘制路径
        vis = map_img.copy()
        for px, py in path:
            cv2.circle(vis, (int(px / preprocessor.gsd), int(py / preprocessor.gsd)), 4, (0, 0, 255), -1)

        for i in range(len(path) - 1):
            p1 = (int(path[i][0] / preprocessor.gsd), int(path[i][1] / preprocessor.gsd))
            p2 = (int(path[i + 1][0] / preprocessor.gsd), int(path[i + 1][1] / preprocessor.gsd))
            cv2.line(vis, p1, p2, (0, 255, 0), 2)

        cv2.circle(vis, (int(start[0] / preprocessor.gsd), int(start[1] / preprocessor.gsd)), 8, (0, 255, 0), -1)
        cv2.circle(vis, (int(goal[0] / preprocessor.gsd), int(goal[1] / preprocessor.gsd)), 8, (0, 0, 255), -1)

        cv2.imwrite("data/path_result.png", vis)
        print("  路径图保存到 data/path_result.png")
    else:
        print("  路径规划失败！")

    print("\n=== 所有测试完成！ ===")


if __name__ == "__main__":
    main()

