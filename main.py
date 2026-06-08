#!/usr/bin/env python3
"""
无人机视觉定位与导航系统
"""

import cv2
import numpy as np
import argparse
from pathlib import Path

from map_preprocessor import SatelliteMapPreprocessor
from visual_localizer import VisualLocalizer
from path_planner import PathPlanner


def generate_test_map(output_dir="data/test_map", size=500):
    """
    生成一张测试用的卫星地图（简单场景
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    map_img = np.ones((size, size, 3), dtype=np.uint8) * 200

    # 添加道路
    cv2.rectangle(map_img, (0, size//2 - 20), (size, size//2 + 20), (150, 150, 150), -1)
    cv2.rectangle(map_img, (size//2 - 20, 0), (size//2 + 20, size), (150, 150, 150), -1)

    # 添加建筑物（障碍物）
    cv2.rectangle(map_img, (100, 100), (100 + 80, 100 + 60), (80, 80, 80), -1)
    cv2.rectangle(map_img, (300, 200), (300 + 100, 200 + 80), (80, 80, 80), -1)
    cv2.rectangle(map_img, (size - 150, size - 150), (size - 150 + 120, size - 150 + 90), (80, 80, 80), -1)

    # 添加一些特征点（圆和线
    for i in range(50):
        x = np.random.randint(0, size)
        y = np.random.randint(0, size)
        r = np.random.randint(3, 10)
        color = (np.random.randint(50, 255),
                 np.random.randint(50, 255),
                 np.random.randint(50, 255))
        cv2.circle(map_img, (x, y), r, color, -1)

    cv2.imwrite(str(output_dir / "map.png"), map_img)
    return str(output_dir / "map.png"), size


def preprocess_map(map_path, output_dir="data/processed_map", gsd=0.5):
    """预处理卫星地图"""
    print("正在预处理卫星地图...")
    preprocessor = SatelliteMapPreprocessor(gsd=gsd)
    preprocessor.load_map(map_path)
    preprocessor.extract_features(method="orb", max_features=3000)
    preprocessor.create_grid_map(obstacle_threshold=180)
    preprocessor.save(output_dir)
    print(f"预处理完成，保存到: {output_dir}")
    return preprocessor


def generate_test_query(processed_map_dir, query_idx=0):
    """
    从预处理地图中截取一个区域作为测试查询图像
    """
    preprocessor = SatelliteMapPreprocessor().load_saved_map(processed_map_dir)
    h, w = preprocessor.map_image.shape[:2]
    crop_size = 150

    # 随机选一个区域截取
    x = np.random.randint(crop_size, w - crop_size)
    y = np.random.randint(crop_size, h - crop_size)

    query_img = preprocessor.map_image[y:y+crop_size, x:x+crop_size].copy()

    return query_img, (x + crop_size//2, y + crop_size//2)


def main():
    parser = argparse.ArgumentParser(description="无人机视觉定位导航系统")
    parser.add_argument("--mode", choices=["preprocess", "test"], default="test")
    parser.add_argument("--map", default="data/test_map/map.png")
    parser.add_argument("--processed_map_dir", default="data/processed_map")
    parser.add_argument("--gsd", type=float, default=0.5)

    args = parser.parse_args()

    # 生成测试数据
    test_map_path, _ = generate_test_map()
    preprocessor = preprocess_map(test_map_path, args.processed_map_dir, args.gsd)

    print("\n=== 测试定位 ===")
    query_img, true_pos = generate_test_query(args.processed_map_dir)

    localizer = VisualLocalizer(preprocessor)
    success, map_pos, geo_pos, H = localizer.localize(query_img)

    if success:
        print(f"定位成功！")
        print(f"  真实位置（地图像素: {true_pos}")
        print(f"  估计位置（地图像素: {map_pos}")
        print(f"  地理坐标（米: {geo_pos}")
        error = np.sqrt((true_pos[0] - map_pos[0])**2 + (true_pos[1] - map_pos[1])**2)
        error_m = error * args.gsd
        print(f"  定位误差: {error_m:.2f} 米")

        # 可视化
        vis = localizer.visualize_matches(query_img, localizer.match_features(localizer.extract_features(query_img)[1]))
        cv2.imwrite("data/matches.png", vis)
        print("  匹配结果保存到 data/matches.png")
    else:
        print("定位失败！")

    print("\n=== 测试路径规划 ===")
    planner = PathPlanner(preprocessor.grid_map, preprocessor.gsd)
    start = (50, 50)
    goal = (200, 200)
    path = planner.plan(start, goal)
    if path:
        print("路径规划成功！")
        print(f"  起点: {start} 米")
        print(f"  终点: {goal} 米")
        print(f"  路径点数量: {len(path)}")

        # 可视化
        vis = planner.visualize_path(path)
        cv2.imwrite("data/path.png", vis)
        print("  路径图保存到 data/path.png")
    else:
        print("路径规划失败！")

    print("\n=== 完成！")


if __name__ == "__main__":
    main()

