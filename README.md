# 无人机视觉定位与导航系统

基于卫星地图的视觉定位和路径规划系统。

## 核心模块

### 1. 卫星地图预处理 (`map_preprocessor.py`)
- 加载卫星地图
- 提取特征点（ORB/SIFT/AKAZE）
- 生成路径规划用的栅格地图
- 保存/加载预处理数据

### 2. 视觉定位 (`visual_localizer.py`)
- 从无人机图像中提取特征
- 与卫星地图特征匹配
- 用 Homography 估计位置
- 计算地理坐标

### 3. 路径规划 (`path_planner.py`)
- 基于 A* 算法的路径规划
- 路径平滑
- 可视化路径

## 使用方法

### 安装依赖
```bash
pip install -r requirements.txt
```

### 运行测试
```bash
python main.py
```

这个命令会：
1. 生成测试用卫星地图
2. 预处理地图（提取特征、生成栅格）
3. 测试定位（截取地图区域查询）
4. 测试路径规划
5. 保存可视化结果到 `data/` 目录

### 使用你自己的卫星地图

#### 预处理地图
```python
from map_preprocessor import SatelliteMapPreprocessor

preprocessor = SatelliteMapPreprocessor(gsd=0.5)  # 0.5 米/像素
preprocessor.load_map("your_map.png")
preprocessor.extract_features(method="orb")
preprocessor.create_grid_map()
preprocessor.save("data/my_processed_map")
```

#### 定位
```python
from map_preprocessor import SatelliteMapPreprocessor
from visual_localizer import VisualLocalizer

preprocessor = SatelliteMapPreprocessor().load_saved_map("data/my_processed_map")
localizer = VisualLocalizer(preprocessor)

# 加载无人机图像
query_img = cv2.imread("drone_photo.jpg")
success, map_pos, geo_pos, H = localizer.localize(query_img)

if success:
    print(f"位置: {geo_pos} 米")
```

#### 路径规划
```python
from path_planner import PathPlanner

planner = PathPlanner(preprocessor.grid_map, preprocessor.gsd)
start = (100, 200)  # 米
goal = (500, 800)   # 米
path = planner.plan(start, goal)

# 可视化
vis = planner.visualize_path(path)
cv2.imwrite("path_result.png", vis)
```

## 系统流程

1. **离线预处理阶段（只做一次）**
   - 加载卫星地图
   - 提取特征点和描述子
   - 二值化生成栅格地图
   - 保存结果

2. **在线运行阶段**
   - GPS 粗定位确定大致区域
   - 无人机拍照 → 特征提取
   - 与卫星地图匹配 → Homography 计算位置
   - A* 规划路径 → 无人机导航

## 与 SLAM 的区别

| 特性 | 视觉 SLAM | 本系统 |
|-----|-----------|-------|
| 地图来源 | 边飞边建 | 卫星地图 |
| 适用场景 | 未知环境 | 已知环境 |
| 精度 | 较高（全局优化） | 取决于卫星地图 |
| 计算量 | 大 | 较小 |

