import cv2
import numpy as np
import pickle
from pathlib import Path


class SatelliteMapPreprocessor:
    def __init__(self, gsd=0.5):
        """
        卫星地图预处理
        gsd: 地面采样距离，米/像素
        """
        self.gsd = gsd
        self.map_image = None
        self.map_features = None
        self.map_descriptors = None
        self.map_kp_coords = None
        self.grid_map = None

    def load_map(self, image_path):
        """加载卫星地图"""
        self.map_image = cv2.imread(str(image_path))
        if self.map_image is None:
            raise FileNotFoundError(f"无法加载地图: {image_path}")
        return self

    def extract_features(self, method="orb", max_features=5000):
        """提取特征点和描述子"""
        if method == "orb":
            detector = cv2.ORB_create(nfeatures=max_features)
        elif method == "sift":
            detector = cv2.SIFT_create(nfeatures=max_features)
        elif method == "akaze":
            detector = cv2.AKAZE_create()
        else:
            raise ValueError(f"不支持的特征提取方法: {method}")

        gray = cv2.cvtColor(self.map_image, cv2.COLOR_BGR2GRAY)
        kp, des = detector.detectAndCompute(gray, None)

        self.map_features = kp
        self.map_descriptors = des
        self.map_kp_coords = np.array([(k.pt[0], k.pt[1]) for k in kp])

        return self

    def create_grid_map(self, obstacle_threshold=127):
        """
        生成栅格地图（二值化）
        obstacle_threshold: 阈值，低于该值认为是障碍物
        """
        gray = cv2.cvtColor(self.map_image, cv2.COLOR_BGR2GRAY)
        _, self.grid_map = cv2.threshold(gray, obstacle_threshold, 255, cv2.THRESH_BINARY_INV)
        return self

    def pixel_to_geo(self, pixel_x, pixel_y):
        """像素坐标转地理坐标（简化版）"""
        return (pixel_x * self.gsd, pixel_y * self.gsd)

    def geo_to_pixel(self, geo_x, geo_y):
        """地理坐标转像素坐标（简化版）"""
        return (int(geo_x / self.gsd), int(geo_y / self.gsd))

    def save(self, output_dir):
        """保存预处理后的地图数据"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        cv2.imwrite(str(output_dir / "map.png"), self.map_image)
        if self.grid_map is not None:
            cv2.imwrite(str(output_dir / "grid_map.png"), self.grid_map)

        data = {
            "gsd": self.gsd,
            "map_shape": self.map_image.shape,
            "features": [(k.pt, k.size, k.angle, k.response, k.octave, k.class_id) for k in self.map_features],
            "descriptors": self.map_descriptors,
            "kp_coords": self.map_kp_coords
        }

        with open(output_dir / "map_data.pkl", "wb") as f:
            pickle.dump(data, f)

        return self

    def load_saved_map(self, input_dir):
        """加载已预处理的地图"""
        input_dir = Path(input_dir)
        self.map_image = cv2.imread(str(input_dir / "map.png"))

        grid_path = input_dir / "grid_map.png"
        if grid_path.exists():
            self.grid_map = cv2.imread(str(grid_path), 0)

        with open(input_dir / "map_data.pkl", "rb") as f:
            data = pickle.load(f)

        self.gsd = data["gsd"]
        self.map_descriptors = data["descriptors"]
        self.map_kp_coords = data["kp_coords"]

        # 重建 KeyPoint 对象
        self.map_features = []
        for pt, size, angle, resp, octave, cid in data["features"]:
            kp = cv2.KeyPoint(x=pt[0], y=pt[1], size=size, angle=angle,
                             response=resp, octave=octave, class_id=cid)
            self.map_features.append(kp)

        return self

