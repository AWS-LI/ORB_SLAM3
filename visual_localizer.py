import cv2
import numpy as np
from map_preprocessor import SatelliteMapPreprocessor


class VisualLocalizer:
    def __init__(self, map_preprocessor):
        """
        视觉定位模块
        map_preprocessor: 预处理好的卫星地图
        """
        self.map = map_preprocessor
        self.detector = cv2.ORB_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def extract_features(self, query_image):
        """从查询图像中提取特征"""
        gray = cv2.cvtColor(query_image, cv2.COLOR_BGR2GRAY)
        kp, des = self.detector.detectAndCompute(gray, None)
        return kp, des

    def match_features(self, query_des):
        """
        匹配查询特征和地图特征
        """
        matches = self.matcher.match(query_des, self.map.map_descriptors)
        matches = sorted(matches, key=lambda x: x.distance)
        return matches

    def estimate_pose(self, query_kp, matches, min_matches=10):
        """
        估计位姿（用 Homography）
        返回: (success, H, inlier_mask, matched_query_pts, matched_map_pts)
        """
        if len(matches) < min_matches:
            return False, None, None, None, None

        query_pts = []
        map_pts = []

        for m in matches:
            query_pts.append(query_kp[m.queryIdx].pt)
            map_pts.append(self.map.map_kp_coords[m.trainIdx])

        query_pts = np.float32(query_pts).reshape(-1, 1, 2)
        map_pts = np.float32(map_pts).reshape(-1, 1, 2)

        # RANSAC + Homography
        H, mask = cv2.findHomography(query_pts, map_pts, cv2.RANSAC, 5.0)

        inlier_mask = mask.ravel() == 1
        inlier_count = np.sum(inlier_mask)

        if inlier_count < min_matches:
            return False, None, None, None, None

        return True, H, inlier_mask, query_pts[inlier_mask], map_pts[inlier_mask]

    def get_position_from_homography(self, H, query_center):
        """
        从 Homography 计算查询图像中心在地图上的位置
        query_center: (cx, cy) 查询图像中心的像素坐标
        返回: (x, y) 地图上的像素坐标
        """
        pt = np.array([[query_center[0]], [query_center[1]], [1.0]], dtype=np.float32)
        transformed = H @ pt
        transformed = transformed / transformed[2]
        return (float(transformed[0, 0]), float(transformed[1, 0]))

    def localize(self, query_image, gps_prior=None, search_radius=200):
        """
        完整定位流程
        gps_prior: GPS 粗定位 (map_x, map_y)，像素坐标
        search_radius: 搜索半径（像素）
        """
        query_kp, query_des = self.extract_features(query_image)

        if query_des is None or len(query_kp) < 5:
            return False, None, None, None

        matches = self.match_features(query_des)
        success, H, mask, q_pts, m_pts = self.estimate_pose(query_kp, matches)

        if not success:
            return False, None, None, None

        h, w = query_image.shape[:2]
        query_center = (w / 2, h / 2)
        map_pos = self.get_position_from_homography(H, query_center)

        geo_pos = self.map.pixel_to_geo(map_pos[0], map_pos[1])

        return True, map_pos, geo_pos, H

    def visualize_matches(self, query_image, matches, inlier_mask=None):
        """可视化匹配结果"""
        query_kp, _ = self.extract_features(query_image)

        if inlier_mask is not None:
            good_matches = [m for i, m in enumerate(matches) if inlier_mask[i]]
        else:
            good_matches = matches[:50]

        vis = cv2.drawMatches(
            query_image, query_kp,
            self.map.map_image, self.map.map_features,
            good_matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        return vis

