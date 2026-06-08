import numpy as np
import heapq
from collections import deque


class PathPlanner:
    def __init__(self, grid_map, gsd=0.5):
        """
        路径规划模块
        grid_map: 二值化栅格地图，0=可通行，255=障碍物
        gsd: 地面采样距离
        """
        self.grid_map = grid_map
        self.gsd = gsd
        self.height, self.width = grid_map.shape

    def is_traversable(self, x, y):
        """检查该点是否可通行"""
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        return self.grid_map[int(y), int(x)] == 0

    def get_neighbors(self, node):
        """获取8个方向的邻居"""
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),          (0, 1),
                      (1, -1),  (1, 0), (1, 1)]
        neighbors = []
        x, y = node

        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if self.is_traversable(nx, ny):
                cost = 1.414 if dx != 0 and dy != 0 else 1.0
                neighbors.append(((nx, ny), cost))

        return neighbors

    def heuristic(self, a, b):
        """欧几里得距离"""
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

    def a_star(self, start, goal):
        """
        A* 算法
        start, goal: (x, y) 像素坐标
        """
        start = (int(start[0]), int(start[1]))
        goal = (int(goal[0]), int(goal[1]))

        if not self.is_traversable(start[0], start[1]):
            return None, float('inf')

        if not self.is_traversable(goal[0], goal[1]):
            return None, float('inf')

        open_set = []
        heapq.heappush(open_set, (0, 0, start))

        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            _, current_g, current = heapq.heappop(open_set)

            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                return path, current_g

            for neighbor, cost in self.get_neighbors(current):
                tentative_g = g_score[current] + cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.heuristic(neighbor, goal)
                    f_score[neighbor] = f
                    heapq.heappush(open_set, (f, tentative_g, neighbor))

        return None, float('inf')

    def smooth_path(self, path):
        """路径平滑（用贝塞尔曲线简化）"""
        if len(path) < 2:
            return path

        smoothed = [path[0]]

        for i in range(1, len(path) - 1):
            prev = path[i-1]
            curr = path[i]
            next_p = path[i+1]

            dx_prev = curr[0] - prev[0]
            dy_prev = curr[1] - prev[1]
            dx_next = next_p[0] - curr[0]
            dy_next = next_p[1] - curr[1]

            if (dx_prev == dx_next and dy_prev == dy_next):
                continue
            smoothed.append(curr)

        smoothed.append(path[-1])
        return smoothed

    def plan(self, start_geo, goal_geo):
        """
        完整路径规划
        start_geo, goal_geo: (x, y) 地理坐标（米）
        返回: [(geo_x, geo_y), ...] 航点序列
        """
        start_pixel = (
            int(start_geo[0] / self.gsd),
            int(start_geo[1] / self.gsd)
        )
        goal_pixel = (
            int(goal_geo[0] / self.gsd),
            int(goal_geo[1] / self.gsd)
        )

        path_pixel, cost = self.a_star(start_pixel, goal_pixel)

        if path_pixel is None:
            return None

        path_pixel = self.smooth_path(path_pixel)

        path_geo = []
        for px, py in path_pixel:
            x = px * self.gsd
            y = py * self.gsd
            path_geo.append((x, y))

        return path_geo

    def visualize_path(self, path_geo):
        """可视化路径"""
        import cv2

        vis = cv2.cvtColor(self.grid_map, cv2.COLOR_GRAY2BGR)

        path_pixel = []
        for x, y in path_geo:
            px = int(x / self.gsd)
            py = int(y / self.gsd)
            path_pixel.append((px, py))

        for i in range(len(path_pixel) - 1):
            cv2.line(vis, path_pixel[i], path_pixel[i+1], (0, 255, 0), 2)

        for px, py in path_pixel:
            cv2.circle(vis, (px, py), 5, (0, 0, 255), -1)

        return vis

