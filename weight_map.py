"""
动态权重矩阵模块
用于存储每个位置的启发函数权重 w(n)，实现局部自适应的 A* 搜索

f(n) = g(n) + w(n) * h(n)

权重设计原则：
- 狭窄通道/瓶颈区域：w(n) > 1（提高启发值，谨慎通过）
- 开阔区域：w(n) < 1（降低启发值，允许更多探索）
- 障碍物附近：w(n) > 1（提高启发值，避障优先级高）
- 平滑过渡区域：w(n) ≈ 1（标准 A* 行为）
"""

from typing import List, Tuple, Dict, Optional
from config import Config


class DynamicWeightMap:
    """
    动态权重地图类
    存储每个格子的启发函数权重 w(n)
    权重范围建议: 0.5 ~ 2.0
    - w < 1: 降低启发值，更倾向于探索（类似 Dijkstra）
    - w = 1: 标准 A* 行为
    - w > 1: 提高启发值，更贪心（类似 GBFS）
    """
    
    WEIGHT_OPEN_AREA = 0.7
    WEIGHT_DEFAULT = 1.0
    WEIGHT_NEAR_OBSTACLE = 1.3
    WEIGHT_NARROW_PASSAGE = 1.5
    WEIGHT_BOTTLENECK = 1.8
    WEIGHT_DYNAMIC_ZONE = 1.6
    
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.weights: List[List[float]] = [
            [self.WEIGHT_DEFAULT for _ in range(width)] 
            for _ in range(height)
        ]
        self.weight_regions: Dict[str, List[Tuple[int, int]]] = {}
        self.generation_info: Dict = {}
    
    def is_valid(self, x: int, y: int) -> bool:
        """检查坐标是否有效"""
        return 0 <= x < self.width and 0 <= y < self.height
    
    def get_weight(self, x: int, y: int) -> float:
        """获取指定位置的权重值"""
        if self.is_valid(x, y):
            return self.weights[y][x]
        return self.WEIGHT_DEFAULT
    
    def set_weight(self, x: int, y: int, weight: float) -> bool:
        """
        设置指定位置的权重值
        权重被限制在 [0.5, 3.0] 范围内，防止极端值
        """
        if self.is_valid(x, y):
            clamped_weight = max(0.5, min(3.0, weight))
            self.weights[y][x] = clamped_weight
            return True
        return False
    
    def set_region_weight(self, positions: List[Tuple[int, int]], 
                          weight: float, region_name: str = None) -> int:
        """
        为一组位置设置统一的权重值
        返回实际设置的格子数量
        """
        count = 0
        clamped_weight = max(0.5, min(3.0, weight))
        
        for (x, y) in positions:
            if self.set_weight(x, y, clamped_weight):
                count += 1
        
        if region_name and count > 0:
            self.weight_regions[region_name] = positions
        
        return count
    
    def apply_obstacle_proximity_weights(self, grid_map: 'GridMap', 
                                          max_distance: int = 3) -> None:
        """
        应用障碍物邻近权重：越靠近障碍物，权重越高
        距离障碍物越近，w(n) 越大，A* 越谨慎通过
        """
        for y in range(self.height):
            for x in range(self.width):
                if grid_map.is_blocked(x, y):
                    continue
                
                min_dist = float('inf')
                for dy in range(-max_distance, max_distance + 1):
                    for dx in range(-max_distance, max_distance + 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx, ny = x + dx, y + dy
                        if grid_map.is_valid(nx, ny) and grid_map.is_blocked(nx, ny):
                            dist = abs(dx) + abs(dy)
                            min_dist = min(min_dist, dist)
                
                if min_dist <= max_distance:
                    weight_increase = (max_distance - min_dist + 1) * 0.15
                    new_weight = self.WEIGHT_DEFAULT + weight_increase
                    current_weight = self.get_weight(x, y)
                    self.set_weight(x, y, max(current_weight, new_weight))
    
    def mark_open_areas(self, open_areas: List[Dict]) -> None:
        """
        标记开阔区域：降低权重，允许更多探索
        w(n) < 1，更接近 Dijkstra 的行为
        """
        for area in open_areas:
            cells = area.get('cells', [])
            if cells:
                self.set_region_weight(cells, self.WEIGHT_OPEN_AREA, 'open_area')
    
    def mark_narrow_passages(self, passages: List[Dict]) -> None:
        """
        标记狭窄通道：提高权重，谨慎通过
        w(n) > 1，更接近 GBFS 的行为
        """
        for passage in passages:
            cells = passage.get('cells', [])
            size = passage.get('size', 0)
            
            if size < 20:
                weight = self.WEIGHT_NARROW_PASSAGE
            else:
                weight = self.WEIGHT_DEFAULT
            
            if cells:
                self.set_region_weight(cells, weight, 'narrow_passage')
    
    def mark_bottlenecks(self, bottlenecks: List[Tuple[int, int]]) -> None:
        """
        标记瓶颈点：提高权重，谨慎选择
        瓶颈点是关键路径，需要特别注意
        """
        for (x, y) in bottlenecks:
            if self.is_valid(x, y):
                self.set_weight(x, y, self.WEIGHT_BOTTLENECK)
                
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if self.is_valid(nx, ny):
                        current = self.get_weight(nx, ny)
                        self.set_weight(nx, ny, max(current, self.WEIGHT_NEAR_OBSTACLE))
    
    def mark_dynamic_zones(self, hotspots: List[Tuple[int, int]], 
                           radius: int = 3) -> None:
        """
        标记动态障碍物区域：提高权重，避障优先级高
        """
        for (hx, hy) in hotspots:
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    x, y = hx + dx, hy + dy
                    if self.is_valid(x, y):
                        dist = abs(dx) + abs(dy)
                        if dist <= radius:
                            weight = self.WEIGHT_DEFAULT + (self.WEIGHT_DYNAMIC_ZONE - self.WEIGHT_DEFAULT) * (1 - dist / (radius + 1))
                            current = self.get_weight(x, y)
                            self.set_weight(x, y, max(current, weight))
    
    def apply_smooth_transition(self, iterations: int = 2) -> None:
        """
        应用平滑过渡，避免权重突变
        使用简单的均值滤波
        """
        for _ in range(iterations):
            new_weights = [row.copy() for row in self.weights]
            
            for y in range(self.height):
                for x in range(self.width):
                    neighbors = []
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x + dx, y + dy
                        if self.is_valid(nx, ny):
                            neighbors.append(self.weights[ny][nx])
                    
                    if neighbors:
                        avg_neighbor = sum(neighbors) / len(neighbors)
                        new_weights[y][x] = self.weights[y][x] * 0.7 + avg_neighbor * 0.3
            
            self.weights = new_weights
    
    def set_generation_info(self, info: Dict) -> None:
        """设置权重地图生成信息"""
        self.generation_info = info.copy()
    
    def get_generation_info(self) -> Dict:
        """获取权重地图生成信息"""
        return self.generation_info.copy()
    
    def get_stats(self) -> Dict:
        """获取权重地图统计信息"""
        total_weight = 0.0
        max_weight = 0.0
        min_weight = float('inf')
        non_default_count = 0
        low_weight_count = 0
        high_weight_count = 0
        
        for y in range(self.height):
            for x in range(self.width):
                weight = self.weights[y][x]
                total_weight += weight
                max_weight = max(max_weight, weight)
                min_weight = min(min_weight, weight)
                
                if weight < self.WEIGHT_DEFAULT * 0.95:
                    low_weight_count += 1
                elif weight > self.WEIGHT_DEFAULT * 1.05:
                    high_weight_count += 1
                if abs(weight - self.WEIGHT_DEFAULT) > 0.01:
                    non_default_count += 1
        
        total_cells = self.width * self.height
        return {
            'width': self.width,
            'height': self.height,
            'total_cells': total_cells,
            'avg_weight': total_weight / total_cells,
            'max_weight': max_weight,
            'min_weight': min_weight,
            'modified_cells': non_default_count,
            'modified_ratio': non_default_count / total_cells,
            'low_weight_cells': low_weight_count,
            'high_weight_cells': high_weight_count,
            'regions': list(self.weight_regions.keys())
        }
    
    def visualize(self) -> None:
        """可视化权重地图（文本模式）"""
        def weight_to_symbol(weight: float) -> str:
            if weight <= 0.7:
                return '·'
            elif weight <= 0.9:
                return '○'
            elif weight <= 1.1:
                return '◇'
            elif weight <= 1.4:
                return '◆'
            elif weight <= 1.7:
                return '▣'
            elif weight <= 2.0:
                return '■'
            else:
                return '█'
        
        print("动态权重地图可视化 (w(n) 越小符号越淡，越大符号越深):")
        print("  · < 0.7 (开阔区域) | ○ 0.7-0.9 | ◇ 0.9-1.1 (标准)")
        print("  ◆ 1.1-1.4 | ▣ 1.4-1.7 | ■ > 1.7 (瓶颈/危险区域)")
        print()
        
        for y in range(self.height):
            line = []
            for x in range(self.width):
                line.append(weight_to_symbol(self.weights[y][x]))
            print(' '.join(line))
    
    def get_weight_matrix(self) -> List[List[float]]:
        """获取权重矩阵的拷贝"""
        return [row.copy() for row in self.weights]
