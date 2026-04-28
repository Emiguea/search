"""
区域通行代价地图
LLM 宏观分析后生成，A* 搜索时直接使用

内存布局优化：使用一维数组，内存连续，访问更快
坐标约定：
- 公开 API 使用 (x, y) 图形坐标：x 是列，y 是行
- 内部存储：idx = y * width + x（行优先顺序）
"""

from typing import List, Tuple, Dict, Optional
from config import Config


class CostMap:
    """
    通行代价地图类
    存储每个格子的通行代价值（系数）
    基础代价为 1.0，代价值越高表示通行越困难
    
    内存布局：一维数组，行优先存储
    坐标约定：(x, y) 其中 x 是列，y 是行
    索引计算：idx = y * width + x
    """
    
    COST_FREE = 1.0
    COST_NEAR_OBSTACLE = 1.3
    COST_BOTTLENECK = 1.5
    COST_DYNAMIC_ZONE = 2.0
    COST_SEMANTIC_HIGH = 1.8
    
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self._data: List[float] = [self.COST_FREE] * (width * height)
        self.regions: Dict[str, List[Tuple[int, int]]] = {}
        self.generation_info: Dict = {}
    
    def _get_idx(self, x: int, y: int) -> int:
        """
        计算一维数组索引
        行优先顺序：idx = y * width + x
        """
        return y * self.width + x
    
    def is_valid(self, x: int, y: int) -> bool:
        """
        检查坐标是否有效
        坐标约定：x ∈ [0, width), y ∈ [0, height)
        """
        return 0 <= x < self.width and 0 <= y < self.height
    
    def get_cost(self, x: int, y: int) -> float:
        """
        获取指定位置的代价值
        
        参数:
            x: 列坐标
            y: 行坐标
            
        返回:
            代价值，坐标无效时返回无穷大
        """
        if self.is_valid(x, y):
            return self._data[self._get_idx(x, y)]
        return float('inf')
    
    def set_cost(self, x: int, y: int, cost: float) -> bool:
        """
        设置指定位置的代价值
        
        参数:
            x: 列坐标
            y: 行坐标
            cost: 代价值（必须 >= COST_FREE）
            
        返回:
            是否设置成功
        """
        if self.is_valid(x, y):
            self._data[self._get_idx(x, y)] = max(self.COST_FREE, cost)
            return True
        return False
    
    def set_region_cost(self, positions: List[Tuple[int, int]], 
                        cost: float, region_name: str = None) -> int:
        """
        为一组位置设置统一的代价值
        
        参数:
            positions: 坐标列表，每个元素是 (x, y) 元组
            cost: 代价值
            region_name: 区域名称（可选）
            
        返回:
            实际设置的格子数量
        """
        count = 0
        for (x, y) in positions:
            if self.set_cost(x, y, cost):
                count += 1
        
        if region_name and count > 0:
            self.regions[region_name] = positions
        
        return count
    
    def apply_distance_transform(self, grid_map: 'GridMap', 
                                  max_distance: int = 2) -> None:
        """
        应用距离变换：靠近障碍物的格子代价增加
        行优先遍历：y 从 0 到 height-1，x 从 0 到 width-1
        
        参数:
            grid_map: 网格地图
            max_distance: 障碍物影响的最大距离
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
                    cost_multiplier = 1.0 + (max_distance - min_dist + 1) * 0.15
                    current_cost = self.get_cost(x, y)
                    self.set_cost(x, y, max(current_cost, cost_multiplier))
    
    def mark_bottlenecks(self, bottlenecks: List[Tuple[int, int]]) -> None:
        """
        标记瓶颈区域
        
        参数:
            bottlenecks: 瓶颈点坐标列表 [(x1, y1), (x2, y2), ...]
        """
        for (x, y) in bottlenecks:
            if self.is_valid(x, y):
                self.set_cost(x, y, self.COST_BOTTLENECK)
                
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if self.is_valid(nx, ny):
                        current = self.get_cost(nx, ny)
                        self.set_cost(nx, ny, max(current, self.COST_NEAR_OBSTACLE))
    
    def mark_dynamic_zones(self, hotspots: List[Tuple[int, int]], 
                           radius: int = 3) -> None:
        """
        标记动态障碍物区域
        
        参数:
            hotspots: 动态障碍物热点坐标列表
            radius: 影响半径
        """
        for (hx, hy) in hotspots:
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    x, y = hx + dx, hy + dy
                    if self.is_valid(x, y):
                        dist = abs(dx) + abs(dy)
                        if dist <= radius:
                            cost = self.COST_FREE + (self.COST_DYNAMIC_ZONE - self.COST_FREE) * (1 - dist / (radius + 1))
                            current = self.get_cost(x, y)
                            self.set_cost(x, y, max(current, cost))
    
    def mark_semantic_zones(self, semantic_zones: Dict[Tuple[int, int], Dict]) -> None:
        """
        标记语义区域（如草地、水域等）
        
        参数:
            semantic_zones: 语义区域字典，键为 (x, y) 坐标，值为区域信息
        """
        for (x, y), info in semantic_zones.items():
            if self.is_valid(x, y):
                cost_modifier = info.get('cost_modifier', 1.0)
                if cost_modifier > 1.0:
                    current = self.get_cost(x, y)
                    self.set_cost(x, y, max(current, cost_modifier))
    
    def set_generation_info(self, info: Dict) -> None:
        """设置代价地图生成信息（如 LLM 分析结果）"""
        self.generation_info = info.copy()
    
    def get_generation_info(self) -> Dict:
        """获取代价地图生成信息"""
        return self.generation_info.copy()
    
    def get_stats(self) -> Dict:
        """
        获取代价地图统计信息
        
        返回:
            包含统计信息的字典
        """
        total_cost = 0.0
        max_cost = 0.0
        min_cost = float('inf')
        non_default_count = 0
        
        for y in range(self.height):
            for x in range(self.width):
                cost = self._data[self._get_idx(x, y)]
                total_cost += cost
                max_cost = max(max_cost, cost)
                min_cost = min(min_cost, cost)
                if cost != self.COST_FREE:
                    non_default_count += 1
        
        total_cells = self.width * self.height
        return {
            'width': self.width,
            'height': self.height,
            'total_cells': total_cells,
            'avg_cost': total_cost / total_cells,
            'max_cost': max_cost,
            'min_cost': min_cost,
            'modified_cells': non_default_count,
            'modified_ratio': non_default_count / total_cells,
            'regions': list(self.regions.keys())
        }
    
    def visualize(self) -> None:
        """
        可视化代价地图（文本模式）
        行优先显示：y 从 0 到 height-1（从上到下）
        """
        def cost_to_symbol(cost: float) -> str:
            if cost <= self.COST_FREE:
                return '·'
            elif cost <= 1.3:
                return '░'
            elif cost <= 1.6:
                return '▒'
            elif cost <= 2.0:
                return '▓'
            else:
                return '█'
        
        print("代价地图可视化 (代价越高颜色越深):")
        print("  · = 1.0 (正常) | ░ = 1.1-1.3 | ▒ = 1.4-1.6 | ▓ = 1.7-2.0 | █ = >2.0")
        print("  坐标约定: (x, y)，y 从上到下递增")
        print()
        
        for y in range(self.height):
            line = []
            for x in range(self.width):
                line.append(cost_to_symbol(self._data[self._get_idx(x, y)]))
            print(' '.join(line))
