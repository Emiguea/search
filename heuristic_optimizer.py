"""
启发函数优化模块
利用LLM的语义分析结果优化A*算法的启发函数
"""

from typing import Tuple, Dict, Callable
from map import GridMap
from astar import manhattan_distance, euclidean_distance, chebyshev_distance
from llm_interface import EnvironmentSemantics


class OptimizedHeuristic:
    """优化的启发函数类"""
    
    def __init__(self, grid_map: GridMap, semantics: EnvironmentSemantics):
        self.grid_map = grid_map
        self.semantics = semantics
        self.goal: Tuple[int, int] = (0, 0)
        
        self.base_heuristics: Dict[str, Callable] = {
            'manhattan': manhattan_distance,
            'euclidean': euclidean_distance,
            'chebyshev': chebyshev_distance
        }
        
        self.base_heuristic = self.base_heuristics.get(
            semantics.recommended_heuristic,
            euclidean_distance
        )
        
        self.weights = semantics.heuristic_weights
    
    def set_goal(self, goal: Tuple[int, int]) -> None:
        """设置目标点"""
        self.goal = goal
    
    def compute(self, current: Tuple[int, int]) -> float:
        """
        计算优化后的启发值
        """
        base_h = self.base_heuristic(current, self.goal)
        
        obstacle_penalty = self._compute_obstacle_penalty(current)
        
        passage_bonus = self._compute_passage_bonus(current)
        
        dynamic_penalty = self._compute_dynamic_penalty(current)
        
        bottleneck_factor = self._compute_bottleneck_factor(current)
        
        optimized_h = base_h * (
            1.0 + 
            obstacle_penalty * self.weights.get('obstacle_avoidance', 1.0) +
            dynamic_penalty * self.weights.get('dynamic_awareness', 1.0)
        ) * (
            1.0 - 
            passage_bonus * self.weights.get('passage_priority', 1.0) * 0.1
        ) * bottleneck_factor
        
        return max(optimized_h, base_h * 0.8)
    
    def _compute_obstacle_penalty(self, current: Tuple[int, int]) -> float:
        """计算障碍物惩罚项"""
        x, y = current
        penalty = 0.0
        
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if self.grid_map.is_valid(nx, ny) and self.grid_map.is_blocked(nx, ny):
                    distance = abs(dx) + abs(dy)
                    penalty += 0.1 / distance
        
        return min(penalty, 0.5)
    
    def _compute_passage_bonus(self, current: Tuple[int, int]) -> float:
        """计算通道奖励项"""
        for passage in self.semantics.passage_ways:
            if current in passage['cells']:
                to_goal = manhattan_distance(current, self.goal)
                passage_center = passage['center']
                center_to_goal = manhattan_distance(passage_center, self.goal)
                
                if to_goal <= center_to_goal:
                    return 1.0
        
        return 0.0
    
    def _compute_dynamic_penalty(self, current: Tuple[int, int]) -> float:
        """计算动态障碍物惩罚项"""
        penalty = 0.0
        
        for hotspot in self.semantics.dynamic_hotspots:
            distance = euclidean_distance(current, hotspot)
            if distance < 5.0:
                penalty += 0.2 / max(distance, 1.0)
        
        return min(penalty, 0.3)
    
    def _compute_bottleneck_factor(self, current: Tuple[int, int]) -> float:
        """计算瓶颈点因子"""
        for bottleneck in self.semantics.bottlenecks:
            dist_to_bottleneck = manhattan_distance(current, bottleneck)
            bottleneck_to_goal = manhattan_distance(bottleneck, self.goal)
            current_to_goal = manhattan_distance(current, self.goal)
            
            if bottleneck_to_goal < current_to_goal and dist_to_bottleneck < 10:
                if self._is_on_path_to_goal(current, bottleneck):
                    return 0.9
        
        return 1.0
    
    def _is_on_path_to_goal(self, current: Tuple[int, int], 
                           bottleneck: Tuple[int, int]) -> bool:
        """检查瓶颈点是否在通往目标的路径上"""
        cx, cy = current
        bx, by = bottleneck
        gx, gy = self.goal
        
        dot_product = (bx - cx) * (gx - bx) + (by - cy) * (gy - by)
        
        return dot_product >= 0


class HeuristicOptimizer:
    """启发函数优化器"""
    
    def __init__(self, grid_map: GridMap, semantics: EnvironmentSemantics):
        self.grid_map = grid_map
        self.semantics = semantics
        self.optimized_heuristic = OptimizedHeuristic(grid_map, semantics)
    
    def get_heuristic_function(self, goal: Tuple[int, int]) -> Callable:
        """获取优化后的启发函数"""
        self.optimized_heuristic.set_goal(goal)
        return self.optimized_heuristic.compute
    
    def get_base_heuristic_name(self) -> str:
        """获取基础启发函数名称"""
        return self.semantics.recommended_heuristic
    
    def get_heuristic_weights(self) -> Dict[str, float]:
        """获取启发函数权重"""
        return self.semantics.heuristic_weights.copy()
    
    def get_global_path_hint(self) -> str:
        """获取全局路径提示"""
        return self.semantics.global_path_hint or "无特殊提示"


def create_comparison_heuristics(grid_map: GridMap, 
                                  semantics: EnvironmentSemantics) -> Dict[str, Callable]:
    """
    创建用于对比的启发函数集合
    返回: 启发函数名称到函数的映射
    """
    heuristics = {}
    
    def create_heuristic(base_func: Callable) -> Callable:
        def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
            return base_func(a, b)
        return heuristic
    
    heuristics['manhattan'] = create_heuristic(manhattan_distance)
    heuristics['euclidean'] = create_heuristic(euclidean_distance)
    heuristics['chebyshev'] = create_heuristic(chebyshev_distance)
    
    optimizer = HeuristicOptimizer(grid_map, semantics)
    heuristics['llm_optimized'] = optimizer.get_heuristic_function((0, 0))
    
    return heuristics
