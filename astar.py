"""
A*搜索算法实现
支持：
1. 代价地图（CostMap）优化 - 用于调整 g(n) 的实际移动代价
2. 动态权重地图（WeightMap）优化 - 用于调整 f(n) = g(n) + w(n) * h(n)

两种优化方式的区别：
- CostMap: 影响实际移动代价 g(n)（地形通行难度）
- WeightMap: 影响启发式权重 w(n)（搜索策略的贪婪程度）
"""

import heapq
from typing import List, Tuple, Optional, Dict, Callable
from map import GridMap
from path_types import Node, SearchResult, manhattan_distance, euclidean_distance, chebyshev_distance

try:
    from cost_map import CostMap
    HAS_COST_MAP = True
except ImportError:
    HAS_COST_MAP = False

try:
    from weight_map import DynamicWeightMap
    HAS_WEIGHT_MAP = True
except ImportError:
    HAS_WEIGHT_MAP = False


class AStar:
    """A*搜索算法类"""
    
    def __init__(self, grid_map: GridMap, 
                 cost_map: Optional['CostMap'] = None,
                 weight_map: Optional['DynamicWeightMap'] = None):
        self.grid_map = grid_map
        self.cost_map = cost_map
        self.weight_map = weight_map
        self.heuristic_function: Callable = euclidean_distance
    
    def set_heuristic(self, heuristic: Callable) -> None:
        """设置启发函数"""
        self.heuristic_function = heuristic
    
    def set_cost_map(self, cost_map: Optional['CostMap']) -> None:
        """设置代价地图（影响移动代价 g(n)）"""
        self.cost_map = cost_map
    
    def set_weight_map(self, weight_map: Optional['DynamicWeightMap']) -> None:
        """设置动态权重地图（影响启发权重 w(n)）"""
        self.weight_map = weight_map
    
    def _get_total_movement_cost(self, from_pos: Tuple[int, int], 
                                  to_pos: Tuple[int, int]) -> float:
        """
        计算总移动代价（影响 g(n)）
        基础代价 × 语义修正 × 代价地图系数
        """
        base_cost = self.grid_map.get_movement_cost(from_pos, to_pos)
        
        semantic_modifier = self.grid_map.get_semantic_cost_modifier(
            to_pos[0], to_pos[1]
        )
        
        cost_map_modifier = 1.0
        if self.cost_map is not None:
            cost_map_modifier = self.cost_map.get_cost(to_pos[0], to_pos[1])
        
        return base_cost * semantic_modifier * cost_map_modifier
    
    def _get_weighted_heuristic(self, pos: Tuple[int, int], 
                                  goal: Tuple[int, int]) -> float:
        """
        计算加权启发值（影响 h(n)）
        h'(n) = w(n) * h(n)
        其中 w(n) 是从动态权重地图获取的地形复杂度系数
        """
        h = self.heuristic_function(pos, goal)
        
        if self.weight_map is not None:
            w = self.weight_map.get_weight(pos[0], pos[1])
            return w * h
        
        return h
    
    def _create_node(self, pos: Tuple[int, int], g: float, 
                     goal: Tuple[int, int], parent: Node = None) -> Node:
        """
        创建搜索节点，使用动态权重计算 f 值
        f(n) = g(n) + w(n) * h(n)
        """
        h = self.heuristic_function(pos, goal)
        
        if self.weight_map is not None:
            w = self.weight_map.get_weight(pos[0], pos[1])
            weighted_h = w * h
        else:
            weighted_h = h
        
        node = Node(pos=pos, g=g, h=weighted_h, parent=parent)
        
        node.h_raw = h
        node.weight = self.weight_map.get_weight(pos[0], pos[1]) if self.weight_map else 1.0
        
        return node
    
    def search(self, start: Tuple[int, int], 
               goal: Tuple[int, int]) -> SearchResult:
        """
        执行A*搜索
        支持动态权重：f(n) = g(n) + w(n) * h(n)
        """
        import time
        start_time = time.time()
        
        result = SearchResult()
        
        if self.grid_map.is_blocked(start[0], start[1]):
            result.success = False
            return result
        
        if self.grid_map.is_blocked(goal[0], goal[1]):
            result.success = False
            return result
        
        if start == goal:
            result.path = [start]
            result.success = True
            result.nodes_explored = 1
            result.time_taken = time.time() - start_time
            return result
        
        open_set: List[Node] = []
        closed_set: set = set()
        
        start_node = self._create_node(pos=start, g=0.0, goal=goal)
        
        heapq.heappush(open_set, start_node)
        
        g_scores: Dict[Tuple[int, int], float] = {
            start: 0.0
        }
        
        while open_set:
            current_node = heapq.heappop(open_set)
            current_pos = current_node.pos
            
            result.searched_nodes.append(current_pos)
            result.nodes_explored += 1
            
            if current_pos == goal:
                path = []
                temp_node = current_node
                total_path_length = 0.0
                
                while temp_node:
                    path.append(temp_node.pos)
                    if temp_node.parent:
                        movement_cost = self._get_total_movement_cost(
                            temp_node.parent.pos, temp_node.pos
                        )
                        total_path_length += movement_cost
                    temp_node = temp_node.parent
                
                result.path = path[::-1]
                result.path_length = total_path_length
                result.success = True
                result.time_taken = time.time() - start_time
                return result
            
            if current_pos in closed_set:
                continue
            
            closed_set.add(current_pos)
            
            neighbors = self.grid_map.get_neighbors(current_pos[0], current_pos[1])
            
            for neighbor_pos in neighbors:
                if neighbor_pos in closed_set:
                    continue
                
                total_cost = self._get_total_movement_cost(current_pos, neighbor_pos)
                tentative_g = current_node.g + total_cost
                
                if neighbor_pos not in g_scores or tentative_g < g_scores[neighbor_pos]:
                    g_scores[neighbor_pos] = tentative_g
                    
                    neighbor_node = self._create_node(
                        pos=neighbor_pos,
                        g=tentative_g,
                        goal=goal,
                        parent=current_node
                    )
                    
                    heapq.heappush(open_set, neighbor_node)
        
        result.success = False
        result.time_taken = time.time() - start_time
        return result
