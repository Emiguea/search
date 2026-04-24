"""
A*搜索算法实现
支持代价地图（CostMap）优化
"""

import heapq
from typing import List, Tuple, Optional, Dict, Callable
from map import GridMap

try:
    from cost_map import CostMap
    HAS_COST_MAP = True
except ImportError:
    HAS_COST_MAP = False


class Node:
    """搜索节点类"""
    
    def __init__(self, pos: Tuple[int, int], g: float = 0.0, h: float = 0.0, 
                 parent: 'Node' = None):
        self.pos = pos
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent
    
    def __lt__(self, other: 'Node') -> bool:
        return self.f < other.f
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Node):
            return NotImplemented
        return self.pos == other.pos
    
    def __hash__(self) -> int:
        return hash(self.pos)


class SearchResult:
    """搜索结果类"""
    
    def __init__(self):
        self.path: List[Tuple[int, int]] = []
        self.searched_nodes: List[Tuple[int, int]] = []
        self.path_length: float = 0.0
        self.nodes_explored: int = 0
        self.success: bool = False
        self.time_taken: float = 0.0
    
    def get_path_positions(self) -> List[Tuple[int, int]]:
        """获取路径位置列表"""
        return self.path
    
    def get_searched_positions(self) -> List[Tuple[int, int]]:
        """获取搜索过的位置列表"""
        return self.searched_nodes


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """曼哈顿距离"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """欧几里得距离"""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def chebyshev_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """切比雪夫距离"""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class AStar:
    """A*搜索算法类"""
    
    def __init__(self, grid_map: GridMap, cost_map: Optional['CostMap'] = None):
        self.grid_map = grid_map
        self.cost_map = cost_map
        self.heuristic_function: Callable = euclidean_distance
    
    def set_heuristic(self, heuristic: Callable) -> None:
        """设置启发函数"""
        self.heuristic_function = heuristic
    
    def set_cost_map(self, cost_map: Optional['CostMap']) -> None:
        """设置代价地图"""
        self.cost_map = cost_map
    
    def _get_total_movement_cost(self, from_pos: Tuple[int, int], 
                                  to_pos: Tuple[int, int]) -> float:
        """
        计算总移动代价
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
    
    def search(self, start: Tuple[int, int], 
               goal: Tuple[int, int]) -> SearchResult:
        """
        执行A*搜索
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
        
        start_node = Node(
            pos=start,
            g=0.0,
            h=self.heuristic_function(start, goal)
        )
        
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
                while temp_node:
                    path.append(temp_node.pos)
                    result.path_length += temp_node.g - (temp_node.parent.g if temp_node.parent else 0)
                    temp_node = temp_node.parent
                result.path = path[::-1]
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
                    
                    neighbor_node = Node(
                        pos=neighbor_pos,
                        g=tentative_g,
                        h=self.heuristic_function(neighbor_pos, goal),
                        parent=current_node
                    )
                    
                    heapq.heappush(open_set, neighbor_node)
        
        result.success = False
        result.time_taken = time.time() - start_time
        return result
