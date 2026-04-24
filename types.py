"""
基础类型定义模块
存放纯数据类，避免循环导入

依赖规则：
- 此模块不依赖任何其他内部模块（除了 config 和标准库）
- 其他模块可以安全地从此模块导入类型
"""

from typing import List, Tuple, Optional, Dict, Callable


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


class EnvironmentSemantics:
    """环境语义信息类"""
    
    def __init__(self):
        self.obstacle_density: float = 0.0
        self.obstacle_distribution: str = "uniform"
        self.passage_ways: List[Dict] = []
        self.bottlenecks: List[Tuple[int, int]] = []
        self.open_areas: List[Dict] = []
        self.dynamic_hotspots: List[Tuple[int, int]] = []
        self.terrain_types: Dict[str, List[Tuple[int, int]]] = {}
        self.recommended_heuristic: str = "euclidean"
        self.heuristic_weights: Dict[str, float] = {
            "obstacle_avoidance": 1.0,
            "passage_priority": 1.0,
            "dynamic_awareness": 1.0
        }
        self.global_path_hint: Optional[str] = None


class ComparisonResult:
    """对比结果类"""
    
    def __init__(self):
        self.heuristic_name: str = ""
        self.result: Optional[SearchResult] = None
        self.metrics: Dict = {}
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'heuristic_name': self.heuristic_name,
            'success': self.result.success if self.result else False,
            'path_length': self.result.path_length if self.result else 0.0,
            'nodes_explored': self.result.nodes_explored if self.result else 0,
            'time_taken': self.result.time_taken if self.result else 0.0,
            'metrics': self.metrics
        }


def manhattan_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """曼哈顿距离"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """欧几里得距离"""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def chebyshev_distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """切比雪夫距离"""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))
