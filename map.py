"""
地图表示模块
支持静态障碍物和动态环境约束
"""

import random
from typing import List, Tuple, Optional
from config import Config


class DynamicObstacle:
    """动态障碍物类"""
    
    def __init__(self, start_pos: Tuple[int, int], end_pos: Tuple[int, int], 
                 speed: float = 1.0):
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.speed = speed
        self.current_pos = start_pos
        self.direction = (1 if end_pos[0] > start_pos[0] else -1 if end_pos[0] < start_pos[0] else 0,
                          1 if end_pos[1] > start_pos[1] else -1 if end_pos[1] < start_pos[1] else 0)
        self.moving_forward = True
    
    def update(self, time_step: float = 1.0) -> None:
        """更新动态障碍物位置"""
        distance = self.speed * time_step
        
        if self.moving_forward:
            new_x = self.current_pos[0] + self.direction[0] * distance
            new_y = self.current_pos[1] + self.direction[1] * distance
            
            if (self.direction[0] > 0 and new_x >= self.end_pos[0]) or \
               (self.direction[0] < 0 and new_x <= self.end_pos[0]) or \
               (self.direction[1] > 0 and new_y >= self.end_pos[1]) or \
               (self.direction[1] < 0 and new_y <= self.end_pos[1]):
                self.moving_forward = False
                self.current_pos = self.end_pos
            else:
                self.current_pos = (int(round(new_x)), int(round(new_y)))
        else:
            new_x = self.current_pos[0] - self.direction[0] * distance
            new_y = self.current_pos[1] - self.direction[1] * distance
            
            if (self.direction[0] > 0 and new_x <= self.start_pos[0]) or \
               (self.direction[0] < 0 and new_x >= self.start_pos[0]) or \
               (self.direction[1] > 0 and new_y <= self.start_pos[1]) or \
               (self.direction[1] < 0 and new_y >= self.start_pos[1]):
                self.moving_forward = True
                self.current_pos = self.start_pos
            else:
                self.current_pos = (int(round(new_x)), int(round(new_y)))
    
    def get_position(self) -> Tuple[int, int]:
        """获取当前位置"""
        return self.current_pos
    
    def is_blocking(self, pos: Tuple[int, int]) -> bool:
        """检查指定位置是否被阻塞"""
        return pos == self.current_pos


class GridMap:
    """网格地图类"""
    
    def __init__(self, width: int = Config.GRID_WIDTH, 
                 height: int = Config.GRID_HEIGHT):
        self.width = width
        self.height = height
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.dynamic_obstacles: List[DynamicObstacle] = []
        self.semantic_zones = {}
    
    def is_valid(self, x: int, y: int) -> bool:
        """检查坐标是否在地图范围内"""
        return 0 <= x < self.width and 0 <= y < self.height
    
    def is_blocked(self, x: int, y: int, time_step: Optional[float] = None) -> bool:
        """
        检查指定位置是否被阻塞
        支持考虑动态障碍物
        """
        if not self.is_valid(x, y):
            return True
        
        if self.grid[y][x] == 1:
            return True
        
        for obstacle in self.dynamic_obstacles:
            if obstacle.is_blocking((x, y)):
                return True
        
        return False
    
    def add_static_obstacle(self, x: int, y: int) -> bool:
        """添加静态障碍物"""
        if self.is_valid(x, y):
            self.grid[y][x] = 1
            return True
        return False
    
    def remove_static_obstacle(self, x: int, y: int) -> bool:
        """移除静态障碍物"""
        if self.is_valid(x, y):
            self.grid[y][x] = 0
            return True
        return False
    
    def add_dynamic_obstacle(self, obstacle: DynamicObstacle) -> None:
        """添加动态障碍物"""
        self.dynamic_obstacles.append(obstacle)
    
    def update_dynamic_obstacles(self, time_step: float = 1.0) -> None:
        """更新所有动态障碍物的位置"""
        for obstacle in self.dynamic_obstacles:
            obstacle.update(time_step)
    
    def get_neighbors(self, x: int, y: int, 
                      diagonal: bool = Config.DIAGONAL_MOVEMENT) -> List[Tuple[int, int]]:
        """获取邻居节点"""
        neighbors = []
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        
        if diagonal:
            directions.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
        
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if self.is_valid(nx, ny) and not self.is_blocked(nx, ny):
                neighbors.append((nx, ny))
        
        return neighbors
    
    def get_movement_cost(self, from_pos: Tuple[int, int], 
                          to_pos: Tuple[int, int]) -> float:
        """获取移动代价"""
        dx = abs(to_pos[0] - from_pos[0])
        dy = abs(to_pos[1] - from_pos[1])
        
        if dx == 1 and dy == 1:
            return Config.COST_DIAGONAL
        return Config.COST_STRAIGHT
    
    def add_semantic_zone(self, name: str, positions: List[Tuple[int, int]], 
                          cost_modifier: float = 1.0) -> None:
        """添加语义区域（如草地、水域等，影响移动代价）"""
        for (x, y) in positions:
            if self.is_valid(x, y):
                self.semantic_zones[(x, y)] = {
                    'name': name,
                    'cost_modifier': cost_modifier
                }
    
    def get_semantic_cost_modifier(self, x: int, y: int) -> float:
        """获取指定位置的语义代价修正系数"""
        if (x, y) in self.semantic_zones:
            return self.semantic_zones[(x, y)]['cost_modifier']
        return 1.0
    
    def generate_random_map(self, obstacle_density: float = Config.OBSTACLE_DENSITY,
                           dynamic_obstacle_count: int = Config.DYNAMIC_OBSTACLE_COUNT) -> None:
        """生成随机地图"""
        for y in range(self.height):
            for x in range(self.width):
                if random.random() < obstacle_density:
                    self.grid[y][x] = 1
        
        for _ in range(dynamic_obstacle_count):
            while True:
                start_x = random.randint(0, self.width - 1)
                start_y = random.randint(0, self.height - 1)
                if not self.is_blocked(start_x, start_y):
                    break
            
            while True:
                end_x = random.randint(0, self.width - 1)
                end_y = random.randint(0, self.height - 1)
                if (end_x, end_y) != (start_x, start_y) and not self.is_blocked(end_x, end_y):
                    break
            
            speed = random.uniform(0.5, 2.0)
            self.add_dynamic_obstacle(DynamicObstacle((start_x, start_y), (end_x, end_y), speed))
    
    def visualize(self, path: List[Tuple[int, int]] = None, 
                  start: Tuple[int, int] = None, 
                  goal: Tuple[int, int] = None,
                  searched_nodes: List[Tuple[int, int]] = None) -> None:
        """可视化地图（文本模式）"""
        display_grid = [row.copy() for row in self.grid]
        
        if searched_nodes:
            for (x, y) in searched_nodes:
                if display_grid[y][x] == 0:
                    display_grid[y][x] = 3
        
        if path:
            for (x, y) in path:
                if display_grid[y][x] == 0 or display_grid[y][x] == 3:
                    display_grid[y][x] = 2
        
        if start:
            x, y = start
            display_grid[y][x] = 4
        
        if goal:
            x, y = goal
            display_grid[y][x] = 5
        
        for obstacle in self.dynamic_obstacles:
            x, y = obstacle.get_position()
            if display_grid[y][x] == 0:
                display_grid[y][x] = 6
        
        symbols = {
            0: '·',
            1: '█',
            2: '→',
            3: '○',
            4: 'S',
            5: 'G',
            6: '◇'
        }
        
        for row in display_grid:
            print(' '.join([symbols[cell] for cell in row]))
        
        print("\n图例: S=起点, G=终点, ·=可行, █=障碍物, →=路径, ○=搜索节点, ◇=动态障碍物")
