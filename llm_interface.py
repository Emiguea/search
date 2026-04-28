"""
LLM接口模块
负责环境语义理解和全局推理
"""

import json
from typing import List, Tuple, Dict, Optional
from map import GridMap
from path_types import EnvironmentSemantics
from config import Config


try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


class LLMInterface:
    """LLM接口类"""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or Config.LLM_API_KEY
        self.model = model or Config.LLM_MODEL
        self.client = None
        
        if HAS_OPENAI and self.api_key != "your-api-key-here":
            self.client = OpenAI(api_key=self.api_key)
    
    def analyze_environment(self, grid_map: GridMap, 
                            start: Tuple[int, int], 
                            goal: Tuple[int, int]) -> EnvironmentSemantics:
        """
        分析环境语义
        """
        semantics = EnvironmentSemantics()
        
        obstacle_count = sum(row.count(1) for row in grid_map.grid)
        total_cells = grid_map.width * grid_map.height
        semantics.obstacle_density = obstacle_count / total_cells
        
        semantics = self._analyze_obstacle_distribution(grid_map, semantics)
        semantics = self._find_passage_ways(grid_map, semantics)
        semantics = self._find_bottlenecks(grid_map, semantics)
        semantics = self._find_open_areas(grid_map, semantics)
        
        if grid_map.dynamic_obstacles:
            semantics.dynamic_hotspots = [
                obs.get_position() for obs in grid_map.dynamic_obstacles
            ]
        
        if self.client:
            semantics = self._query_llm_for_optimization(grid_map, start, goal, semantics)
        else:
            semantics = self._generate_heuristic_recommendation(semantics, start, goal)
        
        return semantics
    
    def _analyze_obstacle_distribution(self, grid_map: GridMap, 
                                       semantics: EnvironmentSemantics) -> EnvironmentSemantics:
        """分析障碍物分布"""
        left_obstacles = 0
        right_obstacles = 0
        top_obstacles = 0
        bottom_obstacles = 0
        
        mid_x = grid_map.width // 2
        mid_y = grid_map.height // 2
        
        for y in range(grid_map.height):
            for x in range(grid_map.width):
                if grid_map.grid[y][x] == 1:
                    if x < mid_x:
                        left_obstacles += 1
                    else:
                        right_obstacles += 1
                    if y < mid_y:
                        top_obstacles += 1
                    else:
                        bottom_obstacles += 1
        
        total = left_obstacles + right_obstacles
        if total == 0:
            semantics.obstacle_distribution = "none"
        else:
            left_ratio = left_obstacles / total
            right_ratio = right_obstacles / total
            
            if abs(left_ratio - right_ratio) < 0.2:
                semantics.obstacle_distribution = "uniform"
            elif left_ratio > right_ratio:
                semantics.obstacle_distribution = "left_dense"
            else:
                semantics.obstacle_distribution = "right_dense"
        
        return semantics
    
    def _find_passage_ways(self, grid_map: GridMap, 
                           semantics: EnvironmentSemantics) -> EnvironmentSemantics:
        """查找通道"""
        visited = set()
        
        for y in range(grid_map.height):
            for x in range(grid_map.width):
                if (x, y) not in visited and grid_map.grid[y][x] == 0:
                    passage = self._flood_fill(grid_map, x, y, visited)
                    if len(passage) > 0:
                        semantics.passage_ways.append({
                            'cells': passage,
                            'size': len(passage),
                            'center': (
                                sum(p[0] for p in passage) // len(passage),
                                sum(p[1] for p in passage) // len(passage)
                            )
                        })
        
        return semantics
    
    def _flood_fill(self, grid_map: GridMap, start_x: int, start_y: int, 
                   visited: set) -> List[Tuple[int, int]]:
        """洪水填充算法"""
        region = []
        stack = [(start_x, start_y)]
        
        while stack:
            x, y = stack.pop()
            if (x, y) in visited:
                continue
            if grid_map.is_blocked(x, y):
                continue
            
            visited.add((x, y))
            region.append((x, y))
            
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if (nx, ny) not in visited and grid_map.is_valid(nx, ny):
                    stack.append((nx, ny))
        
        return region
    
    def _find_bottlenecks(self, grid_map: GridMap, 
                          semantics: EnvironmentSemantics) -> EnvironmentSemantics:
        """查找瓶颈点"""
        for y in range(1, grid_map.height - 1):
            for x in range(1, grid_map.width - 1):
                if grid_map.grid[y][x] == 0:
                    neighbor_count = sum(
                        1 for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]
                        if grid_map.is_valid(x + dx, y + dy) and 
                           grid_map.grid[y + dy][x + dx] == 0
                    )
                    if neighbor_count == 2:
                        semantics.bottlenecks.append((x, y))
        
        return semantics
    
    def _find_open_areas(self, grid_map: GridMap, 
                        semantics: EnvironmentSemantics) -> EnvironmentSemantics:
        """查找开阔区域"""
        min_open_size = (grid_map.width * grid_map.height) // 10
        
        for passage in semantics.passage_ways:
            if passage['size'] >= min_open_size:
                semantics.open_areas.append(passage)
        
        return semantics
    
    def _generate_heuristic_recommendation(self, semantics: EnvironmentSemantics,
                                           start: Tuple[int, int],
                                           goal: Tuple[int, int]) -> EnvironmentSemantics:
        """生成启发函数推荐（无LLM时的默认策略）"""
        dx = abs(goal[0] - start[0])
        dy = abs(goal[1] - start[1])
        
        if semantics.obstacle_density < 0.1:
            semantics.recommended_heuristic = "euclidean"
            semantics.heuristic_weights = {
                "obstacle_avoidance": 1.0,
                "passage_priority": 1.0,
                "dynamic_awareness": 1.0
            }
        elif semantics.obstacle_density < 0.3:
            if dx > dy * 2 or dy > dx * 2:
                semantics.recommended_heuristic = "manhattan"
            else:
                semantics.recommended_heuristic = "chebyshev"
            semantics.heuristic_weights = {
                "obstacle_avoidance": 1.2,
                "passage_priority": 1.1,
                "dynamic_awareness": 1.0
            }
        else:
            semantics.recommended_heuristic = "manhattan"
            semantics.heuristic_weights = {
                "obstacle_avoidance": 1.5,
                "passage_priority": 1.3,
                "dynamic_awareness": 1.2
            }
        
        if semantics.bottlenecks:
            semantics.global_path_hint = f"路径需要经过 {len(semantics.bottlenecks)} 个瓶颈区域"
        
        return semantics
    
    def _query_llm_for_optimization(self, grid_map: GridMap,
                                     start: Tuple[int, int],
                                     goal: Tuple[int, int],
                                     semantics: EnvironmentSemantics) -> EnvironmentSemantics:
        """
        向LLM查询优化建议
        """
        if not self.client:
            return semantics
        
        environment_description = self._generate_environment_description(
            grid_map, start, goal, semantics
        )
        
        prompt = f"""你是一个路径规划专家。请分析以下环境信息并提供A*算法的优化建议。

环境描述:
{environment_description}

请提供以下优化建议（以JSON格式返回）：
1. recommended_heuristic: 推荐使用的启发函数（可选: euclidean, manhattan, chebyshev）
2. heuristic_weights: 启发函数权重，包含三个浮点数:
   - obstacle_avoidance: 避障权重
   - passage_priority: 通道优先级权重
   - dynamic_awareness: 动态障碍物感知权重
3. global_path_hint: 全局路径提示（简短字符串）
4. explanation: 你的建议解释

请只返回JSON，不要其他内容。"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个路径规划专家，擅长优化A*算法。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=Config.LLM_TEMPERATURE,
                max_tokens=500
            )
            
            content = response.choices[0].message.content
            if content:
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = content[json_start:json_end]
                    result = json.loads(json_str)
                    
                    if 'recommended_heuristic' in result:
                        semantics.recommended_heuristic = result['recommended_heuristic']
                    if 'heuristic_weights' in result:
                        semantics.heuristic_weights = result['heuristic_weights']
                    if 'global_path_hint' in result:
                        semantics.global_path_hint = result['global_path_hint']
        except json.JSONDecodeError as e:
            print(f"LLM返回的JSON解析错误: {e}")
            semantics = self._generate_heuristic_recommendation(semantics, start, goal)
        except (OSError, ConnectionError, TimeoutError) as e:
            print(f"LLM API网络连接错误: {e}")
            semantics = self._generate_heuristic_recommendation(semantics, start, goal)
        except (AttributeError, KeyError, TypeError) as e:
            print(f"LLM响应数据处理错误: {e}")
            semantics = self._generate_heuristic_recommendation(semantics, start, goal)
        
        return semantics
    
    def _generate_environment_description(self, grid_map: GridMap,
                                          start: Tuple[int, int],
                                          goal: Tuple[int, int],
                                          semantics: EnvironmentSemantics) -> str:
        """生成环境描述"""
        description = f"""
地图尺寸: {grid_map.width} x {grid_map.height}
起点坐标: {start}
终点坐标: {goal}
障碍物密度: {semantics.obstacle_density:.2%}
障碍物分布: {semantics.obstacle_distribution}

环境特征:
- 通道数量: {len(semantics.passage_ways)}
- 瓶颈点数量: {len(semantics.bottlenecks)}
- 开阔区域数量: {len(semantics.open_areas)}
- 动态障碍物热点: {len(semantics.dynamic_hotspots)} 个
"""
        
        if semantics.bottlenecks:
            description += f"\n关键瓶颈点: {semantics.bottlenecks[:3]}"
        
        if semantics.open_areas:
            description += f"\n主要开阔区域中心: {[area['center'] for area in semantics.open_areas[:3]]}"
        
        return description
    
    def generate_cost_map(self, grid_map: 'GridMap', 
                           semantics: EnvironmentSemantics) -> 'CostMap':
        """
        根据语义分析结果生成代价地图
        LLM 只做一次宏观分析，生成静态的代价地图供 A* 使用
        """
        from cost_map import CostMap
        
        cost_map = CostMap(grid_map.width, grid_map.height)
        
        cost_map.apply_distance_transform(grid_map, max_distance=2)
        
        if semantics.bottlenecks:
            cost_map.mark_bottlenecks(semantics.bottlenecks)
        
        if semantics.dynamic_hotspots:
            cost_map.mark_dynamic_zones(semantics.dynamic_hotspots, radius=3)
        
        if grid_map.semantic_zones:
            cost_map.mark_semantic_zones(grid_map.semantic_zones)
        
        generation_info = {
            'obstacle_density': semantics.obstacle_density,
            'obstacle_distribution': semantics.obstacle_distribution,
            'bottlenecks_count': len(semantics.bottlenecks),
            'dynamic_hotspots_count': len(semantics.dynamic_hotspots),
            'passages_count': len(semantics.passage_ways),
            'recommended_heuristic': semantics.recommended_heuristic,
            'heuristic_weights': semantics.heuristic_weights.copy(),
            'global_path_hint': semantics.global_path_hint
        }
        cost_map.set_generation_info(generation_info)
        
        return cost_map
    
    def generate_weight_map(self, grid_map: 'GridMap', 
                           semantics: EnvironmentSemantics) -> 'DynamicWeightMap':
        """
        根据语义分析结果生成动态权重地图
        LLM 分析区域特征，为不同位置分配不同的启发函数权重 w(n)
        
        权重策略：
        - 开阔区域: w < 1（降低启发值，允许更多探索）
        - 标准区域: w = 1（标准 A* 行为）
        - 狭窄通道/瓶颈: w > 1（提高启发值，谨慎通过）
        - 障碍物附近: w > 1（提高启发值，避障优先级高）
        """
        from weight_map import DynamicWeightMap
        
        weight_map = DynamicWeightMap(grid_map.width, grid_map.height)
        
        weight_map.apply_obstacle_proximity_weights(grid_map, max_distance=3)
        
        if semantics.open_areas:
            weight_map.mark_open_areas(semantics.open_areas)
        
        if semantics.passage_ways:
            weight_map.mark_narrow_passages(semantics.passage_ways)
        
        if semantics.bottlenecks:
            weight_map.mark_bottlenecks(semantics.bottlenecks)
        
        if semantics.dynamic_hotspots:
            weight_map.mark_dynamic_zones(semantics.dynamic_hotspots, radius=3)
        
        weight_map.apply_smooth_transition(iterations=2)
        
        generation_info = {
            'obstacle_density': semantics.obstacle_density,
            'obstacle_distribution': semantics.obstacle_distribution,
            'bottlenecks_count': len(semantics.bottlenecks),
            'dynamic_hotspots_count': len(semantics.dynamic_hotspots),
            'passages_count': len(semantics.passage_ways),
            'open_areas_count': len(semantics.open_areas),
            'recommended_heuristic': semantics.recommended_heuristic,
            'heuristic_weights': semantics.heuristic_weights.copy(),
            'global_path_hint': semantics.global_path_hint
        }
        weight_map.set_generation_info(generation_info)
        
        return weight_map
