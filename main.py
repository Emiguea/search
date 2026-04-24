"""
主程序入口
LLM优化的A*路径规划系统
采用代价地图方式：LLM只做一次宏观分析，生成静态代价地图
"""

import random
from typing import Tuple, Dict, Optional
from map import GridMap, DynamicObstacle
from astar import AStar, SearchResult, manhattan_distance, euclidean_distance, chebyshev_distance
from llm_interface import LLMInterface, EnvironmentSemantics
from cost_map import CostMap
from result_analyzer import ResultAnalyzer, format_path_for_display
from config import Config


def find_valid_start_goal(grid_map: GridMap) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """查找有效的起点和终点"""
    while True:
        start = (
            random.randint(0, grid_map.width // 4),
            random.randint(0, grid_map.height // 4)
        )
        if not grid_map.is_blocked(start[0], start[1]):
            break
    
    while True:
        goal = (
            random.randint(grid_map.width * 3 // 4, grid_map.width - 1),
            random.randint(grid_map.height * 3 // 4, grid_map.height - 1)
        )
        if not grid_map.is_blocked(goal[0], goal[1]) and goal != start:
            break
    
    return start, goal


def run_comparison(grid_map: GridMap, 
                    start: Tuple[int, int], 
                    goal: Tuple[int, int],
                    cost_map: Optional[CostMap] = None,
                    semantics: Optional[EnvironmentSemantics] = None) -> ResultAnalyzer:
    """
    运行对比测试
    对比：基础A* vs 代价地图优化的A*
    """
    analyzer = ResultAnalyzer()
    
    obstacle_density = 0.0
    if semantics:
        obstacle_density = semantics.obstacle_density
    else:
        obstacle_count = sum(row.count(1) for row in grid_map.grid)
        total_cells = grid_map.width * grid_map.height
        obstacle_density = obstacle_count / total_cells if total_cells > 0 else 0.0
    
    analyzer.set_map_info(
        grid_map.width,
        grid_map.height,
        obstacle_density,
        start,
        goal
    )
    
    heuristics_to_test = [
        ('Base_Manhattan', manhattan_distance, None),
        ('Base_Euclidean', euclidean_distance, None),
        ('Base_Chebyshev', chebyshev_distance, None),
    ]
    
    if cost_map is not None:
        heuristics_to_test.extend([
            ('CostMap_Manhattan', manhattan_distance, cost_map),
            ('CostMap_Euclidean', euclidean_distance, cost_map),
        ])
    
    print("\n" + "=" * 60)
    print("开始运行对比测试...")
    print("=" * 60)
    
    for name, heuristic, cm in heuristics_to_test:
        print(f"\n测试: {name}")
        if cm is not None:
            print("  (使用代价地图优化)")
        
        astar = AStar(grid_map, cost_map=cm)
        astar.set_heuristic(heuristic)
        
        result = astar.search(start, goal)
        
        if result.success:
            print(f"  OK 路径找到!")
            print(f"  路径长度: {result.path_length:.2f}")
            print(f"  搜索节点: {result.nodes_explored}")
            print(f"  耗时: {result.time_taken:.4f} 秒")
        else:
            print(f"  FAIL 未找到路径")
        
        additional_metrics = {}
        if cm is not None:
            stats = cm.get_stats()
            additional_metrics = {
                'cost_map_avg_cost': stats['avg_cost'],
                'cost_map_modified_cells': stats['modified_cells']
            }
        
        analyzer.add_result(name, result, additional_metrics)
    
    return analyzer


def create_sample_map() -> GridMap:
    """创建示例地图"""
    grid_map = GridMap(20, 20)
    
    wall_1 = [(5, y) for y in range(0, 15)]
    wall_2 = [(14, y) for y in range(5, 20)]
    wall_3 = [(x, 10) for x in range(8, 12)]
    
    for x, y in wall_1 + wall_2 + wall_3:
        grid_map.add_static_obstacle(x, y)
    
    obs1 = DynamicObstacle((2, 2), (2, 18), speed=1.0)
    obs2 = DynamicObstacle((17, 2), (17, 18), speed=0.8)
    
    grid_map.add_dynamic_obstacle(obs1)
    grid_map.add_dynamic_obstacle(obs2)
    
    grass_zone = [(x, y) for x in range(0, 5) for y in range(0, 5)]
    grid_map.add_semantic_zone('草地', grass_zone, cost_modifier=1.5)
    
    return grid_map


def main():
    """主函数"""
    print("=" * 60)
    print("LLM优化的A*路径规划系统 (代价地图模式)")
    print("=" * 60)
    print("\n工作原理:")
    print("1. LLM只做一次宏观环境分析")
    print("2. 生成静态的区域通行代价地图")
    print("3. A*使用代价地图 + 传统启发函数（曼哈顿/欧几里得）快速搜索")
    print("4. 对比：基础A* vs 代价地图优化的A*")
    print()
    
    print("请选择运行模式:")
    print("1. 预设示例地图测试")
    print("2. 随机地图测试")
    print("3. 自定义地图参数")
    
    choice = input("\n请输入选项 (1/2/3): ").strip()
    
    if choice == '1':
        print("\n正在生成预设示例地图...")
        grid_map = create_sample_map()
        start = (0, 0)
        goal = (19, 19)
    elif choice == '2':
        print("\n正在生成随机地图...")
        grid_map = GridMap(Config.GRID_WIDTH, Config.GRID_HEIGHT)
        grid_map.generate_random_map(Config.OBSTACLE_DENSITY, Config.DYNAMIC_OBSTACLE_COUNT)
        start, goal = find_valid_start_goal(grid_map)
    elif choice == '3':
        width = int(input("请输入地图宽度 (默认20): ") or "20")
        height = int(input("请输入地图高度 (默认20): ") or "20")
        density = float(input("请输入障碍物密度 (0-1, 默认0.2): ") or "0.2")
        dynamic_count = int(input("请输入动态障碍物数量 (默认3): ") or "3")
        
        print("\n正在生成自定义地图...")
        grid_map = GridMap(width, height)
        grid_map.generate_random_map(density, dynamic_count)
        start, goal = find_valid_start_goal(grid_map)
    else:
        print("无效选项，使用默认预设示例地图...")
        grid_map = create_sample_map()
        start = (0, 0)
        goal = (19, 19)
    
    print(f"\n起点: {start}")
    print(f"终点: {goal}")
    
    print("\n--- 初始地图 ---")
    grid_map.visualize(start=start, goal=goal)
    
    print("\n" + "=" * 60)
    print("步骤1: LLM环境语义分析 (仅一次)")
    print("=" * 60)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    print(f"\n环境分析结果:")
    print(f"  障碍物密度: {semantics.obstacle_density:.2%}")
    print(f"  障碍物分布: {semantics.obstacle_distribution}")
    print(f"  通道数量: {len(semantics.passage_ways)}")
    print(f"  瓶颈点数量: {len(semantics.bottlenecks)}")
    print(f"  动态热点数量: {len(semantics.dynamic_hotspots)}")
    print(f"  推荐启发函数: {semantics.recommended_heuristic}")
    
    print("\n" + "=" * 60)
    print("步骤2: 生成代价地图 (静态，预计算)")
    print("=" * 60)
    
    cost_map = llm_interface.generate_cost_map(grid_map, semantics)
    
    stats = cost_map.get_stats()
    print(f"\n代价地图统计:")
    print(f"  地图尺寸: {stats['width']} x {stats['height']}")
    print(f"  平均代价值: {stats['avg_cost']:.3f}")
    print(f"  最大代价值: {stats['max_cost']:.2f}")
    print(f"  修改的格子数: {stats['modified_cells']} ({stats['modified_ratio']:.1%})")
    print(f"  标记区域: {stats['regions']}")
    
    print("\n--- 代价地图可视化 ---")
    cost_map.visualize()
    
    analyzer = run_comparison(grid_map, start, goal, cost_map, semantics)
    
    print("\n" + "=" * 60)
    print("步骤3: 性能对比报告")
    print("=" * 60)
    
    report = analyzer.generate_report()
    print(report)
    
    print("\n" + "=" * 60)
    print("步骤4: 结果可视化")
    print("=" * 60)
    
    print("\n显示代价地图优化的路径 (CostMap_Euclidean):")
    costmap_result = None
    for cr in analyzer.comparison_results:
        if cr.heuristic_name == 'CostMap_Euclidean':
            costmap_result = cr.result
            break
    
    if costmap_result and costmap_result.success:
        print(f"\n路径: {format_path_for_display(costmap_result.path)}")
        print(f"路径长度: {costmap_result.path_length:.2f}")
        print(f"搜索节点数: {costmap_result.nodes_explored}")
        print("\n地图可视化:")
        grid_map.visualize(
            path=costmap_result.path,
            start=start,
            goal=goal,
            searched_nodes=costmap_result.searched_nodes
        )
    else:
        print("代价地图优化未能找到有效路径。")
    
    print("\n" + "=" * 60)
    print("步骤5: 保存结果")
    print("=" * 60)
    
    save_choice = input("\n是否保存结果到文件? (y/n): ").strip().lower()
    if save_choice == 'y':
        report_file, json_file = analyzer.save_to_file()
        print(f"\n报告已保存至: {report_file}")
        print(f"数据已保存至: {json_file}")
        
        visualize_choice = input("\n是否生成可视化对比图表? (y/n): ").strip().lower()
        if visualize_choice == 'y':
            analyzer.visualize_comparison()
    
    print("\n" + "=" * 60)
    print("程序执行完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
