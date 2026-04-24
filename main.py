"""
主程序入口
LLM优化的A*路径规划系统
"""

import random
from typing import Tuple, Dict, Callable
from map import GridMap, DynamicObstacle
from astar import AStar, SearchResult, manhattan_distance, euclidean_distance, chebyshev_distance
from llm_interface import LLMInterface, EnvironmentSemantics
from heuristic_optimizer import HeuristicOptimizer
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
                    semantics: EnvironmentSemantics) -> ResultAnalyzer:
    """运行对比测试"""
    analyzer = ResultAnalyzer()
    analyzer.set_map_info(
        grid_map.width,
        grid_map.height,
        semantics.obstacle_density,
        start,
        goal
    )
    
    heuristics: Dict[str, Callable] = {
        'Manhattan': manhattan_distance,
        'Euclidean': euclidean_distance,
        'Chebyshev': chebyshev_distance
    }
    
    optimizer = HeuristicOptimizer(grid_map, semantics)
    
    print("\n" + "=" * 60)
    print("开始运行对比测试...")
    print("=" * 60)
    
    for name, heuristic in heuristics.items():
        print(f"\n测试: {name} 启发函数")
        
        astar = AStar(grid_map)
        astar.set_heuristic(heuristic)
        
        result = astar.search(start, goal)
        
        if result.success:
            print(f"  ✓ 路径找到!")
            print(f"  路径长度: {result.path_length:.2f}")
            print(f"  搜索节点: {result.nodes_explored}")
            print(f"  耗时: {result.time_taken:.4f} 秒")
        else:
            print(f"  ✗ 未找到路径")
        
        analyzer.add_result(name, result)
    
    print(f"\n测试: LLM优化的启发函数")
    print(f"  推荐基础启发函数: {optimizer.get_base_heuristic_name()}")
    print(f"  权重配置: {optimizer.get_heuristic_weights()}")
    print(f"  路径提示: {optimizer.get_global_path_hint()}")
    
    def llm_heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        optimized = optimizer.optimized_heuristic
        original_goal = optimized.goal
        optimized.set_goal(b)
        value = optimized.compute(a)
        optimized.set_goal(original_goal)
        return value
    
    astar_llm = AStar(grid_map)
    astar_llm.set_heuristic(llm_heuristic)
    
    result_llm = astar_llm.search(start, goal)
    
    if result_llm.success:
        print(f"  ✓ 路径找到!")
        print(f"  路径长度: {result_llm.path_length:.2f}")
        print(f"  搜索节点: {result_llm.nodes_explored}")
        print(f"  耗时: {result_llm.time_taken:.4f} 秒")
    else:
        print(f"  ✗ 未找到路径")
    
    analyzer.add_result('LLM_Optimized', result_llm)
    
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
    print("LLM优化的A*路径规划系统")
    print("=" * 60)
    print("\n功能说明:")
    print("1. 基于A*启发式搜索算法实现基础路径规划")
    print("2. 通过LLM进行环境语义理解与全局推理")
    print("3. 利用LLM生成的环境特征描述优化启发函数")
    print("4. 支持静态障碍物地图与动态环境约束")
    print("5. 输出最优路径、搜索节点数及路径长度对比结果\n")
    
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
    print("步骤1: LLM环境语义分析")
    print("=" * 60)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    print(f"\n环境分析结果:")
    print(f"  障碍物密度: {semantics.obstacle_density:.2%}")
    print(f"  障碍物分布: {semantics.obstacle_distribution}")
    print(f"  通道数量: {len(semantics.passage_ways)}")
    print(f"  瓶颈点数量: {len(semantics.bottlenecks)}")
    print(f"  推荐启发函数: {semantics.recommended_heuristic}")
    print(f"  启发权重: {semantics.heuristic_weights}")
    if semantics.global_path_hint:
        print(f"  路径提示: {semantics.global_path_hint}")
    
    analyzer = run_comparison(grid_map, start, goal, semantics)
    
    print("\n" + "=" * 60)
    print("步骤2: 性能对比报告")
    print("=" * 60)
    
    report = analyzer.generate_report()
    print(report)
    
    print("\n" + "=" * 60)
    print("步骤3: 结果可视化")
    print("=" * 60)
    
    print("\n显示LLM优化启发函数找到的路径:")
    llm_result = None
    for cr in analyzer.comparison_results:
        if cr.heuristic_name == 'LLM_Optimized':
            llm_result = cr.result
            break
    
    if llm_result and llm_result.success:
        print(f"\n路径: {format_path_for_display(llm_result.path)}")
        print(f"路径长度: {llm_result.path_length:.2f}")
        print(f"搜索节点数: {llm_result.nodes_explored}")
        print("\n地图可视化:")
        grid_map.visualize(
            path=llm_result.path,
            start=start,
            goal=goal,
            searched_nodes=llm_result.searched_nodes
        )
    else:
        print("LLM优化启发函数未能找到有效路径。")
    
    print("\n" + "=" * 60)
    print("步骤4: 保存结果")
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
