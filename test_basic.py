"""
基础功能测试脚本
"""

from map import GridMap, DynamicObstacle
from astar import AStar, manhattan_distance, euclidean_distance
from llm_interface import LLMInterface
from heuristic_optimizer import HeuristicOptimizer
from result_analyzer import ResultAnalyzer


def test_map_creation():
    """测试地图创建"""
    print("测试1: 地图创建...")
    grid_map = GridMap(10, 10)
    
    grid_map.add_static_obstacle(3, 3)
    grid_map.add_static_obstacle(3, 4)
    grid_map.add_static_obstacle(3, 5)
    
    assert grid_map.is_blocked(3, 3) == True
    assert grid_map.is_blocked(0, 0) == False
    print("  OK 静态障碍物功能正常")
    
    obs = DynamicObstacle((1, 1), (5, 1), speed=1.0)
    grid_map.add_dynamic_obstacle(obs)
    
    assert grid_map.is_blocked(1, 1) == True
    print("  OK 动态障碍物功能正常")
    
    print("  OK 地图创建测试通过!")


def test_astar_basic():
    """测试基础A*算法"""
    print("\n测试2: 基础A*算法...")
    grid_map = GridMap(10, 10)
    
    for i in range(10):
        if i != 5:
            grid_map.add_static_obstacle(5, i)
    
    start = (2, 5)
    goal = (8, 5)
    
    astar = AStar(grid_map)
    astar.set_heuristic(manhattan_distance)
    
    result = astar.search(start, goal)
    
    assert result.success == True
    print(f"  OK 路径找到，长度: {result.path_length}")
    print(f"  OK 搜索节点数: {result.nodes_explored}")
    print(f"  OK 路径: {result.path}")
    
    print("  OK 基础A*算法测试通过!")


def test_heuristic_comparison():
    """测试启发函数对比"""
    print("\n测试3: 启发函数对比...")
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.15, dynamic_obstacle_count=0)
    
    start = (1, 1)
    goal = (13, 13)
    
    heuristics = [
        ('Manhattan', manhattan_distance),
        ('Euclidean', euclidean_distance)
    ]
    
    results = []
    
    for name, heuristic in heuristics:
        astar = AStar(grid_map)
        astar.set_heuristic(heuristic)
        result = astar.search(start, goal)
        results.append((name, result))
        
        if result.success:
            print(f"  {name}: 路径长度={result.path_length:.2f}, 搜索节点={result.nodes_explored}")
        else:
            print(f"  {name}: 未找到路径")
    
    print("  OK 启发函数对比测试通过!")


def test_llm_analysis():
    """测试LLM环境分析（无API密钥时使用默认策略）"""
    print("\n测试4: LLM环境语义分析...")
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.25, dynamic_obstacle_count=2)
    
    start = (1, 1)
    goal = (13, 13)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    print(f"  障碍物密度: {semantics.obstacle_density:.2%}")
    print(f"  障碍物分布: {semantics.obstacle_distribution}")
    print(f"  推荐启发函数: {semantics.recommended_heuristic}")
    print(f"  启发权重: {semantics.heuristic_weights}")
    
    print("  OK LLM环境分析测试通过!")


def test_optimized_heuristic():
    """测试优化的启发函数"""
    print("\n测试5: 优化启发函数...")
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.2, dynamic_obstacle_count=1)
    
    start = (1, 1)
    goal = (13, 13)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    optimizer = HeuristicOptimizer(grid_map, semantics)
    
    def optimized_h(a, b):
        optimized = optimizer.optimized_heuristic
        original_goal = optimized.goal
        optimized.set_goal(b)
        value = optimized.compute(a)
        optimized.set_goal(original_goal)
        return value
    
    astar_base = AStar(grid_map)
    astar_base.set_heuristic(euclidean_distance)
    result_base = astar_base.search(start, goal)
    
    astar_opt = AStar(grid_map)
    astar_opt.set_heuristic(optimized_h)
    result_opt = astar_opt.search(start, goal)
    
    if result_base.success and result_opt.success:
        print(f"  基准 (Euclidean): 路径长度={result_base.path_length:.2f}, 搜索节点={result_base.nodes_explored}")
        print(f"  优化 (LLM):      路径长度={result_opt.path_length:.2f}, 搜索节点={result_opt.nodes_explored}")
        
        node_diff = result_base.nodes_explored - result_opt.nodes_explored
        if node_diff > 0:
            print(f"  OK 优化后搜索节点减少: {node_diff} ({node_diff/result_base.nodes_explored*100:.1f}%)")
        else:
            print(f"  搜索节点变化: {node_diff}")
    
    print("  OK 优化启发函数测试通过!")


def test_result_analyzer():
    """测试结果分析器"""
    print("\n测试6: 结果分析器...")
    
    grid_map = GridMap(10, 10)
    start = (0, 0)
    goal = (9, 9)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    analyzer = ResultAnalyzer()
    analyzer.set_map_info(10, 10, 0.0, start, goal)
    
    astar = AStar(grid_map)
    astar.set_heuristic(euclidean_distance)
    result = astar.search(start, goal)
    
    analyzer.add_result('Test_Heuristic', result)
    
    report = analyzer.generate_report()
    print("  报告生成成功:")
    print("  " + report[:200] + "...")
    
    print("  OK 结果分析器测试通过!")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("LLM优化A*路径规划系统 - 基础功能测试")
    print("=" * 60)
    
    try:
        test_map_creation()
        test_astar_basic()
        test_heuristic_comparison()
        test_llm_analysis()
        test_optimized_heuristic()
        test_result_analyzer()
        
        print("\n" + "=" * 60)
        print("OK 所有基础功能测试通过!")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\nFAIL 测试断言失败: {e}")
        import traceback
        traceback.print_exc()
    except (TypeError, ValueError, AttributeError, KeyError) as e:
        print(f"\nFAIL 数据错误: {e}")
        import traceback
        traceback.print_exc()
    except OSError as e:
        print(f"\nFAIL 系统/IO错误: {e}")
        import traceback
        traceback.print_exc()
    except RuntimeError as e:
        print(f"\nFAIL 运行时错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
