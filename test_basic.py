"""
基础功能测试脚本
测试新架构：LLM只做一次宏观分析 -> 生成CostMap -> A*使用CostMap快速搜索
"""

from map import GridMap, DynamicObstacle
from astar import AStar, manhattan_distance, euclidean_distance, chebyshev_distance
from llm_interface import LLMInterface
from cost_map import CostMap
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


def test_cost_map_basic():
    """测试代价地图基础功能"""
    print("\n测试3: 代价地图基础功能...")
    
    cost_map = CostMap(10, 10)
    
    assert cost_map.is_valid(0, 0) == True
    assert cost_map.is_valid(10, 10) == False
    print("  OK 坐标验证功能正常")
    
    assert cost_map.get_cost(5, 5) == CostMap.COST_FREE
    print("  OK 默认代价值正确")
    
    cost_map.set_cost(5, 5, 1.5)
    assert cost_map.get_cost(5, 5) == 1.5
    print("  OK 设置代价值功能正常")
    
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    count = cost_map.set_region_cost(positions, 2.0, 'high_cost_zone')
    assert count == 4
    assert cost_map.get_cost(1, 1) == 2.0
    print("  OK 区域代价设置功能正常")
    
    stats = cost_map.get_stats()
    assert stats['width'] == 10
    assert stats['height'] == 10
    assert stats['modified_cells'] == 5
    print("  OK 统计信息功能正常")
    
    print("  OK 代价地图基础功能测试通过!")


def test_cost_map_distance_transform():
    """测试代价地图距离变换（靠近障碍物代价增加）"""
    print("\n测试4: 代价地图距离变换...")
    
    grid_map = GridMap(10, 10)
    grid_map.add_static_obstacle(5, 5)
    
    cost_map = CostMap(10, 10)
    cost_map.apply_distance_transform(grid_map, max_distance=2)
    
    assert cost_map.get_cost(5, 5) == CostMap.COST_FREE
    
    near_cost = cost_map.get_cost(5, 6)
    assert near_cost > CostMap.COST_FREE
    print(f"  OK 障碍物附近代价增加: {near_cost}")
    
    far_cost = cost_map.get_cost(0, 0)
    assert far_cost == CostMap.COST_FREE
    print("  OK 远离障碍物代价保持默认")
    
    print("  OK 代价地图距离变换测试通过!")


def test_llm_analysis():
    """测试LLM环境分析（无API密钥时使用默认策略）"""
    print("\n测试5: LLM环境语义分析...")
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


def test_llm_generate_cost_map():
    """测试LLM生成代价地图（核心新功能）"""
    print("\n测试6: LLM生成代价地图 (核心新架构)...")
    
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.2, dynamic_obstacle_count=2)
    
    start = (1, 1)
    goal = (13, 13)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    cost_map = llm_interface.generate_cost_map(grid_map, semantics)
    
    assert cost_map.width == grid_map.width
    assert cost_map.height == grid_map.height
    print("  OK 代价地图尺寸匹配")
    
    stats = cost_map.get_stats()
    print(f"  平均代价值: {stats['avg_cost']:.3f}")
    print(f"  修改的格子数: {stats['modified_cells']} ({stats['modified_ratio']:.1%})")
    print(f"  最大代价值: {stats['max_cost']:.2f}")
    
    assert stats['modified_cells'] > 0
    print("  OK 代价地图包含修改的区域")
    
    gen_info = cost_map.get_generation_info()
    assert 'obstacle_density' in gen_info
    assert 'recommended_heuristic' in gen_info
    print("  OK 代价地图包含生成信息")
    
    print("  OK LLM生成代价地图测试通过!")


def test_astar_with_cost_map():
    """测试A*结合代价地图（核心新架构）"""
    print("\n测试7: A*结合代价地图 (核心新架构)...")
    
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.15, dynamic_obstacle_count=1)
    
    start = (1, 1)
    goal = (13, 13)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    cost_map = llm_interface.generate_cost_map(grid_map, semantics)
    
    print("\n  --- 对比测试: 基础A* vs 代价地图A* ---")
    
    astar_base = AStar(grid_map)
    astar_base.set_heuristic(euclidean_distance)
    result_base = astar_base.search(start, goal)
    
    astar_with_cost = AStar(grid_map, cost_map=cost_map)
    astar_with_cost.set_heuristic(euclidean_distance)
    result_with_cost = astar_with_cost.search(start, goal)
    
    if result_base.success:
        print(f"  基础A*: 路径长度={result_base.path_length:.2f}, 搜索节点={result_base.nodes_explored}")
    else:
        print("  基础A*: 未找到路径")
    
    if result_with_cost.success:
        print(f"  代价地图A*: 路径长度={result_with_cost.path_length:.2f}, 搜索节点={result_with_cost.nodes_explored}")
    else:
        print("  代价地图A*: 未找到路径")
    
    assert result_base.success == result_with_cost.success
    print("  OK 两种方法路径可达性一致")
    
    if result_base.success and result_with_cost.success:
        print(f"  路径长度差异: {abs(result_base.path_length - result_with_cost.path_length):.2f}")
        print(f"  搜索节点差异: {result_with_cost.nodes_explored - result_base.nodes_explored}")
    
    print("  OK A*结合代价地图测试通过!")


def test_result_analyzer():
    """测试结果分析器"""
    print("\n测试8: 结果分析器...")
    
    grid_map = GridMap(10, 10)
    start = (0, 0)
    goal = (9, 9)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    analyzer = ResultAnalyzer()
    analyzer.set_map_info(10, 10, semantics.obstacle_density, start, goal)
    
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
    print("LLM优化A*路径规划系统 - 基础功能测试 (代价地图模式)")
    print("=" * 60)
    
    try:
        test_map_creation()
        test_astar_basic()
        test_cost_map_basic()
        test_cost_map_distance_transform()
        test_llm_analysis()
        test_llm_generate_cost_map()
        test_astar_with_cost_map()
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
