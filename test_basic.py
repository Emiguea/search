"""
基础功能测试脚本
测试架构：
1. LLM只做一次宏观分析
2. 生成 CostMap（调整 g(n) 的实际移动代价）
3. 生成 WeightMap（调整 f(n) = g(n) + w(n) * h(n) 的启发权重）
4. A* 使用这些地图进行快速搜索
"""

from map import GridMap, DynamicObstacle
from astar import AStar, manhattan_distance, euclidean_distance, chebyshev_distance
from llm_interface import LLMInterface
from cost_map import CostMap
from weight_map import DynamicWeightMap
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


def test_weight_map_basic():
    """测试动态权重地图基础功能（核心新特性）"""
    print("\n测试5: 动态权重地图基础功能 (核心新特性)...")
    
    weight_map = DynamicWeightMap(10, 10)
    
    assert weight_map.is_valid(0, 0) == True
    assert weight_map.is_valid(10, 10) == False
    print("  OK 坐标验证功能正常")
    
    assert weight_map.get_weight(5, 5) == DynamicWeightMap.WEIGHT_DEFAULT
    print("  OK 默认权重值正确 (w=1.0)")
    
    weight_map.set_weight(5, 5, 1.5)
    assert weight_map.get_weight(5, 5) == 1.5
    print("  OK 设置权重值功能正常")
    
    weight_map.set_weight(5, 5, 0.3)
    assert weight_map.get_weight(5, 5) == 0.5
    print("  OK 权重值被限制在 [0.5, 3.0] 范围内")
    
    weight_map.set_weight(5, 5, 5.0)
    assert weight_map.get_weight(5, 5) == 3.0
    print("  OK 上限限制正常")
    
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    count = weight_map.set_region_weight(positions, 1.8, 'bottleneck_zone')
    assert count == 4
    assert weight_map.get_weight(1, 1) == 1.8
    print("  OK 区域权重设置功能正常")
    
    stats = weight_map.get_stats()
    assert stats['width'] == 10
    assert stats['height'] == 10
    assert stats['modified_cells'] == 5
    print("  OK 统计信息功能正常")
    
    print("  OK 动态权重地图基础功能测试通过!")


def test_weight_map_obstacle_proximity():
    """测试动态权重地图的障碍物邻近权重"""
    print("\n测试6: 动态权重地图-障碍物邻近权重...")
    
    grid_map = GridMap(10, 10)
    grid_map.add_static_obstacle(5, 5)
    
    weight_map = DynamicWeightMap(10, 10)
    weight_map.apply_obstacle_proximity_weights(grid_map, max_distance=3)
    
    far_weight = weight_map.get_weight(0, 0)
    assert far_weight == DynamicWeightMap.WEIGHT_DEFAULT
    print("  OK 远离障碍物权重保持默认 (w=1.0)")
    
    near_weight = weight_map.get_weight(5, 6)
    assert near_weight > DynamicWeightMap.WEIGHT_DEFAULT
    print(f"  OK 障碍物附近权重增加: {near_weight}")
    
    very_near_weight = weight_map.get_weight(5, 7)
    assert very_near_weight < near_weight
    print(f"  OK 距离越远权重越低: {very_near_weight}")
    
    print("  OK 动态权重地图-障碍物邻近权重测试通过!")


def test_weight_map_smooth_transition():
    """测试动态权重地图的平滑过渡"""
    print("\n测试7: 动态权重地图-平滑过渡...")
    
    weight_map = DynamicWeightMap(10, 10)
    
    weight_map.set_weight(0, 0, 2.0)
    weight_map.set_weight(9, 9, 0.7)
    
    weight_map.apply_smooth_transition(iterations=3)
    
    w00 = weight_map.get_weight(0, 0)
    w99 = weight_map.get_weight(9, 9)
    
    assert w00 < 2.0
    assert w99 > 0.7
    print(f"  OK 平滑过渡后权重变化: (0,0)={w00:.2f}, (9,9)={w99:.2f}")
    
    print("  OK 动态权重地图-平滑过渡测试通过!")


def test_llm_analysis():
    """测试LLM环境分析"""
    print("\n测试8: LLM环境语义分析...")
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


def test_llm_generate_cost_and_weight_maps():
    """测试LLM生成代价地图和权重地图"""
    print("\n测试9: LLM生成代价地图和权重地图...")
    
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.2, dynamic_obstacle_count=2)
    
    start = (1, 1)
    goal = (13, 13)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    
    print("\n  --- 生成代价地图 (影响 g(n)) ---")
    cost_map = llm_interface.generate_cost_map(grid_map, semantics)
    cost_stats = cost_map.get_stats()
    print(f"    平均代价值: {cost_stats['avg_cost']:.3f}")
    print(f"    修改的格子数: {cost_stats['modified_cells']} ({cost_stats['modified_ratio']:.1%})")
    
    print("\n  --- 生成权重地图 (影响 w(n)) ---")
    weight_map = llm_interface.generate_weight_map(grid_map, semantics)
    weight_stats = weight_map.get_stats()
    print(f"    平均权重值: {weight_stats['avg_weight']:.3f}")
    print(f"    低权重区域 (w<1): {weight_stats['low_weight_cells']} 格")
    print(f"    高权重区域 (w>1): {weight_stats['high_weight_cells']} 格")
    
    assert cost_map.width == grid_map.width
    assert weight_map.width == grid_map.width
    print("  OK 地图尺寸匹配")
    
    assert cost_stats['modified_cells'] > 0
    assert weight_stats['modified_cells'] > 0
    print("  OK 地图包含修改的区域")
    
    print("  OK LLM生成代价地图和权重地图测试通过!")


def test_astar_with_weight_map():
    """测试A*结合动态权重地图（核心新特性）"""
    print("\n测试10: A*结合动态权重地图 (核心新特性: f(n)=g(n)+w(n)*h(n))...")
    
    grid_map = GridMap(15, 15)
    grid_map.generate_random_map(obstacle_density=0.15, dynamic_obstacle_count=1)
    
    start = (1, 1)
    goal = (13, 13)
    
    llm_interface = LLMInterface()
    semantics = llm_interface.analyze_environment(grid_map, start, goal)
    cost_map = llm_interface.generate_cost_map(grid_map, semantics)
    weight_map = llm_interface.generate_weight_map(grid_map, semantics)
    
    print("\n  --- 对比测试 ---")
    print("  对比四种配置:")
    print("    1. 标准A*: f(n) = g(n) + h(n)")
    print("    2. CostMap优化: 调整 g(n) 的实际移动代价")
    print("    3. WeightMap优化: f(n) = g(n) + w(n) * h(n)")
    print("    4. CostMap + WeightMap 双重优化")
    
    configs = [
        ("标准A*", None, None),
        ("CostMap", cost_map, None),
        ("WeightMap", None, weight_map),
        ("CostMap+WeightMap", cost_map, weight_map),
    ]
    
    results = []
    
    for name, cm, wm in configs:
        astar = AStar(grid_map, cost_map=cm, weight_map=wm)
        astar.set_heuristic(euclidean_distance)
        result = astar.search(start, goal)
        results.append((name, result))
        
        if result.success:
            print(f"\n  {name}:")
            print(f"    路径长度: {result.path_length:.2f}")
            print(f"    搜索节点数: {result.nodes_explored}")
            print(f"    耗时: {result.time_taken:.4f}秒")
        else:
            print(f"\n  {name}: 未找到路径")
    
    print("\n  --- 结果分析 ---")
    
    base_nodes = None
    base_length = None
    
    for name, result in results:
        if name == "标准A*" and result.success:
            base_nodes = result.nodes_explored
            base_length = result.path_length
            break
    
    if base_nodes and base_length:
        for name, result in results:
            if result.success and name != "标准A*":
                node_change = (result.nodes_explored - base_nodes) / base_nodes * 100
                length_change = (result.path_length - base_length) / base_length * 100
                print(f"  {name}: 搜索节点 {node_change:+.2f}%, 路径长度 {length_change:+.2f}%")
    
    print("  OK A*结合动态权重地图测试通过!")


def test_result_analyzer():
    """测试结果分析器"""
    print("\n测试11: 结果分析器...")
    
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
    print("=" * 70)
    print("LLM优化A*路径规划系统 - 基础功能测试")
    print("核心特性: f(n) = g(n) + w(n) * h(n)")
    print("=" * 70)
    
    try:
        test_map_creation()
        test_astar_basic()
        test_cost_map_basic()
        test_cost_map_distance_transform()
        test_weight_map_basic()
        test_weight_map_obstacle_proximity()
        test_weight_map_smooth_transition()
        test_llm_analysis()
        test_llm_generate_cost_and_weight_maps()
        test_astar_with_weight_map()
        test_result_analyzer()
        
        print("\n" + "=" * 70)
        print("OK 所有基础功能测试通过!")
        print("=" * 70)
        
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
