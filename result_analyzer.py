"""
结果分析和对比模块
用于比较不同启发函数的性能
"""

import matplotlib
matplotlib.use('Agg')

import os
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from astar import SearchResult
from config import Config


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


class ResultAnalyzer:
    """结果分析器"""
    
    def __init__(self):
        self.comparison_results: List[ComparisonResult] = []
        self.start_pos: Tuple[int, int] = (0, 0)
        self.goal_pos: Tuple[int, int] = (0, 0)
        self.map_info: Dict = {}
    
    def set_map_info(self, width: int, height: int, 
                     obstacle_density: float, 
                     start: Tuple[int, int], 
                     goal: Tuple[int, int]):
        """设置地图信息"""
        self.map_info = {
            'width': width,
            'height': height,
            'obstacle_density': obstacle_density
        }
        self.start_pos = start
        self.goal_pos = goal
    
    def add_result(self, heuristic_name: str, result: SearchResult, 
                   additional_metrics: Dict = None):
        """添加对比结果"""
        comp_result = ComparisonResult()
        comp_result.heuristic_name = heuristic_name
        comp_result.result = result
        
        if additional_metrics:
            comp_result.metrics = additional_metrics
        
        self.comparison_results.append(comp_result)
    
    def generate_report(self) -> str:
        """生成文本报告"""
        report = []
        report.append("=" * 60)
        report.append("A*路径规划算法性能对比报告")
        report.append("=" * 60)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        report.append("--- 地图信息 ---")
        report.append(f"地图尺寸: {self.map_info.get('width', 0)} x {self.map_info.get('height', 0)}")
        report.append(f"障碍物密度: {self.map_info.get('obstacle_density', 0):.2%}")
        report.append(f"起点: {self.start_pos}")
        report.append(f"终点: {self.goal_pos}")
        report.append("")
        report.append("--- 性能对比 ---")
        
        headers = ["启发函数", "是否成功", "路径长度", "搜索节点", "耗时(秒)"]
        report.append(f"{headers[0]:<15} {headers[1]:<10} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
        report.append("-" * 60)
        
        for cr in self.comparison_results:
            result = cr.result
            if result:
                success_str = "成功" if result.success else "失败"
                path_len = f"{result.path_length:.2f}" if result.success else "N/A"
                report.append(
                    f"{cr.heuristic_name:<15} {success_str:<10} {path_len:<12} "
                    f"{result.nodes_explored:<10} {result.time_taken:.4f}"
                )
        
        report.append("")
        report.append("--- 详细分析 ---")
        
        successful_results = [cr for cr in self.comparison_results if cr.result and cr.result.success]
        
        if successful_results:
            best_by_nodes = min(successful_results, 
                               key=lambda x: x.result.nodes_explored)
            best_by_length = min(successful_results, 
                                key=lambda x: x.result.path_length)
            best_by_time = min(successful_results, 
                              key=lambda x: x.result.time_taken)
            
            report.append(f"最少搜索节点: {best_by_nodes.heuristic_name} ({best_by_nodes.result.nodes_explored} 个)")
            report.append(f"最短路径长度: {best_by_length.heuristic_name} ({best_by_length.result.path_length:.2f})")
            report.append(f"最快搜索时间: {best_by_time.heuristic_name} ({best_by_time.result.time_taken:.4f} 秒)")
            report.append("")
            
            llm_result = next((cr for cr in successful_results if 'llm' in cr.heuristic_name.lower()), None)
            if llm_result:
                base_results = [cr for cr in successful_results if 'llm' not in cr.heuristic_name.lower()]
                if base_results:
                    avg_base_nodes = sum(cr.result.nodes_explored for cr in base_results) / len(base_results)
                    avg_base_length = sum(cr.result.path_length for cr in base_results) / len(base_results)
                    
                    node_improvement = (avg_base_nodes - llm_result.result.nodes_explored) / avg_base_nodes * 100
                    length_improvement = (avg_base_length - llm_result.result.path_length) / avg_base_length * 100
                    
                    report.append("--- LLM优化效果分析 ---")
                    report.append(f"对比基准启发函数平均:")
                    report.append(f"  搜索节点减少: {node_improvement:+.2f}%")
                    report.append(f"  路径长度变化: {length_improvement:+.2f}%")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def generate_comparison_table(self) -> Dict:
        """生成对比表格数据"""
        table_data = {
            'map_info': self.map_info,
            'start': self.start_pos,
            'goal': self.goal_pos,
            'results': []
        }
        
        for cr in self.comparison_results:
            table_data['results'].append(cr.to_dict())
        
        return table_data
    
    def save_to_file(self, directory: str = None) -> Tuple[str, str]:
        """保存结果到文件"""
        if directory is None:
            directory = Config.OUTPUT_DIR
        
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        report_filename = os.path.join(directory, f"comparison_report_{timestamp}.txt")
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(self.generate_report())
        
        json_filename = os.path.join(directory, f"comparison_data_{timestamp}.json")
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(self.generate_comparison_table(), f, indent=2, ensure_ascii=False)
        
        return report_filename, json_filename
    
    def visualize_comparison(self):
        """可视化对比结果"""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            heuristic_names = [cr.heuristic_name for cr in self.comparison_results]
            colors = plt.cm.Set3(np.linspace(0, 1, len(heuristic_names)))
            
            ax1 = axes[0]
            nodes_explored = [cr.result.nodes_explored if cr.result else 0 
                             for cr in self.comparison_results]
            bars1 = ax1.bar(heuristic_names, nodes_explored, color=colors)
            ax1.set_title('搜索节点数对比')
            ax1.set_ylabel('节点数量')
            ax1.tick_params(axis='x', rotation=45)
            
            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom')
            
            ax2 = axes[1]
            path_lengths = [cr.result.path_length if cr.result and cr.result.success else 0 
                           for cr in self.comparison_results]
            bars2 = ax2.bar(heuristic_names, path_lengths, color=colors)
            ax2.set_title('路径长度对比')
            ax2.set_ylabel('长度')
            ax2.tick_params(axis='x', rotation=45)
            
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}',
                        ha='center', va='bottom')
            
            ax3 = axes[2]
            times_taken = [cr.result.time_taken if cr.result else 0 
                          for cr in self.comparison_results]
            bars3 = ax3.bar(heuristic_names, times_taken, color=colors)
            ax3.set_title('搜索时间对比')
            ax3.set_ylabel('时间 (秒)')
            ax3.tick_params(axis='x', rotation=45)
            
            for bar in bars3:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom')
            
            plt.tight_layout()
            
            if not os.path.exists(Config.OUTPUT_DIR):
                os.makedirs(Config.OUTPUT_DIR)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            plot_filename = os.path.join(Config.OUTPUT_DIR, f"comparison_plot_{timestamp}.png")
            plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
            print(f"\n对比图表已保存至: {plot_filename}")
            
            plt.close(fig)
            
        except ImportError as e:
            print(f"matplotlib未安装，无法生成可视化图表。请运行: pip install matplotlib")
            print(f"详细错误: {e}")
        except OSError as e:
            print(f"文件操作出错: {e}")
        except (ValueError, TypeError, RuntimeError) as e:
            print(f"绘图过程中出错: {e}")


def format_path_for_display(path: List[Tuple[int, int]], max_display: int = 10) -> str:
    """格式化路径用于显示"""
    if not path:
        return "无路径"
    
    if len(path) <= max_display:
        return " → ".join([f"({p[0]},{p[1]})" for p in path])
    else:
        first_part = " → ".join([f"({p[0]},{p[1]})" for p in path[:max_display//2]])
        last_part = " → ".join([f"({p[0]},{p[1]})" for p in path[-max_display//2:]])
        return f"{first_part} → ... → {last_part}"
