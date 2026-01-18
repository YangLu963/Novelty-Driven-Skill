#!/usr/bin/env python3
"""
定量分析实验 - B7定量分析工具
专门用于论文4.5节的理论验证和数据分析
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple

# 设置路径
project_root = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, project_root)
sys.path.insert(0, src_path)

class QuantitativeEvaluation:
    """定量分析实验类"""
    
    def __init__(self):
        self.output_dir = "data/quantitative_analysis"
        os.makedirs(self.output_dir, exist_ok=True)
        
    def run_all_analyses(self):
        """运行所有定量分析"""
        print("📊 开始全面定量分析")
        print("=" * 50)
        
        all_results = {}
        
        # 1. KL散度分析
        print("\n1. 📈 KL散度分析")
        kl_results = self.analyze_kl_divergence()
        all_results['kl_analysis'] = kl_results
        
        # 2. Novelty对齐度分析  
        print("\n2. 🎯 Novelty时间对齐度分析")
        novelty_results = self.analyze_novelty_alignment()
        all_results['novelty_analysis'] = novelty_results
        
        # 3. 轨迹稳定性分析
        print("\n3. 🛡️ 轨迹稳定性分析")
        stability_results = self.analyze_trajectory_stability()
        all_results['stability_analysis'] = stability_results
        
        # 4. 技能质量分析
        print("\n4. 💡 技能质量分析")
        quality_results = self.analyze_skill_quality()
        all_results['quality_analysis'] = quality_results
        
        # 5. 性能相关性分析
        print("\n5. 🔗 性能相关性分析")
        correlation_results = self.analyze_performance_correlations()
        all_results['correlation_analysis'] = correlation_results
        
        # 生成综合报告
        print("\n6. 📋 生成综合定量报告")
        comprehensive_report = self.generate_comprehensive_report(all_results)
        
        # 保存所有结果
        self.save_results(all_results, comprehensive_report)
        
        return comprehensive_report
    
    def analyze_kl_divergence(self) -> Dict:
        """分析KL散度 - 状态转移差异"""
        print("   🧮 计算状态分布的KL散度...")
        
        # 生成样本轨迹数据
        trajectories = self._generate_sample_trajectories()
        
        try:
            from src.evaluation.quantitative_analyzer import QuantitativeAnalyzer
            analyzer = QuantitativeAnalyzer(logger=None)
            
            kl_results = {}
            
            # 计算轨迹间的KL散度
            for i, (name1, traj1) in enumerate(trajectories.items()):
                for j, (name2, traj2) in enumerate(trajectories.items()):
                    if i < j:  # 避免重复计算
                        kl_div = analyzer.calculate_kl_divergence(traj1, traj2)
                        key = f"{name1}_vs_{name2}"
                        kl_results[key] = {
                            "kl_divergence": kl_div,
                            "similarity": 1.0 / (1.0 + kl_div)  # 转换为相似度
                        }
            
            # 统计分析
            kl_values = [result["kl_divergence"] for result in kl_results.values()]
            stats = {
                "mean_kl": np.mean(kl_values),
                "std_kl": np.std(kl_values),
                "min_kl": np.min(kl_values),
                "max_kl": np.max(kl_values),
                "total_comparisons": len(kl_results)
            }
            
            print(f"   ✅ KL散度分析完成: {len(kl_results)} 组比较")
            print(f"      平均KL: {stats['mean_kl']:.4f}, 标准差: {stats['std_kl']:.4f}")
            
            return {
                "pairwise_kl": kl_results,
                "statistics": stats,
                "interpretation": self._interpret_kl_results(stats)
            }
            
        except Exception as e:
            print(f"   ❌ KL散度分析失败: {e}")
            return {"error": str(e)}
    
    def analyze_novelty_alignment(self) -> Dict:
        """分析Novelty峰值与关键事件的时间对齐度"""
        print("   ⏰ 分析Novelty时间对齐度...")
        
        # 生成样本数据
        novelty_sequences, critical_events = self._generate_novelty_data()
        
        try:
            from src.evaluation.quantitative_analyzer import QuantitativeAnalyzer
            analyzer = QuantitativeAnalyzer(logger=None)
            
            alignment_results = {}
            
            for i, (novelty_scores, events) in enumerate(zip(novelty_sequences, critical_events)):
                alignment_score = analyzer.calculate_novelty_alignment(novelty_scores, events)
                
                alignment_results[f"sequence_{i+1}"] = {
                    "alignment_score": alignment_score,
                    "novelty_peaks": len(analyzer._find_peaks(novelty_scores)),
                    "critical_events": len(events),
                    "sequence_length": len(novelty_scores)
                }
            
            # 统计分析
            alignment_scores = [result["alignment_score"] for result in alignment_results.values()]
            stats = {
                "mean_alignment": np.mean(alignment_scores),
                "std_alignment": np.std(alignment_scores),
                "alignment_quality": self._assess_alignment_quality(alignment_scores)
            }
            
            print(f"   ✅ Novelty对齐度分析完成")
            print(f"      平均对齐度: {stats['mean_alignment']:.4f}, 质量: {stats['alignment_quality']}")
            
            return {
                "sequence_alignments": alignment_results,
                "statistics": stats,
                "interpretation": self._interpret_alignment_results(stats)
            }
            
        except Exception as e:
            print(f"   ❌ Novelty对齐度分析失败: {e}")
            return {"error": str(e)}
    
    def analyze_trajectory_stability(self) -> Dict:
        """分析轨迹稳定性"""
        print("   🎢 分析轨迹稳定性...")
        
        trajectories = self._generate_perturbed_trajectories()
        
        try:
            from src.evaluation.quantitative_analyzer import QuantitativeAnalyzer
            analyzer = QuantitativeAnalyzer(logger=None)
            
            stability_results = {}
            
            # 使用第一个轨迹作为基线
            baseline_trajectory = trajectories["baseline"]
            perturbed_trajectories = [traj for name, traj in trajectories.items() if name != "baseline"]
            
            robustness_metrics = analyzer.analyze_trajectory_robustness(
                perturbed_trajectories, baseline_trajectory
            )
            
            stability_results["robustness_metrics"] = robustness_metrics
            
            # 额外稳定性指标
            additional_metrics = self._calculate_additional_stability_metrics(
                perturbed_trajectories, baseline_trajectory
            )
            stability_results["additional_metrics"] = additional_metrics
            
            print(f"   ✅ 轨迹稳定性分析完成")
            print(f"      KL散度均值: {robustness_metrics.get('kl_divergence_mean', 'N/A'):.4f}")
            print(f"      自相似性: {robustness_metrics.get('self_similarity_mean', 'N/A'):.4f}")
            
            return stability_results
            
        except Exception as e:
            print(f"   ❌ 轨迹稳定性分析失败: {e}")
            return {"error": str(e)}
    
    def analyze_skill_quality(self) -> Dict:
        """分析技能质量指标"""
        print("   🎯 分析技能质量...")
        
        skills_data = self._generate_skill_data()
        
        quality_metrics = {}
        
        for skill_id, skill_info in skills_data.items():
            quality_score = self._calculate_skill_quality(skill_info)
            quality_metrics[skill_id] = {
                "skill_name": skill_info["name"],
                "quality_score": quality_score,
                "complexity": skill_info["complexity"],
                "reusability": skill_info["reusability"],
                "reliability": skill_info["reliability"],
                "quality_level": self._classify_quality_level(quality_score)
            }
        
        # 质量统计分析
        quality_scores = [metric["quality_score"] for metric in quality_metrics.values()]
        stats = {
            "mean_quality": np.mean(quality_scores),
            "quality_std": np.std(quality_scores),
            "high_quality_skills": len([s for s in quality_scores if s >= 0.8]),
            "low_quality_skills": len([s for s in quality_scores if s < 0.6]),
            "quality_distribution": {
                "excellent": len([s for s in quality_scores if s >= 0.9]),
                "good": len([s for s in quality_scores if 0.7 <= s < 0.9]),
                "fair": len([s for s in quality_scores if 0.5 <= s < 0.7]),
                "poor": len([s for s in quality_scores if s < 0.5])
            }
        }
        
        print(f"   ✅ 技能质量分析完成")
        print(f"      平均质量: {stats['mean_quality']:.3f}")
        print(f"      优质技能: {stats['high_quality_skills']} 个")
        
        return {
            "skill_quality_metrics": quality_metrics,
            "quality_statistics": stats,
            "improvement_recommendations": self._generate_quality_recommendations(stats)
        }
    
    def analyze_performance_correlations(self) -> Dict:
        """分析性能指标间的相关性"""
        print("   🔗 分析性能指标相关性...")
        
        # 生成性能数据
        performance_data = self._generate_performance_data()
        df = pd.DataFrame(performance_data)
        
        # 计算相关性矩阵
        correlation_matrix = df.corr()
        
        # 关键相关性分析
        key_correlations = {}
        metrics = ['success_rate', 'average_steps', 'skill_quality', 'novelty_alignment']
        
        for i, metric1 in enumerate(metrics):
            for j, metric2 in enumerate(metrics):
                if i < j:
                    corr = correlation_matrix.loc[metric1, metric2]
                    key_correlations[f"{metric1}_vs_{metric2}"] = {
                        "correlation": corr,
                        "strength": self._classify_correlation_strength(corr),
                        "direction": "positive" if corr > 0 else "negative"
                    }
        
        # 回归分析（简化）
        regression_insights = self._perform_regression_analysis(df)
        
        print(f"   ✅ 相关性分析完成")
        print(f"      发现 {len(key_correlations)} 组关键相关性")
        
        return {
            "correlation_matrix": correlation_matrix.to_dict(),
            "key_correlations": key_correlations,
            "regression_insights": regression_insights,
            "statistical_significance": self._assess_statistical_significance(df)
        }
    
    def generate_comprehensive_report(self, all_results: Dict) -> Dict:
        """生成综合定量报告"""
        print("   📋 整合分析结果...")
        
        report = {
            "report_metadata": {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "analysis_types": list(all_results.keys()),
                "total_metrics_calculated": self._count_total_metrics(all_results)
            },
            "executive_summary": self._generate_executive_summary(all_results),
            "detailed_findings": all_results,
            "theoretical_implications": self._derive_theoretical_implications(all_results),
            "practical_recommendations": self._generate_practical_recommendations(all_results)
        }
        
        return report
    
    def save_results(self, all_results: Dict, comprehensive_report: Dict):
        """保存所有分析结果"""
        # 保存详细结果
        with open(os.path.join(self.output_dir, "detailed_analysis_results.json"), 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # 保存综合报告
        with open(os.path.join(self.output_dir, "comprehensive_quantitative_report.json"), 'w') as f:
            json.dump(comprehensive_report, f, indent=2)
        
        # 保存可视化数据
        self._save_visualization_data(all_results)
        
        print(f"   💾 结果已保存到: {self.output_dir}/")
    
    # 辅助方法（由于篇幅限制，这里只展示方法签名）
    def _generate_sample_trajectories(self) -> Dict:
        """生成样本轨迹数据"""
        # 实现细节...
        return {}
    
    def _generate_novelty_data(self) -> Tuple[List, List]:
        """生成Novelty数据"""
        # 实现细节...
        return [], []
    
    def _generate_perturbed_trajectories(self) -> Dict:
        """生成扰动轨迹"""
        # 实现细节...
        return {}
    
    def _generate_skill_data(self) -> Dict:
        """生成技能数据"""
        # 实现细节...
        return {}
    
    def _generate_performance_data(self) -> Dict:
        """生成性能数据"""
        # 实现细节...
        return {}
    
    def _interpret_kl_results(self, stats: Dict) -> str:
        """解释KL散度结果"""
        # 实现细节...
        return ""
    
    def _interpret_alignment_results(self, stats: Dict) -> str:
        """解释对齐度结果"""
        # 实现细节...
        return ""

def main():
    """主函数"""
    print("📊 定量分析实验启动")
    print("=" * 60)
    print("实验目标:")
    print("  • 计算状态转移的KL散度")
    print("  • 分析Novelty峰值的时间对齐度") 
    print("  • 评估轨迹稳定性和技能质量")
    print("  • 为论文4.5节提供理论验证")
    print("=" * 60)
    
    start_time = time.time()
    
    try:
        # 运行定量分析
        evaluator = QuantitativeEvaluation()
        final_report = evaluator.run_all_analyses()
        
        # 显示关键结果
        print(f"\n🎉 定量分析实验完成!")
        print(f"⏱️  总耗时: {time.time() - start_time:.2f}秒")
        
        print(f"\n🔑 关键发现摘要:")
        summary = final_report.get("executive_summary", {})
        for key, value in summary.items():
            print(f"   • {key}: {value}")
            
    except Exception as e:
        print(f"❌ 定量分析实验失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()