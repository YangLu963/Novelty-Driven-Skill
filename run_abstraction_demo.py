"""
Day 4 技能抽象演示 - 增强版（集成B7定量分析）
"""

import os
import sys
import json
import re
from datetime import datetime
from typing import List, Dict, Any, Optional
import numpy as np

# 设置路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
sys.path.insert(0, os.path.join(current_dir, 'src'))

print(f"🔧 工作目录: {current_dir}")

# 原有PESStructure、AbstractionPromptEngine等类保持不变...
# 只展示新增和修改的部分

class EnhancedAbstractionManager:
    """增强版抽象管理器 - 集成定量分析"""
    
    def __init__(self, llm_wrapper, skill_graph):
        self.llm = llm_wrapper
        self.skill_graph = skill_graph
        self.prompt_engine = AbstractionPromptEngine()
        self.abstraction_sessions = 0
        self.successful_abstractions = 0
        
        # 新增：定量分析器
        try:
            from src.evaluation.quantitative_analyzer import QuantitativeAnalyzer
            self.quantitative_analyzer = QuantitativeAnalyzer(logger=None)
            print("   ✅ 定量分析器集成成功")
        except Exception as e:
            print(f"   ⚠️  定量分析器集成失败: {e}")
            self.quantitative_analyzer = None
    
    def abstract_from_segmentation(self, segmentation_result: Dict) -> Dict[str, Any]:
        """从分割结果进行技能抽象 - 增强版"""
        self.abstraction_sessions += 1
        
        print(f"   🔍 抽象化轨迹 {segmentation_result.get('trajectory_id', '未知')}...")
        
        abstracted_skills = []
        skill_quality_metrics = []
        
        for segment in segmentation_result.get('sub_trajectories', []):
            # 构建抽象提示
            prompt = self.prompt_engine.build_pes_prompt(segment)
            
            # 调用LLM获取P-E-S结构
            llm_response = self.llm.generate_response(prompt)
            
            # 解析响应
            pes_structure = self.prompt_engine.parse_llm_response(llm_response)
            
            if pes_structure:
                # 新增：技能质量评估
                quality_score = self._evaluate_skill_quality(pes_structure, segment)
                skill_quality_metrics.append(quality_score)
                
                # 检查是否已有相似技能
                existing_skill_id = self.skill_graph.find_similar_skill(pes_structure)
                
                if existing_skill_id:
                    # 更新现有技能
                    self.skill_graph.update_skill_usage(existing_skill_id)
                    skill_info = {
                        'skill_id': existing_skill_id,
                        'skill_name': self.skill_graph.skills[existing_skill_id]['skill_name'],
                        'is_new': False,
                        'pes_structure': pes_structure.to_dict(),
                        'quality_score': quality_score
                    }
                    print(f"      🔄 更新现有技能: {skill_info['skill_name']} (质量: {quality_score:.2f})")
                else:
                    # 创建新技能
                    skill_name = self._generate_skill_name(pes_structure)
                    new_skill_id = self.skill_graph.add_skill(pes_structure, skill_name)
                    skill_info = {
                        'skill_id': new_skill_id,
                        'skill_name': skill_name,
                        'is_new': True,
                        'pes_structure': pes_structure.to_dict(),
                        'quality_score': quality_score
                    }
                    self.successful_abstractions += 1
                    print(f"      🆕 新技能: {skill_name} (质量: {quality_score:.2f})")
                
                abstracted_skills.append(skill_info)
            else:
                print(f"      ⚠️  无法解析P-E-S结构")
        
        # 新增：生成定量分析报告
        quantitative_analysis = self._generate_quantitative_analysis(abstracted_skills, skill_quality_metrics)
        
        return {
            'trajectory_id': segmentation_result.get('trajectory_id'),
            'abstracted_skills': abstracted_skills,
            'total_segments': len(segmentation_result.get('sub_trajectories', [])),
            'successful_abstractions': len(abstracted_skills),
            'quantitative_analysis': quantitative_analysis,
            'average_quality_score': np.mean(skill_quality_metrics) if skill_quality_metrics else 0.0
        }
    
    def _evaluate_skill_quality(self, pes_structure: PESStructure, segment: Dict) -> float:
        """评估技能质量"""
        # 简化的质量评估逻辑
        quality_factors = []
        
        # 1. 前提条件完整性
        preconditions = pes_structure.precondition
        precondition_score = len(preconditions.get('required_states', [])) + len(preconditions.get('required_objects', []))
        quality_factors.append(min(precondition_score / 5.0, 1.0))
        
        # 2. 执行过程清晰度
        execution = pes_structure.execution
        execution_score = len(execution.get('primary_actions', [])) + len(execution.get('action_sequence', []))
        quality_factors.append(min(execution_score / 8.0, 1.0))
        
        # 3. 成功条件明确性
        success_cond = pes_structure.success_condition
        success_score = len(success_cond.get('achieved_states', [])) + len(success_cond.get('completion_signals', []))
        quality_factors.append(min(success_score / 4.0, 1.0))
        
        # 4. 轨迹长度适应性
        segment_length = len(segment.get('steps', []))
        length_score = 1.0 if 3 <= segment_length <= 10 else 0.5
        quality_factors.append(length_score)
        
        return np.mean(quality_factors)
    
    def _generate_quantitative_analysis(self, skills: List[Dict], quality_metrics: List[float]) -> Dict:
        """生成定量分析报告"""
        if not self.quantitative_analyzer:
            return {}
        
        analysis = {
            'total_skills_analyzed': len(skills),
            'quality_statistics': {
                'mean': np.mean(quality_metrics) if quality_metrics else 0,
                'std': np.std(quality_metrics) if quality_metrics else 0,
                'min': min(quality_metrics) if quality_metrics else 0,
                'max': max(quality_metrics) if quality_metrics else 0
            },
            'skill_type_breakdown': {},
            'abstraction_efficiency': len(skills) / self.abstraction_sessions if self.abstraction_sessions > 0 else 0
        }
        
        # 分析技能类型
        for skill in skills:
            skill_type = "新技能" if skill['is_new'] else "现有技能"
            if skill_type not in analysis['skill_type_breakdown']:
                analysis['skill_type_breakdown'][skill_type] = 0
            analysis['skill_type_breakdown'][skill_type] += 1
        
        return analysis

def main():
    """主演示函数 - 增强版"""
    print("🎯 Day 4 技能抽象系统演示 - 增强版")
    print("=" * 60)
    print("实施目标:")
    print("  • 设计强约束Prompt，输入轨迹片段")
    print("  • LLM输出严格JSON格式的P-E-S模块") 
    print("  • 实现记忆更新逻辑：新技能插入技能图")
    print("  • 集成定量分析：技能质量评估")
    print("=" * 60)
    
    try:
        # 1. 初始化系统组件
        print("\n1. 🔧 初始化抽象系统...")
        llm = MockLLMWrapper()
        skill_graph = SkillGraph()
        abstraction_manager = EnhancedAbstractionManager(llm, skill_graph)  # 使用增强版管理器
        
        print("   ✅ LLM包装器就绪")
        print("   ✅ 技能图初始化完成")
        print("   ✅ 增强版抽象管理器就绪")
        
        # 2. 加载样本分割结果
        print("\n2. 📥 加载轨迹分割结果...")
        segmentation_results = create_sample_segmentation_results()
        print(f"   ✅ 加载 {len(segmentation_results)} 条分割轨迹")
        
        # 3. 执行技能抽象
        print("\n3. 🎨 执行P-E-S抽象生成...")
        all_abstraction_results = []
        all_quality_scores = []
        
        for i, segmentation_result in enumerate(segmentation_results):
            print(f"\n   📋 处理轨迹 {i+1}: {segmentation_result['trajectory_id']}")
            
            abstraction_result = abstraction_manager.abstract_from_segmentation(segmentation_result)
            all_abstraction_results.append(abstraction_result)
            all_quality_scores.append(abstraction_result['average_quality_score'])
            
            # 显示抽象结果和质量分数
            for skill_info in abstraction_result['abstracted_skills']:
                status = "🆕 新技能" if skill_info['is_new'] else "🔄 更新技能"
                print(f"      {status}: {skill_info['skill_name']} (质量: {skill_info['quality_score']:.2f})")
        
        # 4. 生成增强版报告
        print("\n4. 📊 生成增强版抽象报告...")
        report = abstraction_manager.get_abstraction_report()
        
        # 添加定量分析结果
        if all_abstraction_results and 'quantitative_analysis' in all_abstraction_results[0]:
            quantitative_summary = all_abstraction_results[0]['quantitative_analysis']
            report['quantitative_summary'] = quantitative_summary
        
        print(f"\n🎉 Day 4 技能抽象完成!")
        print(f"📈 最终统计:")
        print(f"   • 抽象会话: {report['total_abstraction_sessions']}")
        print(f"   • 新学技能: {report['total_new_skills_learned']}")
        print(f"   • 抽象成功率: {report['success_rate']:.1%}")
        print(f"   • 技能图规模: {report['current_skill_graph_stats']['total_skills']} 技能")
        print(f"   • 平均技能质量: {np.mean(all_quality_scores):.2f}" if all_quality_scores else "   • 平均技能质量: N/A")
        
        # 5. 显示技能库详情和质量分析
        print(f"\n5. 💡 技能库详情与质量分析:")
        for skill_id, skill_data in skill_graph.skills.items():
            # 查找对应的质量分数
            quality_score = "N/A"
            for result in all_abstraction_results:
                for skill in result.get('abstracted_skills', []):
                    if skill['skill_id'] == skill_id:
                        quality_score = skill.get('quality_score', 'N/A')
                        break
            
            print(f"   🔧 {skill_data['skill_name']} ({skill_id})")
            print(f"      使用次数: {skill_data['usage_count']}")
            print(f"      成功率: {skill_data['success_rate']:.1%}")
            print(f"      质量分数: {quality_score}")
        
        # 6. 保存增强版技能库
        print(f"\n6. 💾 保存增强版技能图...")
        skill_data = {
            'skills': skill_graph.skills,
            'relationships': skill_graph.relationships,
            'metadata': report,
            'quality_analysis': {
                'average_quality': np.mean(all_quality_scores) if all_quality_scores else 0,
                'quality_scores': all_quality_scores,
                'quantitative_metrics': quantitative_summary if 'quantitative_summary' in locals() else {}
            }
        }
        
        os.makedirs('data/day4_results', exist_ok=True)
        with open('data/day4_results/enhanced_skill_graph.json', 'w', encoding='utf-8') as f:
            json.dump(skill_data, f, ensure_ascii=False, indent=2)
        
        print(f"   ✅ 增强版技能图已保存到 data/day4_results/enhanced_skill_graph.json")
        print(f"\n🚀 增强版技能抽象系统就绪，支持定量分析和质量评估!")
        
    except Exception as e:
        print(f"❌ 演示失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()