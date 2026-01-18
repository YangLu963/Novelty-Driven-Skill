#!/usr/bin/env python3
"""
Day 7 阶段 II 执行脚本 - 增强版（集成B5-B7）
"""

import os
import sys
import time
import json

def main():
    print("🎯 Day 7 阶段 II 执行开始 - 增强版")
    print("目标: 5种Agent在8个零样本任务上的性能对比 + SOTA基线对比")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        # 添加src路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.join(current_dir, 'src')
        sys.path.insert(0, src_path)
        
        # 导入修复版本的实验运行器
        from src.day7.agent_experiment_runner import AgentExperimentRunner
        
        # 初始化实验运行器
        experiment_runner = AgentExperimentRunner()
        
        # 运行大规模实验
        print("\n🔬 开始大规模Agent性能实验...")
        
        # 运行原有实验
        experiment_results = experiment_runner.run_all_experiments()
        
        # 新增：SOTA基线对比实验
        print("\n🚀 开始SOTA基线对比实验...")
        print("=" * 50)
        
        try:
            from src.agents.sota_baseline import ReactReflexionAgent
            from src.config.multi_env_config import MultiEnvironmentConfig
            
            config_manager = MultiEnvironmentConfig()
            sota_results = {}
            
            # 测试不同配置的SOTA Agent
            agent_configs = [
                ("ReAct", {"use_reflexion": False}),
                ("Reflexion", {"use_reflexion": True}),
                ("Reflexion_MaxRetry", {"use_reflexion": True, "max_reflections": 5})
            ]
            
            for agent_name, config in agent_configs:
                print(f"   🧪 测试 {agent_name} Agent...")
                
                # 创建Agent
                agent = ReactReflexionAgent(**config)
                
                # 简化测试环境
                class TestEnv:
                    def reset(self):
                        return {"observation": "起始位置，需要完成复杂任务", "mission": "组合任务"}
                    
                    def step(self, action):
                        # 模拟环境响应
                        if "完成" in action or "success" in action:
                            return {"observation": "任务完成", "mission": ""}, 1.0, True, {}
                        else:
                            return {"observation": "继续执行", "mission": ""}, 0.1, False, {}
                
                env = TestEnv()
                
                # 运行测试
                if config["use_reflexion"]:
                    result = agent.run_episode_with_reflexion(env, "完成复杂组合任务")
                else:
                    result = agent.run_episode_with_react(env, "完成复杂组合任务")
                
                sota_results[agent_name] = {
                    "success": result["success"],
                    "steps": result["steps"],
                    "total_reward": result["total_reward"],
                    "reflections": len(agent.reflection_history) if hasattr(agent, 'reflection_history') else 0
                }
                
                print(f"      ✅ {agent_name}: 成功={result['success']}, 步数={result['steps']}, 反思={sota_results[agent_name]['reflections']}")
            
            # 保存SOTA结果
            output_dir = "data/day7_results"
            os.makedirs(os.path.join(output_dir, "sota_comparison"), exist_ok=True)
            with open(os.path.join(output_dir, "sota_comparison", "sota_baseline_results.json"), 'w') as f:
                json.dump(sota_results, f, indent=2)
                
        except Exception as e:
            print(f"   ⚠️  SOTA基线实验失败: {e}")
            import traceback
            traceback.print_exc()
        
        # 新增：鲁棒性测试
        print("\n🛡️  开始鲁棒性测试...")
        print("=" * 50)
        
        try:
            from src.environments.perturbation_simulator import PerturbationSimulator
            
            perturb_simulator = PerturbationSimulator()
            
            # 测试扰动统计
            robustness_stats = perturb_simulator.get_perturbation_stats()
            
            print("   📊 扰动模拟器统计:")
            for perturb_type, stats in robustness_stats.items():
                if perturb_type != "total_perturbations":
                    print(f"      • {perturb_type}: 概率={stats['rate']}, 触发={stats['count']}次")
            
            # 保存鲁棒性统计
            with open(os.path.join(output_dir, "sota_comparison", "robustness_stats.json"), 'w') as f:
                json.dump(robustness_stats, f, indent=2)
                
        except Exception as e:
            print(f"   ⚠️  鲁棒性测试失败: {e}")
        
        # 生成统计分析报告
        print("\n📊 生成统计分析报告...")
        statistical_report = experiment_runner.generate_statistical_report(experiment_results)
        
        # 整合SOTA结果到最终报告
        if 'sota_results' in locals():
            statistical_report['sota_comparison'] = sota_results
        
        execution_time = time.time() - start_time
        print(f"\n✅ 阶段 II 完成! 总耗时: {execution_time:.2f}秒")
        
        # 显示最终总结
        best_agent = statistical_report['performance_ranking'][0]
        print(f"\n🏆 最佳性能: {best_agent[0]} (成功率: {best_agent[1]:.1%})")
        
        # 显示SOTA对比结果
        if 'sota_results' in locals():
            print(f"\n🚀 SOTA基线对比:")
            for agent_name, result in sota_results.items():
                print(f"   • {agent_name}: 成功率={result['success']}, 步数={result['steps']}, 反思次数={result['reflections']}")
        
    except Exception as e:
        print(f"❌ 阶段 II 执行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()