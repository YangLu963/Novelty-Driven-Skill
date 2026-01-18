#!/usr/bin/env python3
"""
Day 7 阶段 I 执行脚本 - 增强版
构建5个技能库并进行质量统计，集成多环境支持
"""

import os
import sys
import time
import json

def main():
    print("🎯 Day 7 阶段 I 执行开始 - 增强版")
    print("目标: 构建5个不同探索机制的技能库 + 多环境适配")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        # 添加src路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.join(current_dir, 'src')
        sys.path.insert(0, src_path)
        
        # 导入多环境配置
        from src.config.multi_env_config import MultiEnvironmentConfig
        
        # 显示可用环境
        config_manager = MultiEnvironmentConfig()
        print("\n🌍 可用环境配置:")
        for env_name in config_manager.config["environments"].keys():
            env_config = config_manager.get_environment_config(env_name)
            tasks = config_manager.get_task_list(env_name)
            print(f"   • {env_name}: {len(tasks)} 个任务")
        
        # 导入并运行技能库构建器
        from day7.skill_library_builder import SkillLibraryBuilder
        
        # 初始化构建器
        trajectories_file = "data/day6_training/high_quality_training_trajectories.json"
        builder = SkillLibraryBuilder(trajectories_file)
        
        # 构建5个技能库
        print("\n📚 开始构建5个技能库...")
        print("=" * 50)
        
        libraries = builder.build_all_libraries()
        
        # 生成质量统计
        print("\n📊 开始质量统计分析...")
        print("=" * 50)
        
        quality_stats = builder.analyze_skill_quality(libraries)
        
        # 新增：环境适配分析
        print("\n🔄 环境适配分析...")
        print("=" * 50)
        
        try:
            from src.environments.environment_adapters import EnvironmentAdapterFactory
            
            # 测试不同环境的适配器
            test_environments = ["minigrid", "alfworld", "babyai"]
            adapter_results = {}
            
            for env_name in test_environments:
                try:
                    adapter = EnvironmentAdapterFactory.create_adapter(env_name)
                    test_state = {"observation": "测试状态", "mission": "测试任务"}
                    observation = adapter.get_state_representation(test_state)
                    
                    adapter_results[env_name] = {
                        "status": "成功",
                        "observation_length": len(observation),
                        "sample_observation": observation[:100] + "..." if len(observation) > 100 else observation
                    }
                    print(f"   ✅ {env_name} 适配器: 正常")
                    
                except Exception as e:
                    adapter_results[env_name] = {
                        "status": f"失败: {str(e)}",
                        "observation_length": 0,
                        "sample_observation": ""
                    }
                    print(f"   ❌ {env_name} 适配器: {e}")
            
            # 保存适配器测试结果
            output_dir = "data/day7_results"
            os.makedirs(os.path.join(output_dir, "environment_adapters"), exist_ok=True)
            with open(os.path.join(output_dir, "environment_adapters", "adapter_test_results.json"), 'w') as f:
                json.dump(adapter_results, f, indent=2)
                
        except Exception as e:
            print(f"   ⚠️  环境适配分析失败: {e}")
        
        execution_time = time.time() - start_time
        print(f"\n✅ 阶段 I 完成! 总耗时: {execution_time:.2f}秒")
        
        # 检查输出文件
        output_dir = "data/day7_results"
        expected_files = [
            "DB_Novelty.json", "DB_Reward.json", "DB_Fixed.json",
            "DB_Entropy.json", "DB_Hybrid.json", "skill_quality_stats.csv",
            "environment_adapters/adapter_test_results.json"
        ]
        
        print(f"\n📁 检查生成文件:")
        for filename in expected_files:
            if "DB_" in filename:
                filepath = os.path.join(output_dir, "skill_libraries", filename)
            elif "environment_adapters" in filename:
                filepath = os.path.join(output_dir, filename)
            else:
                filepath = os.path.join(output_dir, "quality_stats", filename)
                
            if os.path.exists(filepath):
                print(f"   ✅ {filename}")
            else:
                print(f"   ❌ {filename} (缺失)")
                
    except Exception as e:
        print(f"❌ 阶段 I 执行失败: {e}")
        import traceback
        traceback.print_exc()
    
if __name__ == "__main__":
    main()