"""
Day 6 完整执行脚本 - 满足所有卷赢标准
"""

import os
import sys
import time
from datetime import datetime
import numpy as np  

# 添加路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def main():
    """Day 6 完整执行"""
    print("🚀 Day 6 完整执行 - 满足卷赢标准")
    print("=" * 70)
    print("阶段1: 生成150条高质量训练轨迹")
    print("阶段2: 运行真实零样本性能评估") 
    print("=" * 70)
    
    total_start = time.time()
    
    # 阶段1: 训练数据生成
    print("\n🎯 阶段1: 开始生成150条高质量训练轨迹...")
    phase1_start = time.time()
    
    try:
        from src.training.robust_training_generator import RobustTrainingGenerator
        
        generator = RobustTrainingGenerator()
        trajectories = generator.generate_150_trajectories(runs_per_task=5)
        training_file = generator.save_trajectories_with_quality_report()
        
        phase1_time = time.time() - phase1_start
        print(f"✅ 阶段1完成! 耗时: {phase1_time:.2f}秒")
        
        # 验证是否达到目标
        meets_target = len(trajectories) >= 150
        avg_quality = np.mean([t["quality_score"] for t in trajectories])
        
        print(f"📊 阶段1成果:")
        print(f"   生成轨迹: {len(trajectories)}/150 {'✅' if meets_target else '❌'}")
        print(f"   平均质量: {avg_quality:.3f}")
        print(f"   输出文件: {training_file}")
        
        if not meets_target:
            print("⚠️  警告: 未达到150条轨迹目标!")
            return
        
    except Exception as e:
        print(f"❌ 阶段1失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 阶段2: 真实性能评估
    print("\n🎯 阶段2: 开始真实零样本性能评估...")
    phase2_start = time.time()
    
    try:
        from src.evaluation.realistic_evaluator import RealisticEvaluator
        from src.planning.planning_manager import PlanningManager
        
        planner = PlanningManager()
        evaluator = RealisticEvaluator()
        
        evaluation_results = evaluator.evaluate_real_performance(planner, max_attempts=3)
        evaluation_file = evaluator.save_realistic_evaluation()
        
        phase2_time = time.time() - phase2_start
        print(f"✅ 阶段2完成! 耗时: {phase2_time:.2f}秒")
        
        # 显示真实评估结果
        overall_score = evaluation_results['overall_metrics']['comprehensive_realistic_score']
        performance_tier = evaluation_results['overall_metrics']['performance_tier']
        realistic_success = evaluation_results['overall_metrics']['overall_realistic_success_rate']
        
        print(f"📊 阶段2成果:")
        print(f"   真实性能得分: {overall_score:.1f}/100")
        print(f"   性能等级: {performance_tier}")
        print(f"   真实成功率: {realistic_success:.1%}")
        print(f"   评估文件: {evaluation_file}")
        
    except Exception as e:
        print(f"❌ 阶段2失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 最终总结报告
    total_time = time.time() - total_start
    print(f"\n🎉 Day 6 完整执行完成!")
    print("=" * 70)
    print(f"📈 最终成果:")
    print(f"   总耗时: {total_time:.2f}秒")
    print(f"   训练轨迹: {len(trajectories)}条 (目标: 150条)")
    print(f"   真实性能: {overall_score:.1f}/100 ({performance_tier})")
    print(f"   🎯 卷赢标准达成: {'✅' if len(trajectories) >= 150 and overall_score >= 60 else '❌'}")
    
    # Day 7准备状态
    print(f"\n🔮 Day 7 准备状态:")
    if len(trajectories) >= 150 and overall_score >= 60:
        print("   ✅ 训练数据充足 (150+条高质量轨迹)")
        print("   ✅ 性能评估真实可靠")
        print("   ✅ 可进行多版本技能库构建")
        print("   🚀 准备进入Day 7!")
    else:
        print("   ⚠️  未完全达到卷赢标准")
        print("   💡 建议:")
        if len(trajectories) < 150:
            print("     - 重新运行轨迹生成，确保达到150条")
        if overall_score < 60:
            print("     - 优化规划器性能")
            print("     - 增强技能库多样性")

if __name__ == "__main__":
    main()