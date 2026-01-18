"""
Day 3 技能抽象：轨迹分割机制
实施 Novelty-Driven Segmentation：使用状态嵌入的cosine相似度变化率，
结合奖励/关键状态变化作为分割点。
"""

import os
import sys
import numpy as np
import json
from datetime import datetime
from typing import List, Dict, Any

# 设置路径 - 修正导入路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)  # 添加项目根目录
sys.path.insert(0, os.path.join(current_dir, 'src'))  # 添加src目录

print(f"🔧 工作目录: {current_dir}")
print(f"🔧 Python路径: {sys.path}")

# 检查目录结构
print("📁 目录结构检查:")
if os.path.exists('src'):
    print("   src目录存在")
    if os.path.exists('src/segmentation'):
        print("   src/segmentation目录存在")
        print(f"   内容: {os.listdir('src/segmentation')}")
else:
    print("   ❌ src目录不存在")

class NoveltyDrivenSegmentation:
    """新颖性驱动的轨迹分割器"""
    
    def __init__(self, similarity_threshold: float = 0.7, min_segment_length: int = 3):
        self.similarity_threshold = similarity_threshold
        self.min_segment_length = min_segment_length
        
    def compute_cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的cosine相似度"""
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)
    
    def detect_novelty_points(self, embeddings: List[np.ndarray]) -> List[int]:
        """基于状态嵌入相似度变化检测新颖性点"""
        novelty_points = []
        
        for i in range(1, len(embeddings) - 1):
            # 计算连续状态间的相似度
            sim_prev = self.compute_cosine_similarity(embeddings[i-1], embeddings[i])
            sim_next = self.compute_cosine_similarity(embeddings[i], embeddings[i+1])
            
            # 检测相似度显著下降的点（新颖性出现）
            similarity_drop = sim_prev - sim_next
            if similarity_drop > (1 - self.similarity_threshold):
                novelty_points.append(i)
        
        return novelty_points
    
    def segment_trajectory(self, states: List[Dict], rewards: List[float], 
                          embeddings: List[np.ndarray]) -> List[List[int]]:
        """分割轨迹为技能段"""
        # 1. 基于状态新颖性检测分割点
        novelty_points = self.detect_novelty_points(embeddings)
        
        # 2. 基于奖励变化检测分割点
        reward_points = self.detect_reward_changes(rewards)
        
        # 3. 基于关键状态变化检测分割点
        state_points = self.detect_state_changes(states)
        
        # 合并所有分割点
        all_split_points = sorted(set(novelty_points + reward_points + state_points))
        
        # 应用最小段长度约束
        segments = self.apply_min_length_constraint(all_split_points, len(states))
        
        return segments
    
    def detect_reward_changes(self, rewards: List[float], threshold: float = 0.3) -> List[int]:
        """检测奖励显著变化的点"""
        reward_points = []
        
        for i in range(1, len(rewards)):
            reward_change = abs(rewards[i] - rewards[i-1])
            if reward_change > threshold:
                reward_points.append(i)
        
        return reward_points
    
    def detect_state_changes(self, states: List[Dict]) -> List[int]:
        """检测关键状态属性变化的点"""
        state_points = []
        
        for i in range(1, len(states)):
            current_state = states[i]
            prev_state = states[i-1]
            
            # 检查关键状态变化
            key_changes = self._compare_states(prev_state, current_state)
            if key_changes:
                state_points.append(i)
        
        return state_points
    
    def _compare_states(self, state1: Dict, state2: Dict) -> List[str]:
        """比较两个状态的关键差异"""
        changes = []
        key_attributes = ['has_key', 'door_open', 'goal_reached', 'box_moved']
        
        for attr in key_attributes:
            if attr in state1 and attr in state2:
                if state1[attr] != state2[attr]:
                    changes.append(attr)
        
        return changes
    
    def apply_min_length_constraint(self, split_points: List[int], total_length: int) -> List[List[int]]:
        """应用最小段长度约束"""
        segments = []
        start = 0
        
        for point in split_points:
            if point - start >= self.min_segment_length:
                segments.append(list(range(start, point)))
                start = point
        
        # 添加最后一段
        if total_length - start >= self.min_segment_length:
            segments.append(list(range(start, total_length)))
        
        return segments

class SentenceBERTEmbedder:
    """模拟 Sentence-BERT 嵌入生成器"""
    
    def __init__(self):
        self.embedding_dim = 384
        
    def encode(self, texts: List[str]) -> List[np.ndarray]:
        """生成文本嵌入（模拟实现）"""
        embeddings = []
        for text in texts:
            # 模拟嵌入生成 - 基于文本内容的确定性随机
            np.random.seed(abs(hash(text)) % 10000)
            embedding = np.random.randn(self.embedding_dim)
            embedding = embedding / np.linalg.norm(embedding)  # 归一化
            embeddings.append(embedding)
        
        return embeddings

class TrajectoryAnalyzer:
    """轨迹分析器"""
    
    def __init__(self):
        self.segmenter = NoveltyDrivenSegmentation()
        self.embedder = SentenceBERTEmbedder()
    
    def analyze_trajectory(self, trajectory: List[Dict]) -> Dict[str, Any]:
        """分析单条轨迹"""
        # 提取状态描述和奖励
        state_descriptions = [step.get('state_description', f'step_{i}') for i, step in enumerate(trajectory)]
        rewards = [step.get('reward', 0.0) for step in trajectory]
        states = [step.get('state_after', {}) for step in trajectory]
        
        # 生成状态嵌入
        embeddings = self.embedder.encode(state_descriptions)
        
        # 分割轨迹
        segments = self.segmenter.segment_trajectory(states, rewards, embeddings)
        
        # 分析每个段
        segment_analysis = []
        for i, segment_indices in enumerate(segments):
            segment_steps = [trajectory[idx] for idx in segment_indices]
            analysis = self.analyze_segment(segment_steps, i, segment_indices)
            segment_analysis.append(analysis)
        
        return {
            'total_steps': len(trajectory),
            'num_segments': len(segments),
            'segment_indices': segments,
            'segment_analysis': segment_analysis,
            'novelty_points': self.segmenter.detect_novelty_points(embeddings)
        }
    
    def analyze_segment(self, segment_steps: List[Dict], segment_id: int, indices: List[int]) -> Dict[str, Any]:
        """分析单个轨迹段"""
        if not segment_steps:
            return {}
            
        # 提取关键信息
        rewards = [step.get('reward', 0.0) for step in segment_steps]
        state_descriptions = [step.get('state_description', '') for step in segment_steps]
        actions = [step.get('action', '') for step in segment_steps]
        
        # 识别主要任务
        main_task = self._identify_main_task(state_descriptions, actions)
        
        return {
            'segment_id': segment_id,
            'start_step': indices[0],
            'end_step': indices[-1],
            'length': len(segment_steps),
            'main_task': main_task,
            'avg_reward': np.mean(rewards),
            'total_reward': np.sum(rewards),
            'key_states': self._extract_key_states(state_descriptions)
        }
    
    def _identify_main_task(self, state_descriptions: List[str], actions: List[str]) -> str:
        """识别段的主要任务"""
        task_keywords = {
            'navigation': ['移动', '前进', '转向', '位置', '探索', 'move', 'turn'],
            'interaction': ['钥匙', '门', '箱子', '拿起', '打开', '推动', 'key', 'door', 'box'],
            'goal': ['目标', '完成', '到达', '成功', 'goal', 'complete'],
            'search': ['寻找', '搜索', '发现', 'search', 'find']
        }
        
        task_scores = {task: 0 for task in task_keywords}
        
        for desc in state_descriptions:
            for task, keywords in task_keywords.items():
                for keyword in keywords:
                    if keyword.lower() in desc.lower():
                        task_scores[task] += 1
        
        # 返回得分最高的任务
        return max(task_scores.items(), key=lambda x: x[1])[0]
    
    def _extract_key_states(self, state_descriptions: List[str]) -> List[str]:
        """提取关键状态变化"""
        key_states = []
        important_keywords = ['钥匙', '门', '目标', '箱子', '完成', '发现', 'key', 'door', 'goal', 'box']
        
        for desc in state_descriptions:
            for keyword in important_keywords:
                if keyword in desc and desc not in key_states:
                    key_states.append(desc)
                    break
        
        return key_states

def create_sample_trajectories() -> List[List[Dict]]:
    """创建样本轨迹数据"""
    
    def create_navigation_trajectory():
        """导航任务轨迹"""
        trajectory = []
        for i in range(25):
            state_desc = f"位置{i}"
            reward = 0.1
            
            # 关键事件点
            if i == 5:
                state_desc = "发现钥匙"
                reward = 0.7
            elif i == 12:
                state_desc = "打开门"
                reward = 0.8
            elif i == 20:
                state_desc = "到达目标"
                reward = 1.0
            
            step = {
                'step': i,
                'state_description': state_desc,
                'action': 'move_forward' if i % 2 == 0 else 'turn_left',
                'reward': reward,
                'state_after': {
                    'has_key': (i >= 5),
                    'door_open': (i >= 12),
                    'goal_reached': (i >= 20)
                },
                'done': (i == 24)
            }
            trajectory.append(step)
        return trajectory
    
    def create_complex_task_trajectory():
        """复杂任务轨迹（多技能组合）"""
        trajectory = []
        for i in range(30):
            state_desc = f"探索步骤{i}"
            reward = 0.1
            state_after = {}
            
            # 多个技能转换点
            if i == 6:
                state_desc = "拿到钥匙"
                reward = 0.6
                state_after = {'has_key': True}
            elif i == 14:
                state_desc = "打开门"
                reward = 0.8
                state_after = {'door_open': True}
            elif i == 18:
                state_desc = "推动箱子"
                reward = 0.7
                state_after = {'box_moved': True}
            elif i == 25:
                state_desc = "到达目标区域"
                reward = 0.9
                state_after = {'goal_near': True}
            
            step = {
                'step': i,
                'state_description': state_desc,
                'action': np.random.choice(['move_forward', 'turn_left', 'turn_right', 'interact']),
                'reward': reward,
                'state_after': state_after,
                'done': (i == 29)
            }
            trajectory.append(step)
        return trajectory
    
    return [create_navigation_trajectory(), create_complex_task_trajectory()]

def main():
    """主运行函数"""
    print("🎯 Day 3: Novelty-Driven Trajectory Segmentation")
    print("=" * 60)
    
    try:
        # 初始化分析器
        analyzer = TrajectoryAnalyzer()
        
        # 1. 创建样本轨迹
        print("\n1. 📥 生成样本轨迹数据...")
        trajectories = create_sample_trajectories()
        print(f"   ✅ 生成 {len(trajectories)} 条轨迹")
        
        # 2. 分析每条轨迹
        print("\n2. 🔍 执行新颖性驱动的轨迹分割...")
        results = []
        for i, trajectory in enumerate(trajectories):
            print(f"   📊 分析轨迹 {i+1} ({len(trajectory)} 步)...")
            result = analyzer.analyze_trajectory(trajectory)
            results.append(result)
        
        # 3. 输出详细结果
        print("\n3. 📈 分割结果分析:")
        print("-" * 50)
        
        total_segments = 0
        for i, result in enumerate(results):
            print(f"\n   轨迹 {i+1}:")
            print(f"     • 总步数: {result['total_steps']}")
            print(f"     • 分割段数: {result['num_segments']}")
            print(f"     • 新颖性点: {result['novelty_points']}")
            
            total_segments += result['num_segments']
            
            for segment in result['segment_analysis']:
                print(f"       └─ 段 {segment['segment_id']}: "
                      f"步骤 {segment['start_step']}-{segment['end_step']} "
                      f"({segment['length']}步) | {segment['main_task']} "
                      f"| 平均奖励: {segment['avg_reward']:.2f}")
        
        # 4. 性能统计
        print(f"\n4. 📊 总体性能统计:")
        print(f"   • 处理轨迹数: {len(trajectories)}")
        print(f"   • 总分割段数: {total_segments}")
        print(f"   • 平均每轨迹段数: {total_segments/len(trajectories):.1f}")
        
        # 5. 保存结果
        print("\n5. 💾 保存分析结果...")
        output_data = {
            'timestamp': datetime.now().isoformat(),
            'algorithm': 'Novelty-Driven Segmentation',
            'parameters': {
                'similarity_threshold': 0.7,
                'min_segment_length': 3
            },
            'results': results
        }
        
        os.makedirs('data/day3_results', exist_ok=True)
        with open('data/day3_results/segmentation_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print("   ✅ 结果已保存到 data/day3_results/segmentation_analysis.json")
        
        # 6. Day 3 完成度验证
        print("\n6. ✅ Day 3 完成度验证:")
        requirements = [
            total_segments >= 4,  # 至少分割出4个段
            len(trajectories) >= 2  # 至少分析2条轨迹
        ]
        
        requirement_descriptions = [
            "至少分割出4个技能段",
            "至少分析2条轨迹"
        ]
        
        for i, (req, desc) in enumerate(zip(requirements, requirement_descriptions), 1):
            status = "✅" if req else "❌"
            print(f"   要求 {i}: {status} {desc}")
        
        if all(requirements):
            print(f"\n🎉 Day 3 轨迹分割机制实施成功！")
            print(f"   已准备好为 Day 4 的技能抽象提供分割后的轨迹数据。")
        else:
            print(f"\n⚠️  部分要求未满足，请检查分割参数。")
            
    except Exception as e:
        print(f"❌ 运行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()