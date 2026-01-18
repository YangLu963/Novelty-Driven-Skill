# 创建一个检查脚本 check_environments.py
import gymnasium as gym
from gymnasium import envs

def list_available_environments():
    """列出所有可用的环境"""
    print("🔍 检查可用的环境...")
    
    all_envs = list(envs.registry.keys())
    print(f"总环境数量: {len(all_envs)}")
    
    # 列出所有MiniGrid环境
    minigrid_envs = [env_id for env_id in all_envs if 'MiniGrid' in env_id]
    print(f"\n可用的MiniGrid环境 ({len(minigrid_envs)}个):")
    for env in sorted(minigrid_envs):
        print(f"  - {env}")
    
    # 列出所有Empty环境
    empty_envs = [env_id for env_id in all_envs if 'Empty' in env_id]
    print(f"\n可用的Empty环境 ({len(empty_envs)}个):")
    for env in sorted(empty_envs):
        print(f"  - {env}")
    
    return minigrid_envs

if __name__ == "__main__":
    list_available_environments()