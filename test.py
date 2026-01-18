import gym
import gym_minigrid

def test_environment():
    # 测试基础环境
    env = gym.make('MiniGrid-Empty-5x5-v0')
    obs = env.reset()
    print("✅ MiniGrid 安装成功!")
    print(f"动作空间: {env.action_space}")
    print(f"观察空间: {env.observation_space}")
    
    # 修复的渲染调用
    try:
        img = env.render()  # 🎯 关键修改：没有参数
        print(f"渲染图像形状: {img.shape}")
    except Exception as e:
        print(f"渲染跳过: {e}")
    
    env.close()
    print("🎉 测试完成!")

if __name__ == "__main__":
    test_environment()