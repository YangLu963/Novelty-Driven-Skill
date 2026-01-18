import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

try:
    from src.environments.environment_adapter import EnvironmentAdapterFactory
    print("✅ 成功导入 EnvironmentAdapterFactory")
    
    from src.config.multi_env_config import MultiEnvironmentConfig
    print("✅ 成功导入 MultiEnvironmentConfig")
    
    # 测试创建配置管理器
    config_manager = MultiEnvironmentConfig()
    print("✅ 成功创建 MultiEnvironmentConfig 实例")
    print(f"📁 配置文件路径: {config_manager.config_path}")
    
    # 测试获取环境配置
    alfworld_config = config_manager.get_environment_config("alfworld")
    print("✅ ALFWorld 配置:", alfworld_config)
    
    # 测试创建适配器
    adapter = EnvironmentAdapterFactory.create_adapter("alfworld")
    print("✅ 成功创建 ALFWorld 适配器")
    
    print("🎉 所有新模块测试通过！")
    
except Exception as e:
    print("❌ 测试失败:", e)
    import traceback
    traceback.print_exc()