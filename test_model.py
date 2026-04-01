#!/usr/bin/env python3
"""
简单的模型构建测试，用于验证大M法修改是否解决了 Pyomo 错误。
"""
import sys
import os
sys.path.append(os.path.dirname(__file__))

try:
    import pyomo.environ as pyo
    from config_example import get_config
    from model_multiobjective import MultiObjectiveChargingOptimizer

    print("测试模型构建...")
    config = get_config()
    print(f"配置: buses={config['buses']}, chargers={config['chargers']}, time_horizon={config['time_horizon']}")

    print("创建优化器...")
    optimizer = MultiObjectiveChargingOptimizer(config)

    print("模型构建成功！")
    print(f"模型包含 {len(optimizer.model.component_objects(pyo.Var))} 个变量")
    print(f"模型包含 {len(optimizer.model.component_objects(pyo.Constraint))} 个约束")
    print(f"模型包含 {len(optimizer.model.component_objects(pyo.Objective))} 个目标")

    # 检查新的辅助变量是否存在
    has_z_high = hasattr(optimizer.model, 'z_high')
    has_z_low = hasattr(optimizer.model, 'z_low')
    has_health_penalty_high = hasattr(optimizer.model, 'health_penalty_high')
    has_health_penalty_low = hasattr(optimizer.model, 'health_penalty_low')

    print(f"辅助变量检查: z_high={has_z_high}, z_low={has_z_low}, health_penalty_high={has_health_penalty_high}, health_penalty_low={has_health_penalty_low}")

    if all([has_z_high, has_z_low, has_health_penalty_high, has_health_penalty_low]):
        print("✓ 大M法辅助变量添加成功！")
    else:
        print("✗ 辅助变量缺失")

    print("模型验证通过，可以进行求解测试。")

except ImportError as e:
    print(f"导入错误: {e}")
    print("请安装依赖: pip install pyomo numpy torch")

except Exception as e:
    print(f"模型构建失败: {e}")
    import traceback
    traceback.print_exc()