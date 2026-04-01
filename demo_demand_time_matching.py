#!/usr/bin/env python3
"""
演示"剩余需求-剩余时间匹配"充电策略。

模拟场景：
- 总需求：需要在明早8点前充入50度电
- 当前已充：20度电
- 剩余：30度电需要在剩余时间内充入
- 系统会合理安排充电功率分布
"""

import numpy as np
from ModelPredictiveController import ModelPredictiveController
from model_multiobjective import MultiObjectiveChargingOptimizer
from config_example import get_config


def simulate_demand_time_matching():
    """
    模拟不同充电进度下的权重调整策略。
    """
    print("=== 剩余需求-剩余时间匹配策略演示 ===")

    # 创建配置：模拟一个车辆的充电需求
    config = get_config({
        'buses': ['bus_main'],
        'chargers': ['charger_main'],
        'time_horizon': 32,  # 8小时 = 32个15分钟时段
        'soc_initial': {'bus_main': 0.4},  # 当前40% SOC
        'soc_required': {'bus_main': 0.9},  # 需要充到90% SOC
        'battery_capacity': {'bus_main': 200},  # 200 kWh电池
        'departure_times': {'bus_main': 32},  # 8小时后发车
        'charger_max_power': {'charger_main': 120},
        'bus_max_power': {'bus_main': 120},
    })

    # 计算总需求
    initial_soc = config['soc_initial']['bus_main']
    required_soc = config['soc_required']['bus_main']
    capacity = config['battery_capacity']['bus_main']
    total_energy_needed = (required_soc - initial_soc) * capacity

    print(f"车辆配置:")
    print(f"  电池容量: {capacity} kWh")
    print(f"  初始SOC: {initial_soc*100:.0f}%")
    print(f"  目标SOC: {required_soc*100:.0f}%")
    print(f"  总充电需求: {total_energy_needed:.1f} kWh")
    print(f"  可用时间: {config['time_horizon']*0.25:.1f} 小时")
    print(f"  目标充电速率: {total_energy_needed/(config['time_horizon']*0.25):.2f} kWh/小时")

    # 创建优化器和MPC控制器
    optimizer = MultiObjectiveChargingOptimizer(config)
    mpc = ModelPredictiveController(optimizer, prediction_horizon=config['time_horizon'])

    # 模拟电价（前一半时间电价较低，后一半较高）
    electricity_price = [0.4] * 16 + [0.8] * 16  # 低价4小时，高价4小时
    predictions = {'electricity_price': electricity_price}

    # 模拟初始状态
    initial_state = {'soc': {'bus_main': initial_soc}}

    print("=== 模拟充电过程 ===")

    # 模拟滚动优化过程
    current_time = 0
    state = initial_state.copy()
    total_charged = 0

    while current_time < config['time_horizon']:
        print(f"\n--- 时间点 {current_time} (当前SOC: {state['soc']['bus_main']:.3f}) ---")

        # 计算当前进度
        current_soc = state['soc']['bus_main']
        remaining_soc = required_soc - current_soc
        remaining_energy = remaining_soc * capacity
        remaining_time_slots = config['time_horizon'] - current_time
        remaining_hours = remaining_time_slots * 0.25

        print(f"  当前进度: SOC {current_soc:.3f}, 剩余需求 {remaining_energy:.1f} kWh")
        print(f"  剩余时间: {remaining_hours:.1f} 小时")

        # 动态权重调整
        weights = mpc._dynamic_weight_adjustment(current_time, predictions, state)
        print(f"  动态权重: {weights}")

        # MPC求解
        try:
            solution = optimizer.solve_mpc_step(
                weights=weights,
                initial_state=state,
                predictions={'electricity_price': electricity_price[current_time:current_time+mpc.control_horizon]},
                horizon=mpc.control_horizon,
            )

            # 显示本窗口的充电计划
            if solution and 'charging_schedule' in solution:
                sched = solution['charging_schedule'].get('bus_main', {})
                print("  本窗口充电计划:")
                for t in range(min(8, len(sched))):  # 显示前8时段
                    power = sched.get(t, 0)
                    if power > 0:
                        print(f"    时段{t}: {power:.1f} kW")

            # 应用充电（模拟）
            charged_this_window = 0
            for t in range(mpc.control_horizon):
                if t < len(sched):
                    power = sched.get(t, 0)
                    energy = power * 0.25  # 15分钟
                    charged_this_window += energy

            # 更新SOC
            if charged_this_window > 0:
                new_soc = min(required_soc, current_soc + charged_this_window / capacity)
                state['soc']['bus_main'] = new_soc
                total_charged += charged_this_window
                print(f"  本窗口充电: {charged_this_window:.2f} kWh")
                print(f"  更新后SOC: {new_soc:.3f}")

        except Exception as e:
            print(f"  求解失败: {e}")
            break

        current_time += mpc.control_horizon

        # 检查是否完成
        if state['soc']['bus_main'] >= required_soc - 0.01:  # 允许小误差
            print(f"\n✅ 充电完成！最终SOC: {state['soc']['bus_main']:.3f}")
            break

    print("== 总结 ===")
    final_soc = state['soc']['bus_main']
    completion_rate = (final_soc - initial_soc) / (required_soc - initial_soc)
    print(f"总充电量: {total_charged:.2f} kWh")
    print(f"完成率: {completion_rate:.1%}")
    print(f"平均充电速率: {total_charged / (current_time * 0.25):.2f} kWh/小时")

    if completion_rate >= 0.95:
        print("✅ 成功实现剩余需求-剩余时间匹配！")
    else:
        print("❌ 充电进度不足，请检查权重调整逻辑。")


def demonstrate_weight_progression():
    """
    演示不同充电进度下的权重变化。
    """
    print("\n=== 权重进度演示 ===")

    config = get_config({
        'time_horizon': 32,
        'departure_times': {'bus_main': 32},
    })

    optimizer = MultiObjectiveChargingOptimizer(config)
    mpc = ModelPredictiveController(optimizer)

    # 模拟不同充电进度
    scenarios = [
        (0, 0.4, "开始充电"),
        (8, 0.55, "充电1/4"),
        (16, 0.7, "充电1/2"),
        (24, 0.85, "充电3/4"),
    ]

    for time_point, current_soc, description in scenarios:
        state = {'soc': {'bus_main': current_soc}}
        weights = mpc._dynamic_weight_adjustment(time_point,
                                                {'electricity_price': [0.5] * 32},
                                                state)
        time_to_dep = mpc._calculate_time_to_departure(time_point)

        print(f"{description} (t={time_point}, SOC={current_soc:.2f}, 距发车={time_to_dep}时段):")
        print(f"  权重: cost={weights['cost']:.2f}, health={weights['health']:.2f}, reliability={weights['reliability']:.2f}")


if __name__ == '__main__':
    simulate_demand_time_matching()
    demonstrate_weight_progression()