"""
主入口：使用层次化控制器，控制端提供数据后得到充电方案。
"""
import json
from config_example import get_config
from hierarchical_controller import HierarchicalChargingController
import model_multiobjective
import ModelPredictiveController


def main():
    # 开启调试：打印每次模型求解与 MPC 每步规划
    model_multiobjective._DEBUG_MODEL_SOLVE = True
    ModelPredictiveController._DEBUG_MPC = True

    config = get_config()
    controller = HierarchicalChargingController(config)

    # 控制端输入数据（可来自上位机/API）
    input_data = {
        'current_time': 0,
        'current_soc': {'bus_1': 0.3, 'bus_2': 0.5 , 'bus_3': 0.2},
        'electricity_price': [0.18, 0.175, 0.175, 0.18, 0.17, 0.168, 0.168, 0.17, 0.17, 0.168, 0.168, 0.17, 0.18, 0.185, 0.185, 0.18, 0.20, 0.21, 0.21, 0.20, 0.23, 0.24, 0.24, 0.23, 0.26, 0.27, 0.27, 0.26, 0.28, 0.29, 0.29, 0.28, 0.25, 0.255, 0.255, 0.25, 0.24, 0.242, 0.242, 0.24, 0.24, 0.242, 0.242, 0.24, 0.25, 0.255, 0.255, 0.25, 0.24, 0.242, 0.242, 0.24, 0.24, 0.242, 0.242, 0.24, 0.25, 0.255, 0.255, 0.25, 0.24, 0.242, 0.242, 0.24, 0.24, 0.242, 0.242, 0.24, 0.25, 0.255, 0.255, 0.25, 0.27, 0.285, 0.285, 0.27, 0.30, 0.315, 0.315, 0.30, 0.32, 0.335, 0.335, 0.32, 0.31, 0.325, 0.325, 0.31, 0.28, 0.29, 0.29, 0.28, 0.25, 0.255, 0.255, 0.25, 0.22, 0.225, 0.225, 0.22, 0.20, 0.195, 0.195, 0.20],
        # list(config.get('electricity_price', {}).values()) if isinstance(config.get('electricity_price'), dict) else config.get('electricity_price', []),
        'optimization_mode': 'reliability_priority',
        'use_drl': False,
    }

    print('正在求解层次化充电优化...')
    result = controller.solve(input_data)

    print('状态:', result.get('status'))
    if result.get('status') == 'ok':
        # 求解成功后：直接保存并弹出可视化
        try:
            from visualize_charging import plot_charging

            # 把电价带进 result，便于可视化脚本取用
            result['electricity_price'] = input_data.get('electricity_price')
            plot_charging(
                result,
                title_prefix='Charging Schedule',
                save_path='charging_schedule.png',
                show=True,
            )
        except Exception as e:
            print('可视化失败（可忽略）：', e)

        print('汇总:', result.get('summary'))
        print('目标值:', result.get('objective_values'))
        if result.get('strategy_evolution'):
            print('策略演化:', result['strategy_evolution'][:3], '...')
        # 充电计划摘要（每车前 8 个时段）
        schedule = result.get('charging_schedule', {})
        for bus in list(schedule.keys())[:2]:
            slots = schedule[bus]
            first = dict(list(slots.items())[:8])
            print(f'  {bus} 前8时段:', first)
    else:
        print('错误:', result.get('error_message'))

    print()
    print('======== 完整模型求解/规划（汇总后的完整充电计划）========')
    if result.get('status') == 'ok':
        schedule = result.get('charging_schedule', {})
        for bus in schedule:
            print(f'\n{bus} 充电计划（全部时段）:')
            print(json.dumps(schedule[bus], indent=2, ensure_ascii=False))
        print('\n======== MPC 规划（SOC 轨迹汇总）========')
        soc_traj = result.get('soc_trajectory', {})
        for bus in soc_traj:
            print(f'\n{bus} SOC 轨迹（全部时段）:')
            print(json.dumps(soc_traj[bus], indent=2))
        if result.get('bus_state_table'):
            print('\n======== Bus 状态表（供下次或中途加入新车）========')
            print('bus_state_table:', result['bus_state_table'])
            print('下次可将 input_data["bus_state_table"] 设为上次 result["bus_state_table"]；')
            print('或通过 input_data["current_soc"][新bus] 加入新车。')

    return result


if __name__ == '__main__':
    main()