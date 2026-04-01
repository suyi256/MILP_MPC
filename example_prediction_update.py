#!/usr/bin/env python3
"""
演示预测校正功能的使用示例。

这个脚本展示了如何扩展 _update_predictions 方法来实现更复杂的预测校正逻辑。
"""

from ModelPredictiveController import ModelPredictiveController
from model_multiobjective import MultiObjectiveChargingOptimizer
from config_example import get_config
import copy


class EnhancedModelPredictiveController(ModelPredictiveController):
    """
    扩展的 MPC 控制器，实现了更复杂的预测校正逻辑。
    """

    def __init__(self, optimizer, prediction_horizon=96, control_horizon=4):
        super().__init__(optimizer, prediction_horizon, control_horizon)
        # 初始化预测校正的历史记录
        self.prediction_correction_history = []

    def _update_predictions(self, state, predictions):
        """
        增强的预测校正实现：
        1. SOC 轨迹校正
        2. 电价动态调整（基于充电需求）
        3. 负载预测校正
        4. 学习历史记录
        """
        updated_predictions = copy.deepcopy(predictions)

        # 1. SOC 轨迹校正（如果预测包含 SOC 预测）
        if 'vehicle_arrivals' in predictions or 'vehicle_departures' in predictions:
            # 基于实际 SOC 调整车辆到达/离开预测
            current_soc = state.get('soc', {})
            bus_state_table = state.get('bus_state_table', {})

            # 如果车辆 SOC 已经很高，可能推迟其离开时间或调整到达模式
            # 这里是示例逻辑，实际应用中可能需要更复杂的模型

        # 2. 电价预测校正
        updated_predictions['electricity_price'] = self._correct_price_predictions(
            state, predictions.get('electricity_price', [])
        )

        # 3. 充电负载预测（如果有的话）
        if 'charging_load_prediction' in predictions:
            updated_predictions['charging_load_prediction'] = self._correct_load_predictions(
                state, predictions['charging_load_prediction']
            )

        # 4. 记录校正历史用于分析和学习
        correction_record = {
            'time': getattr(self, '_current_time', 0),
            'original_predictions': copy.deepcopy(predictions),
            'updated_predictions': copy.deepcopy(updated_predictions),
            'state_snapshot': copy.deepcopy(state)
        }
        self.prediction_correction_history.append(correction_record)

        # 5. 调试输出
        if hasattr(self, '__class__') and 'Enhanced' in self.__class__.__name__:
            print("  [增强预测校正] 执行了高级校正逻辑")
            if len(self.prediction_correction_history) <= 2:
                print(f"    校正历史记录数: {len(self.prediction_correction_history)}")

        return updated_predictions

    def _correct_price_predictions(self, state, price_list):
        """
        基于当前状态校正电价预测。

        逻辑：
        - 如果充电需求高（多辆车 SOC 低），电价可能上升
        - 如果充电需求低，电价可能下降
        - 考虑电网峰谷时段的影响
        """
        if not price_list:
            return price_list

        corrected_prices = list(price_list)
        current_soc = state.get('soc', {})
        soc_required = self.optimizer.config.get('soc_required', {})

        # 计算总充电需求
        total_demand = 0
        for bus, soc in current_soc.items():
            required = soc_required.get(bus, 0.8)
            if soc < required:
                capacity = self.optimizer.config.get('battery_capacity', {}).get(bus, 200)
                total_demand += (required - soc) * capacity

        # 归一化需求因子 (0-1)
        max_possible_demand = sum(self.optimizer.config.get('battery_capacity', {}).values()) * 0.5
        demand_factor = min(1.0, total_demand / max(max_possible_demand, 1))

        # 应用电价调整
        for i in range(len(corrected_prices)):
            original_price = corrected_prices[i]

            # 需求高时电价上浮，需求低时电价下浮
            price_adjustment = (demand_factor - 0.5) * 0.2  # ±20% 调整

            # 考虑时段因素（峰谷电价）
            hour_of_day = ((getattr(self, '_current_time', 0) + i) // 4) % 24
            if 8 <= hour_of_day <= 11 or 18 <= hour_of_day <= 21:  # 峰时段
                price_adjustment *= 1.5  # 峰时段调整更敏感

            corrected_prices[i] = original_price * (1 + price_adjustment)

        return corrected_prices

    def _correct_load_predictions(self, state, load_prediction):
        """
        校正充电负载预测。

        基于实际充电行为调整未来负载预测。
        """
        # 示例：基于当前充电状态调整负载预测
        # 实际应用中可以使用时间序列模型或机器学习模型

        corrected_load = copy.deepcopy(load_prediction) if load_prediction else []

        # 这里可以实现更复杂的负载预测校正逻辑
        # 例如：考虑季节性、天气、历史模式等

        return corrected_load

    def get_prediction_correction_summary(self):
        """
        获取预测校正的汇总统计。
        """
        if not self.prediction_correction_history:
            return {}

        summary = {
            'total_corrections': len(self.prediction_correction_history),
            'price_adjustment_stats': self._analyze_price_adjustments(),
            'time_distribution': self._analyze_correction_timing()
        }

        return summary

    def _analyze_price_adjustments(self):
        """分析电价调整统计"""
        adjustments = []
        for record in self.prediction_correction_history:
            orig_prices = record['original_predictions'].get('electricity_price', [])
            updated_prices = record['updated_predictions'].get('electricity_price', [])

            if len(orig_prices) == len(updated_prices):
                for orig, updated in zip(orig_prices, updated_prices):
                    if orig > 0:
                        adjustments.append((updated - orig) / orig)

        if adjustments:
            return {
                'mean_adjustment': sum(adjustments) / len(adjustments),
                'max_adjustment': max(adjustments),
                'min_adjustment': min(adjustments),
                'adjustment_count': len(adjustments)
            }
        return {}

    def _analyze_correction_timing(self):
        """分析校正时间分布"""
        times = [record['time'] for record in self.prediction_correction_history]
        return {
            'correction_times': times,
            'intervals': [times[i+1] - times[i] for i in range(len(times)-1)] if len(times) > 1 else []
        }


def demo_enhanced_prediction_update():
    """
    演示增强预测校正功能。
    """
    print("=== 增强预测校正功能演示 ===")

    # 创建增强的 MPC 控制器
    config = get_config()
    optimizer = MultiObjectiveChargingOptimizer(config)
    enhanced_mpc = EnhancedModelPredictiveController(optimizer)

    # 模拟状态
    state = {
        'soc': {'bus_1': 0.4, 'bus_2': 0.6},
        'bus_state_table': {
            'bus_1': {'soc': 0.4, 'last_updated_t': 0},
            'bus_2': {'soc': 0.6, 'last_updated_t': 0}
        }
    }

    # 模拟预测数据
    predictions = {
        'electricity_price': [0.5] * 24 + [0.8] * 24 + [0.4] * 24 + [0.6] * 24,  # 96时段
        'charging_load_prediction': [50] * 96  # 示例负载预测
    }

    print("原始电价预测 (前8时段):", predictions['electricity_price'][:8])
    print("当前 SOC 状态:", state['soc'])

    # 执行预测校正
    enhanced_mpc._current_time = 0  # 设置当前时间
    corrected_predictions = enhanced_mpc._update_predictions(state, predictions)

    print("校正后电价预测 (前8时段):", corrected_predictions['electricity_price'][:8])

    # 计算调整统计
    summary = enhanced_mpc.get_prediction_correction_summary()
    if 'price_adjustment_stats' in summary:
        stats = summary['price_adjustment_stats']
        print("电价调整统计:")
        print(f"  平均调整: {stats.get('mean_adjustment', 0):.3f}")
        print(f"  最大调整: {stats.get('max_adjustment', 0):.3f}")
        print(f"  调整次数: {stats.get('adjustment_count', 0)}")

    print("\n=== 预测校正功能说明 ===")
    print("1. SOC 校正: 用实际 SOC 替代预测起始点")
    print("2. 电价调整: 基于充电需求动态调整电价预测")
    print("3. 负载预测: 校正充电负载预测")
    print("4. 历史记录: 记录校正历史用于分析和学习")
    print("5. 扩展接口: 用户可继承此类实现自定义校正逻辑")


if __name__ == '__main__':
    demo_enhanced_prediction_update()