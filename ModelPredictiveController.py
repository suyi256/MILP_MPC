"""
模型预测控制（MPC）层：在给定预测与权重下进行滚动优化。
"""
import numpy as np
import copy

# 调试：是否打印 MPC 每步规划（由 run_main 设置）
_DEBUG_MPC = False


def _print_mpc_step(step_index, current_time, optimization_window, weights, solution):
    """打印 MPC 单步规划摘要。"""
    if not _DEBUG_MPC:
        return
    total_power = 0
    for bus, slots in solution.get("charging_schedule", {}).items():
        for t, act in slots.items():
            total_power += act.get("power") or 0
    objs = solution.get("objective_values", {})
    print(f"  [MPC 步骤 {step_index}] 当前时间={current_time}, 窗口={optimization_window}, 权重={weights}")
    print(f"    总功率={total_power:.1f}, cost={objs.get('cost', 0):.2f}, reliability={objs.get('reliability', 0):.2f}")
    sched = solution.get("charging_schedule", {})
    for bus in list(sched.keys())[:2]:
        slots = sched[bus]
        print(f"    {bus}: {slots}")


class ModelPredictiveController:
    def __init__(self, optimizer, prediction_horizon=96, control_horizon=4):
        """
        prediction_horizon: 预测时域（如 24 小时，15 分钟间隔 = 96）
        control_horizon: 控制时域（每步执行的时段数，如 4 表示 1 小时）
        """
        self.optimizer = optimizer
        self.prediction_horizon = prediction_horizon
        self.control_horizon = control_horizon
        self._departure_times = optimizer.config.get('departure_times', {}) if hasattr(optimizer.config, 'get') else {}

    def rolling_optimization(self, current_state, predictions, weights=None):
        """
        滚动优化主循环。

        Args:
            current_state: 当前状态，需包含 'soc' (dict bus -> 当前SOC)
            predictions: 预测数据 dict，需包含 'electricity_price' (list/array)
            weights: 可选，多目标权重 {'cost', 'health', 'reliability'}；为 None 时内部动态计算

        Returns:
            all_actions: 列表，每个元素为一段控制时域内的动作（与 optimizer 的 solution 结构一致时，
                         为 charging_schedule 等；此处统一返回 list of solution 片段）
            solution_aggregate: 汇总的 solution 结构，便于上层使用
        """
        state = copy.deepcopy(current_state)
        pred = copy.deepcopy(predictions)
        price_list = pred.get('electricity_price', [])
        if hasattr(price_list, '__iter__') and not isinstance(price_list, dict):
            price_list = list(price_list)
        else:
            price_list = list(price_list.values()) if isinstance(price_list, dict) else [0.5] * self.prediction_horizon
        horizon_total = min(self.prediction_horizon, len(price_list))

        all_actions = []
        solution_aggregate = {
            'charging_schedule': {},
            'soc_trajectory': {},
            'objective_values': {'cost': 0, 'health': 0, 'reliability': 0},
            'weights': [],
            'bus_state_table': {},  # bus_id -> {soc, last_updated_t}，供后续或中途加入新车使用
        }

        # 初始化 SOC 轨迹（时刻 0）并维护 bus 状态表
        self._record_soc_to_trajectory(solution_aggregate, state, 0)
        for b, v in state.get('soc', {}).items():
            solution_aggregate['bus_state_table'][b] = {'soc': v, 'last_updated_t': 0}
            state['bus_state_table'] = state.get('bus_state_table') or {}
            state['bus_state_table'][b] = {'soc': v, 'last_updated_t': 0}

        current_time = 0
        self._current_time = current_time  # 用于预测校正

        while current_time < horizon_total:
            step_state = self._get_current_state(state, current_time)
            optimization_window = min(self.control_horizon, horizon_total - current_time)
            pred_slice = {
                'electricity_price': price_list[current_time : current_time + optimization_window],
            }

            if weights is None:
                step_weights = self._dynamic_weight_adjustment(current_time, pred, state)
            else:
                step_weights = weights

            try:
                solution = self.optimizer.solve_mpc_step(
                    weights=step_weights,
                    initial_state=step_state,
                    predictions=pred_slice,
                    horizon=optimization_window,
                )
            except Exception:
                solution = self._empty_step_solution(step_state, optimization_window)

            _print_mpc_step(len(all_actions), current_time, optimization_window, step_weights, solution)

            control_actions = self._extract_control_actions(solution, horizon=optimization_window)
            # 应用本窗口内全部控制序列，逐拍更新状态并记录 SOC
            for t in range(optimization_window):
                self._record_soc_to_trajectory(solution_aggregate, state, current_time + t)
                if t < len(control_actions):
                    self._apply_control_action(control_actions[t], state, current_time + t)
                # 同步更新状态表
                for bus, soc_val in state.get('soc', {}).items():
                    if bus not in state.get('bus_state_table', {}):
                        state.setdefault('bus_state_table', {})[bus] = {'soc': soc_val, 'last_updated_t': 0}
                    state['bus_state_table'][bus]['soc'] = soc_val
                    state['bus_state_table'][bus]['last_updated_t'] = current_time + t + 1
            self._record_soc_to_trajectory(solution_aggregate, state, current_time + optimization_window)

            all_actions.append(solution)
            self._merge_charging_schedule_only(solution_aggregate, solution, current_time)
            solution_aggregate['weights'].append(step_weights)
            current_time += optimization_window
            self._current_time = current_time

            if current_time < horizon_total and current_time % 24 == 0:
                pred = self._update_predictions(state, pred)

        # 回写最终状态表到聚合结果
        solution_aggregate['bus_state_table'] = copy.deepcopy(state.get('bus_state_table', {}))

        return all_actions, solution_aggregate

    def _get_current_state(self, current_state, current_time):
        """返回用于 MPC 子问题的当前状态（深拷贝，避免被后续步骤修改）。"""
        return {
            'soc': copy.deepcopy(current_state.get('soc', {})),
            'time': current_time,
        }

    def _extract_control_actions(self, solution, horizon):
        """从 solution 中提取控制动作列表（按时间步）。"""
        actions = []
        sched = solution.get('charging_schedule', {})
        time_slots = sorted(set().union(*(sched.get(b, {}).keys() for b in sched))) if sched else list(range(horizon))
        for t in range(horizon):
            step_action = {}
            for bus, slots in sched.items():
                if t in slots:
                    step_action[bus] = slots[t]
                else:
                    step_action[bus] = {'power': 0, 'charger': None}
            actions.append(step_action)
        return actions if actions else [{}]

    def _apply_control_action(self, action, state, current_time):
        """根据动作更新 state（如 SOC）。"""
        soc = state.get('soc', {})
        config = self.optimizer.config
        efficiency = 0.25 * 0.95  # 15min * 效率
        for bus, act in action.items():
            if bus not in soc:
                continue
            p = act.get('power', 0) or 0
            cap = config.get('battery_capacity', {})
            if isinstance(cap, dict) and bus in cap:
                delta = efficiency * p / cap[bus]
            else:
                delta = 0
            soc[bus] = min(1.0, soc[bus] + delta)
        state['soc'] = soc

    def _update_predictions(self, state, predictions):
        """
        用当前状态修正预测：在滚动优化中，每隔一定时间（每 24 时段/6小时）调用。

        作用：
        1. 校正 SOC 预测：用实际 SOC 替代预测 SOC
        2. 调整电价预测：基于当前充电负载调整电价预测
        3. 记录状态变化：为后续预测模型提供反馈数据
        4. 提高 MPC 鲁棒性：减少预测误差对控制效果的影响

        Args:
            state: 当前状态，包含 'soc' 和 'bus_state_table'
            predictions: 当前预测数据，包含 'electricity_price'

        Returns:
            更新后的预测数据
        """
        # 深拷贝预测数据，避免修改原数据
        updated_predictions = copy.deepcopy(predictions)

        # 1. SOC 预测校正（如果预测中包含 SOC 轨迹）
        if 'soc_prediction' in predictions:
            current_soc = state.get('soc', {})
            soc_pred = predictions['soc_prediction']

            # 用当前实际 SOC 替换预测起始点
            # 假设 soc_prediction 是 {bus: {t: soc_value}}
            for bus, traj in soc_pred.items():
                if bus in current_soc:
                    # 校正当前时刻的 SOC 预测
                    if 0 in traj:
                        traj[0] = current_soc[bus]
                    # 可以扩展：用实际 SOC 趋势校正后续预测

            updated_predictions['soc_prediction'] = soc_pred

        # 2. 电价预测校正（基于当前充电负载）
        if 'electricity_price' in predictions:
            price_list = list(predictions['electricity_price'])
            current_soc = state.get('soc', {})

            # 计算当前充电需求（SOC 距离目标的差距）
            charging_demand = 0
            soc_required = self.optimizer.config.get('soc_required', {})
            for bus, soc in current_soc.items():
                target_soc = soc_required.get(bus, 0.8)
                if soc < target_soc:
                    charging_demand += (target_soc - soc) * self.optimizer.config.get('battery_capacity', {}).get(bus, 200)

            # 基于充电需求调整电价预测（简单模型）
            # 如果充电需求高，电价可能上升；如果低，电价可能下降
            demand_factor = min(1.0, charging_demand / 200.0)  # 归一化到 0-1

            # 调整未来电价预测（例如未来 24 时段）
            adjusted_prices = []
            for i, price in enumerate(price_list):
                if i < len(price_list) - 24:  # 不调整最后 24 时段
                    # 简单调整：需求高时电价上浮 10-20%
                    adjustment = 0.1 + 0.1 * demand_factor
                    adjusted_price = price * (1 + adjustment)
                else:
                    adjusted_price = price
                adjusted_prices.append(adjusted_price)

            updated_predictions['electricity_price'] = adjusted_prices

        # 3. 记录状态变化用于学习（可选扩展）
        # 可以在这里记录状态变化历史，用于训练预测模型
        if hasattr(self, '_prediction_history'):
            self._prediction_history.append({
                'time': getattr(self, '_current_time', 0),
                'state': copy.deepcopy(state),
                'predictions_before': copy.deepcopy(predictions),
                'predictions_after': copy.deepcopy(updated_predictions)
            })
        else:
            self._prediction_history = [{
                'time': getattr(self, '_current_time', 0),
                'state': copy.deepcopy(state),
                'predictions_before': copy.deepcopy(predictions),
                'predictions_after': copy.deepcopy(updated_predictions)
            }]

        # 4. 扩展接口：允许用户自定义预测校正逻辑
        # 用户可以通过继承这个类并重写此方法来实现更复杂的预测校正
        # 例如：调用机器学习模型、考虑天气因素、电网状态等

        # 调试输出
        if _DEBUG_MPC:
            print("  [预测校正] 更新了预测数据:")
            if 'electricity_price' in updated_predictions:
                price_change = sum(abs(a - b) for a, b in zip(
                    predictions.get('electricity_price', []),
                    updated_predictions['electricity_price']
                ))
                print(f"    电价调整总量: {price_change:.3f}")
            if len(self._prediction_history) <= 3:  # 只打印前几次
                print(f"    校正历史长度: {len(self._prediction_history)}")

        return updated_predictions

    def _calculate_time_to_departure(self, current_time):
        """到最近发车时间的时段数（用于权重调整）。单位：当前为时段数。"""
        dep = self.optimizer.config.get('departure_times', {})
        if not dep:
            return 999
        # 假设 current_time 为时段索引，dep 为全局时段
        nearest = min(
            (d - current_time for d in dep.values() if d >= current_time),
            default=999,
        )
        return nearest

    def _dynamic_weight_adjustment(self, current_time, predictions, state=None):
        """
        动态调整多目标权重，考虑电价、时间紧迫性和充电需求进度。
        实现"剩余需求-剩余时间匹配"逻辑。
        """
        # 获取当前状态（需要从 predictions 或其他地方获取）
        # 注意：这里需要访问当前 SOC 状态，但 predictions 不包含状态
        # 在调用时需要传递状态信息

        price_list = predictions.get('electricity_price', [0.5] * 96)
        if isinstance(price_list, dict):
            price_list = [price_list.get(t, 0.5) for t in range(len(price_list))]
        arr = np.array(price_list, dtype=float)
        current_price = float(arr[current_time]) if current_time < len(arr) else np.mean(arr)
        avg_price = float(np.mean(arr)) if len(arr) > 0 else 0.5

        # 基础权重：基于电价水平
        if current_price > avg_price * 1.5:
            weights = {'cost': 0.7, 'health': 0.2, 'reliability': 0.1}
        elif current_price < avg_price * 0.7:
            weights = {'cost': 0.4, 'health': 0.3, 'reliability': 0.3}
        else:
            weights = {'cost': 0.5, 'health': 0.25, 'reliability': 0.25}

        # 时间紧迫性调整
        time_to_dep = self._calculate_time_to_departure(current_time)
        if time_to_dep < 16:  # 4 小时内开始提高可靠性权重
            urgency_factor = max(0, (16 - time_to_dep) / 16)  # 0-1 紧迫因子
            weights['reliability'] = min(1.0, weights['reliability'] + 0.4 * urgency_factor)
            weights['cost'] = max(0.1, weights['cost'] - 0.2 * urgency_factor)
            weights['health'] = max(0.1, weights['health'] - 0.1 * urgency_factor)

        # 充电进度调整：基于剩余需求和剩余时间进行智能权重分配
        if state is not None:
            progress_weights = self._calculate_progress_based_weights(current_time, state)
            # 将进度权重与基础权重融合
            alpha = 0.7  # 基础权重权重
            beta = 0.3   # 进度权重权重
            for key in weights:
                weights[key] = alpha * weights[key] + beta * progress_weights.get(key, weights[key])

        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
        return weights

    def _calculate_progress_based_weights(self, current_time, state):
        """
        基于充电进度计算权重，实现"剩余需求-剩余时间匹配"。

        逻辑：
        1. 计算总剩余充电需求（所有车辆）
        2. 计算剩余时间（到最早发车时间）
        3. 根据需求/时间比值调整权重
        4. 确保在剩余时间内完成充电
        """
        # 获取配置
        soc_required = self.optimizer.config.get('soc_required', {})
        battery_capacity = self.optimizer.config.get('battery_capacity', {})
        departure_times = self.optimizer.config.get('departure_times', {})

        # 计算总剩余充电需求 (kWh)
        total_remaining_demand = 0
        current_soc = state.get('soc', {})

        for bus in current_soc:
            current = current_soc[bus]
            target = soc_required.get(bus, 0.8)
            capacity = battery_capacity.get(bus, 200)

            if current < target:
                remaining_soc = target - current
                remaining_energy = remaining_soc * capacity
                total_remaining_demand += remaining_energy

        # 计算剩余时间（到最早发车时间，时段数）
        time_to_dep = self._calculate_time_to_departure(current_time)
        if time_to_dep >= 999:  # 没有发车时间
            time_to_dep = 96 - current_time  # 假设到一天结束

        # 转换为小时（15分钟 = 0.25小时）
        remaining_hours = max(0.25, time_to_dep * 0.25)

        # 计算需求速率 (kWh/小时)
        if remaining_hours > 0:
            required_rate = total_remaining_demand / remaining_hours
        else:
            required_rate = float('inf')

        # 根据需求速率调整权重
        # 如果需求速率很高（时间紧迫），提高可靠性权重
        # 如果需求速率适中，平衡各目标
        # 如果需求速率很低，可以更多考虑成本

        max_reasonable_rate = 50  # kWh/小时，假设最大充电速率
        rate_factor = min(1.0, required_rate / max_reasonable_rate)

        if rate_factor > 0.8:  # 时间很紧迫
            progress_weights = {'cost': 0.2, 'health': 0.1, 'reliability': 0.7}
        elif rate_factor > 0.5:  # 时间较为紧迫
            progress_weights = {'cost': 0.3, 'health': 0.2, 'reliability': 0.5}
        elif rate_factor > 0.3:  # 时间适中
            progress_weights = {'cost': 0.4, 'health': 0.3, 'reliability': 0.3}
        else:  # 时间充裕
            progress_weights = {'cost': 0.5, 'health': 0.3, 'reliability': 0.2}

        # 调试输出
        if _DEBUG_MPC and total_remaining_demand > 0:
            print(f"    [进度权重] 剩余需求={total_remaining_demand:.1f}kWh, 剩余时间={remaining_hours:.1f}小时")
            print(f"    需求速率={required_rate:.2f}kWh/h, 速率因子={rate_factor:.2f}")
            print(f"    进度权重: {progress_weights}")

        return progress_weights

    def _empty_step_solution(self, state, horizon):
        """单步求解失败时的空解。"""
        buses = list(state.get('soc', {}).keys()) or list(self.optimizer.config.get('buses', []))
        return {
            'charging_schedule': {b: {t: {'power': 0, 'charger': None} for t in range(horizon)} for b in buses},
            'soc_trajectory': {b: {t: state.get('soc', {}).get(b, 0.5) for t in range(horizon)} for b in buses},
            'objective_values': {'cost': 0, 'health': 0, 'reliability': 0},
        }

    def _merge_solution(self, aggregate, step_solution, time_offset):
        """将单步 solution 合并到总 solution（按时间偏移）。"""
        for bus, slots in step_solution.get('charging_schedule', {}).items():
            if bus not in aggregate['charging_schedule']:
                aggregate['charging_schedule'][bus] = {}
            for t, act in slots.items():
                aggregate['charging_schedule'][bus][time_offset + t] = act
        for bus, slots in step_solution.get('soc_trajectory', {}).items():
            if bus not in aggregate['soc_trajectory']:
                aggregate['soc_trajectory'][bus] = {}
            for t, val in slots.items():
                aggregate['soc_trajectory'][bus][time_offset + t] = val
        for k in ('cost', 'health', 'reliability'):
            aggregate['objective_values'][k] = aggregate['objective_values'].get(k, 0) + step_solution.get('objective_values', {}).get(k, 0)

    def _record_soc_to_trajectory(self, aggregate, state, time_point):
        """记录指定时刻的 SOC 到轨迹。"""
        soc = state.get('soc', {})
        for bus in soc:
            if bus not in aggregate['soc_trajectory']:
                aggregate['soc_trajectory'][bus] = {}
            aggregate['soc_trajectory'][bus][time_point] = soc[bus]

    def _merge_charging_schedule_only(self, aggregate, step_solution, time_offset):
        """只合并充电计划，不合并 SOC 轨迹。"""
        for bus, slots in step_solution.get('charging_schedule', {}).items():
            if bus not in aggregate['charging_schedule']:
                aggregate['charging_schedule'][bus] = {}
            for t, act in slots.items():
                aggregate['charging_schedule'][bus][time_offset + t] = act

        # 仍然合并目标值
        for k in ('cost', 'health', 'reliability'):
            aggregate['objective_values'][k] = aggregate['objective_values'].get(k, 0) + step_solution.get('objective_values', {}).get(k, 0)

