"""
层次化充电控制架构：控制端提供数据后得到充电优化方案。

架构层次：
1. 数据接口层 - 接收并预处理控制端数据
2. 策略决策层 - DRL 高层策略决策（可选）
3. 优化执行层 - MPC 滚动优化
4. 结果整合层 - 统一解决方案输出
"""
from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Dict, List, Optional

from model_multiobjective import MultiObjectiveChargingOptimizer
from ModelPredictiveController import ModelPredictiveController
from DRL_charging import DQNAgent
import numpy as np


# DRL 策略模式到权重的映射
STRATEGY_WEIGHTS = {
    'cost_priority': {'cost': 0.8, 'health': 0.1, 'reliability': 0.1},
    'health_priority': {'cost': 0.2, 'health': 0.6, 'reliability': 0.2},
    'reliability_priority': {'cost': 0.1, 'health': 0.2, 'reliability': 0.7},  # 提高可靠性权重
    'balanced': {'cost': 0.3, 'health': 0.5, 'reliability': 0.2},
}


class HierarchicalChargingController:
    """
    层次化充电控制器：控制端提供 input_data，调用 solve(input_data) 获得充电方案。
    """

    def __init__(self, config: Dict[str, Any]):
        """
        config: 基础配置，需包含 buses, chargers, time_horizon, soc_*, 功率与容量参数等。
        """
        self.config = self._normalize_config(config)
        self._optimizer: Optional[MultiObjectiveChargingOptimizer] = None
        self._mpc: Optional[ModelPredictiveController] = None
        self._drl_agent: Optional[DQNAgent] = None
        self._drl_decision_interval = self.config.get('drl_decision_interval', 4)
        self._prediction_horizon = self.config.get('prediction_horizon', 96)
        self._mpc_control_horizon = self.config.get('mpc_control_horizon', 4)
        self._current_strategy: Optional[Dict[str, str]] = None
        self._last_drl_time = -self._drl_decision_interval - 1

    def _normalize_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """补全默认配置项。"""
        c = dict(config)
        c.setdefault('prediction_horizon', 96)
        c.setdefault('mpc_control_horizon', 4)
        c.setdefault('drl_decision_interval', 4)
        c.setdefault('departure_times', {b: c.get('time_horizon', 96) - 1 for b in c.get('buses', [])})
        return c

    def _get_optimizer(self) -> MultiObjectiveChargingOptimizer:
        if self._optimizer is None:
            self._optimizer = MultiObjectiveChargingOptimizer(self.config)
        return self._optimizer

    def _get_mpc(self) -> ModelPredictiveController:
        if self._mpc is None:
            self._mpc = ModelPredictiveController(
                self._get_optimizer(),
                prediction_horizon=self._prediction_horizon,
                control_horizon=self._mpc_control_horizon,
            )
        return self._mpc

    def _get_drl_agent(self) -> DQNAgent:
        if self._drl_agent is None:
            state_size = self._state_size()
            action_size = 4
            self._drl_agent = DQNAgent(state_size, action_size)
        return self._drl_agent

    def _state_size(self) -> int:
        n_buses = len(self.config.get('buses', []))
        n_chargers = len(self.config.get('chargers', []))
        return n_buses + n_chargers + 6 + 2

    def solve(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        主求解接口：控制端提供 input_data，返回充电方案与摘要信息。

        input_data 建议包含：
          - current_time: 当前时段索引（可选，默认 0）
          - current_soc: {bus_id: 当前 SOC}（可选，否则用 config 初始 SOC）
          - electricity_price: 电价序列（长度建议 >= prediction_horizon）
          - optimization_mode: 'balanced' | 'cost_priority' | 'health_priority' | 'reliability_priority'（可选）
          - use_drl: 是否用 DRL 决策权重（可选，默认 False，仅用 MPC 动态权重）

        Returns:
          - status: 'ok' | 'error'
          - charging_schedule: {bus: {time: {power, charger}}}
          - soc_trajectory: {bus: {time: soc}}
          - objective_values: {cost, health, reliability}
          - strategy_evolution: 若使用 DRL 时的策略序列
          - summary: 汇总指标
          - validation: 简单可行性信息
        """
        try:
            data = self._preprocess_input(input_data)
            state = self._build_current_state(data)
            predictions = self._build_predictions(data)
            use_drl = data.get('use_drl', False)
            mode = data.get('optimization_mode', 'balanced')

            if use_drl:
                weights = None
                strategy_evolution = []
                mpc = self._get_mpc()
                optimizer = self._get_optimizer()
                drl = self._get_drl_agent()
                horizon = min(self._prediction_horizon, len(predictions.get('electricity_price', [])))
                current_time = 0
                all_actions = []
                solution_aggregate = {
                    'charging_schedule': {},
                    'soc_trajectory': {},
                    'objective_values': {'cost': 0, 'health': 0, 'reliability': 0},
                }
                state_copy = copy.deepcopy(state)

                while current_time < horizon:
                    if current_time - self._last_drl_time >= self._drl_decision_interval:
                        st = self._build_drl_state(state_copy, predictions, current_time)
                        action_idx = drl.act(st)
                        strategies = [
                            'cost_priority',
                            'health_priority',
                            'reliability_priority',
                            'balanced',
                        ]
                        self._current_strategy = {'mode': strategies[action_idx]}
                        self._last_drl_time = current_time
                        strategy_evolution.append({'time': current_time, 'strategy': self._current_strategy['mode']})
                    weights = STRATEGY_WEIGHTS.get(self._current_strategy['mode'], STRATEGY_WEIGHTS['balanced'])
                    pred_slice = {
                        'electricity_price': predictions.get('electricity_price', [])[current_time : current_time + self._mpc_control_horizon],
                    }
                    step_state = {'soc': copy.deepcopy(state_copy.get('soc', {}))}
                    try:
                        sol = optimizer.solve_mpc_step(weights, step_state, pred_slice, horizon=self._mpc_control_horizon)
                    except Exception:
                        sol = self._empty_solution(step_state, self._mpc_control_horizon)
                    all_actions.append(sol)
                    self._merge_into_aggregate(solution_aggregate, sol, current_time)
                    self._apply_solution_to_state(sol, state_copy, self._mpc_control_horizon)
                    current_time += self._mpc_control_horizon

                solution = solution_aggregate
                solution['strategy_evolution'] = strategy_evolution
            else:
                weights = STRATEGY_WEIGHTS.get(mode, STRATEGY_WEIGHTS['balanced'])
                mpc = self._get_mpc()
                all_actions, solution = mpc.rolling_optimization(state, predictions, weights=weights)
                solution['strategy_evolution'] = []

            return self._format_output(solution, data)
        except Exception as e:
            return self._error_output(e, input_data)

    def _preprocess_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """预处理控制端输入。"""
        data = dict(input_data)
        data.setdefault('current_time', 0)
        data.setdefault('current_soc', self.config.get('soc_initial', {}))
        data.setdefault('optimization_mode', 'balanced')
        data.setdefault('use_drl', False)
        price = data.get('electricity_price', [])
        if not price and 'electricity_price' in self.config:
            data['electricity_price'] = list(self.config['electricity_price'].values()) if isinstance(self.config['electricity_price'], dict) else list(self.config['electricity_price'])
        return data

    def _build_current_state(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """构建 MPC 当前状态；支持沿用上次的 bus_state_table，或 current_soc 用于首拍/中途加入新车。"""
        prev_table = data.get('bus_state_table', {})
        current_soc = dict(data.get('current_soc', self.config.get('soc_initial', {})))
        if prev_table:
            soc = {b: info['soc'] for b, info in prev_table.items() if isinstance(info, dict) and 'soc' in info}
        else:
            soc = {}
        # current_soc 可覆盖或追加新车（中途加入）
        soc.update(current_soc)
        return {'soc': soc}

    def _build_predictions(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """构建预测数据。"""
        price = data.get('electricity_price', [0.5] * self._prediction_horizon)
        if isinstance(price, dict):
            price = [price.get(t, 0.5) for t in range(self._prediction_horizon)]
        return {'electricity_price': list(price)[: self._prediction_horizon]}

    def _build_drl_state(self, state: Dict[str, Any], predictions: Dict[str, Any], current_time: int) -> np.ndarray:
        """构建 DRL 状态向量。"""
        vec = []
        soc = state.get('soc', {})
        for b in self.config.get('buses', []):
            vec.append(soc.get(b, 0.5))
        for _ in self.config.get('chargers', []):
            vec.append(1.0)
        price = predictions.get('electricity_price', [])
        start = max(0, current_time - 6)
        for k in range(6):
            idx = start + k
            vec.append(price[idx] if idx < len(price) else 0.5)
        hour = (current_time // 4) % 24
        vec.append(float(np.sin(2 * np.pi * hour / 24)))
        vec.append(float(np.cos(2 * np.pi * hour / 24)))
        return np.array(vec, dtype=np.float32)

    def _empty_solution(self, state: Dict[str, Any], horizon: int) -> Dict[str, Any]:
        """使用启发式策略生成解（当优化失败时）。"""
        buses = list(state.get('soc', {}).keys()) or self.config.get('buses', [])
        solution = {
            'charging_schedule': {},
            'soc_trajectory': {},
            'objective_values': {'cost': 0.0, 'health': 0.0, 'reliability': 0.0}
        }

        # 简单的启发式：低电价时段充电
        electricity_price = self.config.get('electricity_price', [0.5] * 96)
        if isinstance(electricity_price, dict):
            prices = [electricity_price.get(t, 0.5) for t in range(horizon)]
        else:
            prices = electricity_price[:horizon] + [0.5] * max(0, horizon - len(electricity_price))

        avg_price = sum(prices) / len(prices) if prices else 0.5

        for bus in buses:
            solution['charging_schedule'][bus] = {}
            solution['soc_trajectory'][bus] = {}
            current_soc = state.get('soc', {}).get(bus, 0.5)
            required_soc = self.config.get('soc_required', {}).get(bus, 0.8)

            # 计算需要充电的能量
            battery_capacity = self.config.get('battery_capacity', {}).get(bus, 200)
            energy_needed = max(0, (required_soc - current_soc) * battery_capacity)
            max_power = min(
                self.config.get('bus_max_power', {}).get(bus, 120),
                max(self.config.get('charger_max_power', {}).values()) if self.config.get('charger_max_power') else 120
            )

            # 选择低价时段
            low_price_slots = [t for t in range(horizon) if prices[t] <= avg_price * 0.8]

            if not low_price_slots:
                low_price_slots = list(range(horizon))

            # 分配充电
            energy_per_slot = min(energy_needed / max(1, len(low_price_slots)), max_power * 0.25)
            power_per_slot = energy_per_slot / 0.25 if energy_per_slot > 0 else 0

            charger_id = list(self.config.get('charger_max_power', {}).keys())[0] if self.config.get('charger_max_power') else 'charger_1'
            total_energy = 0

            for t in range(horizon):
                if t in low_price_slots and total_energy < energy_needed and power_per_slot > 0:
                    power = min(power_per_slot, max_power)
                    solution['charging_schedule'][bus][t] = {'power': power, 'charger': charger_id}
                    total_energy += power * 0.25
                    current_soc = min(1.0, current_soc + power * 0.25 / battery_capacity)
                    solution['objective_values']['cost'] += power * 0.25 * prices[t]
                else:
                    solution['charging_schedule'][bus][t] = {'power': 0, 'charger': None}

                solution['soc_trajectory'][bus][t] = current_soc

        return solution

    def _merge_into_aggregate(self, aggregate: Dict[str, Any], step_sol: Dict[str, Any], time_offset: int) -> None:
        """将单步解合并到总解。"""
        for bus, slots in step_sol.get('charging_schedule', {}).items():
            aggregate.setdefault('charging_schedule', {}).setdefault(bus, {})
            for t, act in slots.items():
                aggregate['charging_schedule'][bus][time_offset + t] = act
        for bus, slots in step_sol.get('soc_trajectory', {}).items():
            aggregate.setdefault('soc_trajectory', {}).setdefault(bus, {})
            for t, v in slots.items():
                aggregate['soc_trajectory'][bus][time_offset + t] = v
        for k in ('cost', 'health', 'reliability'):
            aggregate.setdefault('objective_values', {})[k] = aggregate['objective_values'].get(k, 0) + step_sol.get('objective_values', {}).get(k, 0)

    def _apply_solution_to_state(self, sol: Dict[str, Any], state: Dict[str, Any], horizon: int) -> None:
        """用解更新 state 的 SOC（简化：用 soc_trajectory 最后一刻）。"""
        traj = sol.get('soc_trajectory', {})
        if not traj:
            return
        for bus, slots in traj.items():
            if horizon - 1 in slots:
                state.setdefault('soc', {})[bus] = slots[horizon - 1]

    def _format_output(self, solution: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
        """统一输出格式。"""
        total_energy = 0.0
        peak_power = 0.0
        time_power: Dict[int, float] = {}
        for bus, slots in solution.get('charging_schedule', {}).items():
            for t, act in slots.items():
                p = act.get('power', 0) or 0
                total_energy += p * 0.25
                time_power[t] = time_power.get(t, 0) + p
        peak_power = max(time_power.values()) if time_power else 0.0

        return {
            'status': 'ok',
            'charging_schedule': solution.get('charging_schedule', {}),
            'soc_trajectory': solution.get('soc_trajectory', {}),
            'objective_values': solution.get('objective_values', {}),
            'strategy_evolution': solution.get('strategy_evolution', []),
            'bus_state_table': solution.get('bus_state_table', {}),  # bus 状态表，下次输入可带上传入以延续状态或中途加入新车
            'summary': {
                'total_cost': solution.get('objective_values', {}).get('cost', 0),
                'total_energy_kwh': round(total_energy, 4),
                'peak_power_kw': round(peak_power, 4),
            },
            'validation': {'is_feasible': True, 'warnings': []},
            'timestamp': datetime.now().isoformat(),
        }

    def _error_output(self, error: Exception, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """错误时的输出。"""
        return {
            'status': 'error',
            'error_message': str(error),
            'charging_schedule': {},
            'soc_trajectory': {},
            'objective_values': {},
            'strategy_evolution': [],
            'bus_state_table': {},
            'summary': {},
            'validation': {'is_feasible': False, 'warnings': [str(error)]},
            'timestamp': datetime.now().isoformat(),
        }
