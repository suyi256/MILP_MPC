import pyomo.environ as pyo
import numpy as np
from pyomo.opt import SolverFactory

# 调试：是否打印模型求解信息（由 run_main 设置）；设为 True 可查看为何某求解器被跳过或失败
_DEBUG_MODEL_SOLVE = False


def _print_model_solution(solver_name, termination, solution, source):
    """打印单次模型求解结果摘要。"""
    if not _DEBUG_MODEL_SOLVE:
        return
    total_power = 0
    for bus, slots in solution.get("charging_schedule", {}).items():
        for t, act in slots.items():
            total_power += act.get("power") or 0
    objs = solution.get("objective_values", {})
    print(f"  [模型求解] 来源={source}, 求解器={solver_name}, 终止={termination}")
    print(f"    总功率={total_power:.1f} kW, cost={objs.get('cost', 0):.2f}, health={objs.get('health', 0):.2f}, reliability={objs.get('reliability', 0):.2f}")
    sched = solution.get("charging_schedule", {})
    for bus in list(sched.keys())[:1]:
        slots = sched[bus]
        first = dict(list(slots.items())[:4])
        print(f"    {bus} 前4时段: {first}")


class MultiObjectiveChargingOptimizer:
    def __init__(self, config):
        self.config = dict(config)
        self.config.setdefault('departure_times', {b: config['time_horizon'] - 1 for b in config['buses']})
        self.model = pyo.ConcreteModel()
        self.setup_parameters(config)
        self.create_variables()
        self.create_objectives()
        self.create_constraints()

    def _init_availability(self, config):
        """初始化车辆可用时间窗口 (bus, time) -> 1 可用, 0 不可用"""
        buses = config['buses']
        time_horizon = config['time_horizon']
        available_time = config.get('available_time', None)
        if available_time is not None:
            return available_time
        # 默认全部可用
        return {(b, t): 1 for b in buses for t in range(time_horizon)}

    def setup_parameters(self, config):
        """初始化参数"""
        # 集合定义
        self.model.BUSES = pyo.Set(initialize=config['buses'])
        self.model.CHARGERS = pyo.Set(initialize=config['chargers'])
        self.model.TIME_SLOTS = pyo.Set(initialize=list(range(config['time_horizon'])))
        
        # 参数定义
        self.model.soc_min = pyo.Param(self.model.BUSES, initialize=config['soc_min'])
        self.model.soc_max = pyo.Param(self.model.BUSES, initialize=config['soc_max'])
        self.model.soc_initial = pyo.Param(self.model.BUSES, initialize=config['soc_initial'])
        self.model.soc_required = pyo.Param(self.model.BUSES, initialize=config['soc_required'])
        
        self.model.power_max_charger = pyo.Param(self.model.CHARGERS, 
                                                 initialize=config['charger_max_power'])
        self.model.power_max_bus = pyo.Param(self.model.BUSES, 
                                             initialize=config['bus_max_power'])
        self.model.battery_capacity = pyo.Param(self.model.BUSES, 
                                                initialize=config['battery_capacity'])
        
        self.model.electricity_price = pyo.Param(self.model.TIME_SLOTS, 
                                                 initialize=config['electricity_price'])
        self.model.grid_power_limit = pyo.Param(initialize=config['grid_limit'])
        
        # 时间窗口
        self.model.available_time = pyo.Param(self.model.BUSES, self.model.TIME_SLOTS, 
                                              initialize=self._init_availability(config))
        
        # 充电效率
        self.model.charging_efficiency = pyo.Param(initialize=0.95)
        
        # 充电功率三档（kW）：0=不充, 1=低档, 2=高档；由 config['power_levels'] 提供，如 [0, 40, 120]
        power_levels = config.get('power_levels', [0, 40, 120])
        if len(power_levels) != 3:
            power_levels = [0, 40, 120]
        self.model.POWER_LEVELS = pyo.Set(initialize=[0, 1, 2])
        self.model.power_level_value = pyo.Param(self.model.POWER_LEVELS, initialize={0: power_levels[0], 1: power_levels[1], 2: power_levels[2]})

        # 每辆车充电优先级权重（可变）：用于“优先满足紧迫车辆的目标 SOC”
        # 默认 1.0；在 solve_weighted_sum() 里会根据当前 SOC 与发车紧迫性动态更新
        self.model.priority_weight = pyo.Param(
            self.model.BUSES,
            initialize={b: 1.0 for b in config.get('buses', [])},
            mutable=True,
        )
        
        # 加权目标权重（可变，用于 solve_weighted_sum）
        self.model.alpha = pyo.Param(initialize=1/3, mutable=True)
        self.model.beta = pyo.Param(initialize=1/3, mutable=True)
        self.model.gamma = pyo.Param(initialize=1/3, mutable=True)
        
    def create_variables(self):
        """创建决策变量"""
        # 充电功率（由三档选择决定，见约束 P = sum_k level_k * Y）
        self.model.P = pyo.Var(self.model.BUSES, self.model.CHARGERS, 
                               self.model.TIME_SLOTS, within=pyo.NonNegativeReals)
        
        # 二进制：车辆 i 在时段 t 于充电桩 j 使用第 k 档功率；三档选一
        self.model.Y = pyo.Var(self.model.BUSES, self.model.CHARGERS, self.model.TIME_SLOTS,
                              self.model.POWER_LEVELS, within=pyo.Binary)
        
        # 二进制变量：车辆-充电桩分配
        self.model.X = pyo.Var(self.model.BUSES, self.model.CHARGERS, 
                               self.model.TIME_SLOTS, within=pyo.Binary)
        
        # 辅助变量：SOC状态
        self.model.SOC = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS,
                                 within=pyo.NonNegativeReals)

        # 松弛变量（用于软约束）
        self.model.soc_deficit = pyo.Var(self.model.BUSES, within=pyo.NonNegativeReals)

        # 辅助二进制变量：用于健康惩罚中的条件判断
        # z_high[i,t] = 1 if SOC[i,t] > 0.9, else 0
        # z_low[i,t] = 1 if SOC[i,t] < 0.2, else 0
        self.model.z_high = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS,
                                   within=pyo.Binary)
        self.model.z_low = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS,
                                  within=pyo.Binary)

        # 辅助连续变量：用于计算惩罚项
        self.model.health_penalty_high = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS,
                                                within=pyo.NonNegativeReals)
        self.model.health_penalty_low = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS,
                                               within=pyo.NonNegativeReals)

        # 充电桩切换惩罚变量
        self.model.charger_switch_penalty = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS,
                                                   within=pyo.NonNegativeReals)
        # 线性化 X[i,j_prev,t-1]*X[i,j_curr,t]：w_switch=1 表示同时在前段用 j_prev、当前段用 j_curr（即发生切换）
        self.model.w_switch = pyo.Var(self.model.BUSES, self.model.CHARGERS, self.model.CHARGERS,
                                      self.model.TIME_SLOTS, within=pyo.Binary)
        # 未达到目标 SOC 标志：z_not_reached[i,t]=1 表示 SOC[i,t] < soc_required[i]，用于“不换桩”约束
        self.model.z_not_reached = pyo.Var(self.model.BUSES, self.model.TIME_SLOTS, within=pyo.Binary)
        
    def create_objectives(self):
        """创建多目标函数"""
        # 目标1：电费成本最小化
        def electricity_cost(model):
            return sum(model.electricity_price[t] * 
                      sum(model.P[i, j, t] for i in model.BUSES for j in model.CHARGERS)
                      for t in model.TIME_SLOTS) * 0.25  # 15分钟时段
        
        # 目标2：电池健康度（惩罚快充、极端SOC、过度充电和充电桩切换）
        # 注意：CBC 仅支持 LP/MIP，故高功率惩罚用线性项 (total_power/P_max)，不用二次项
        def battery_health_penalty(model):
            penalty = 0
            for i in model.BUSES:
                for t in model.TIME_SLOTS:
                    total_power = sum(model.P[i, j, t] for j in model.CHARGERS)
                    # 惩罚高功率充电（线性，便于 CBC 写出 LP 格式）
                    penalty += total_power / model.power_max_bus[i]
                    # 惩罚极端SOC（使用辅助变量）
                    penalty += model.health_penalty_high[i, t] + model.health_penalty_low[i, t]
                    # 惩罚过度充电（线性惩罚：鼓励精确达到 soc_required）
                    soc_over = model.SOC[i, t] - model.soc_required[i]
                    penalty += soc_over * 5  # 小幅惩罚过度充电，系数为 5
                    # 惩罚充电桩切换
                    penalty += model.charger_switch_penalty[i, t]
            return penalty
        
        # 目标3：运营可靠性（最小化SOC短缺）
        # 使用放大系数使“不满足发车SOC”的惩罚远大于电费，避免求解器选择“不充电”
        self.model.reliability_scale = pyo.Param(initialize=500.0, mutable=True)

        def operational_reliability(model):
            # 对每辆车的 SOC 缺口按优先级加权：高优先级车的缺口惩罚更大，从而优先安排其充电
            return model.reliability_scale * sum(model.priority_weight[i] * model.soc_deficit[i] for i in model.BUSES)
        
        # 创建目标函数（多目标，求解时只激活加权目标）
        self.model.cost_obj = pyo.Objective(rule=electricity_cost, sense=pyo.minimize)
        self.model.health_obj = pyo.Objective(rule=battery_health_penalty, sense=pyo.minimize)
        self.model.reliability_obj = pyo.Objective(rule=operational_reliability, 
                                                   sense=pyo.minimize)
        self.model.cost_obj.deactivate()
        self.model.health_obj.deactivate()
        self.model.reliability_obj.deactivate()
        
        # 转换为单目标（加权和法）
        self.model.weighted_objective = pyo.Objective(
            expr=(
                self.model.alpha * electricity_cost(self.model) +
                self.model.beta * battery_health_penalty(self.model) +
                self.model.gamma * operational_reliability(self.model)
            ),
            sense=pyo.minimize
        )
        
    def create_constraints(self):
        """创建约束条件"""
        model = self.model
        
        # 约束1：SOC动态更新
        def soc_dynamics_rule(model, i, t):
            if t == 0:
                return model.SOC[i, t] == model.soc_initial[i]
            else:
                energy_charged = sum(model.P[i, j, t-1] for j in model.CHARGERS) * 0.25
                soc_increase = (model.charging_efficiency * energy_charged / 
                               model.battery_capacity[i])
                return model.SOC[i, t] == model.SOC[i, t-1] + soc_increase
        
        model.soc_dynamics = pyo.Constraint(model.BUSES, model.TIME_SLOTS, 
                                            rule=soc_dynamics_rule)
        
        # 约束2：充电功率为三档之一，且与分配一致
        def power_level_sum_rule(model, i, j, t):
            return sum(model.Y[i, j, t, k] for k in model.POWER_LEVELS) == model.X[i, j, t]
        
        def power_level_value_rule(model, i, j, t):
            return model.P[i, j, t] == sum(model.power_level_value[k] * model.Y[i, j, t, k] for k in model.POWER_LEVELS)
        
        def power_limit_rule(model, i, j, t):
            return (model.P[i, j, t] <= 
                   model.X[i, j, t] * min(model.power_max_charger[j], 
                                         model.power_max_bus[i]))
        
        model.power_level_sum = pyo.Constraint(model.BUSES, model.CHARGERS, model.TIME_SLOTS, rule=power_level_sum_rule)
        model.power_level_value_c = pyo.Constraint(model.BUSES, model.CHARGERS, model.TIME_SLOTS, rule=power_level_value_rule)
        model.power_limit = pyo.Constraint(model.BUSES, model.CHARGERS, 
                                           model.TIME_SLOTS, rule=power_limit_rule)
        
        # 约束3：SOC范围约束
        def soc_range_rule(model, i, t):
            return pyo.inequality(model.soc_min[i], model.SOC[i, t], model.soc_max[i])
        
        model.soc_range = pyo.Constraint(model.BUSES, model.TIME_SLOTS, 
                                         rule=soc_range_rule)
        
        # 约束4：发车时间SOC要求（软约束）
        def departure_soc_rule(model, i):
            departure_time = self.config['departure_times'][i]
            return (model.SOC[i, departure_time] + model.soc_deficit[i] >= 
                   model.soc_required[i])
        
        model.departure_soc = pyo.Constraint(model.BUSES, rule=departure_soc_rule)
        
        # 约束5：电网总功率限制
        def grid_power_rule(model, t):
            return (sum(model.P[i, j, t] for i in model.BUSES for j in model.CHARGERS) <= 
                   model.grid_power_limit)
        
        model.grid_power = pyo.Constraint(model.TIME_SLOTS, rule=grid_power_rule)
        
        # 约束6：车辆-充电桩分配约束
        # 每辆车同一时间最多在一个充电桩
        def bus_assignment_rule(model, i, t):
            return sum(model.X[i, j, t] for j in model.CHARGERS) <= 1
        
        model.bus_assignment = pyo.Constraint(model.BUSES, model.TIME_SLOTS, 
                                              rule=bus_assignment_rule)
        
        # 每个充电桩同一时间最多服务一辆车
        def charger_assignment_rule(model, j, t):
            return sum(model.X[i, j, t] for i in model.BUSES) <= 1
        
        model.charger_assignment = pyo.Constraint(model.CHARGERS, model.TIME_SLOTS, 
                                                  rule=charger_assignment_rule)
        
        # 约束7：可用时间窗口
        def availability_rule(model, i, j, t):
            if model.available_time[i, t] == 0:
                return model.X[i, j, t] == 0
            return pyo.Constraint.Skip
        
        model.availability = pyo.Constraint(model.BUSES, model.CHARGERS,
                                            model.TIME_SLOTS, rule=availability_rule)

        # 约束8：达到目标 SOC 前不更换充电桩（一旦在 j 上充电则持续使用 j 直到 SOC >= soc_required）
        # z_not_reached[i,t]=1 当且仅当 SOC[i,t] < soc_required[i]；用大 M 线性化
        M_big = 2.0  # 大M常数（足够大）
        eps_soc = 1e-4

        def z_not_reached_upper_rule(model, i, t):
            # SOC < required => z=1: SOC <= required - eps + M*(1-z)
            return model.SOC[i, t] <= model.soc_required[i] - eps_soc + M_big * (1 - model.z_not_reached[i, t])

        def z_not_reached_lower_rule(model, i, t):
            # SOC >= required => z=0: SOC >= required - M*z
            return model.SOC[i, t] >= model.soc_required[i] - M_big * model.z_not_reached[i, t]

        model.z_not_reached_upper = pyo.Constraint(model.BUSES, model.TIME_SLOTS, rule=z_not_reached_upper_rule)
        model.z_not_reached_lower = pyo.Constraint(model.BUSES, model.TIME_SLOTS, rule=z_not_reached_lower_rule)

        def no_switch_until_reached_rule(model, i, j, t):
            if t == 0:
                return pyo.Constraint.Skip
            # 未达到目标时必须保持同一桩：X[i,j,t] >= X[i,j,t-1] - (1 - z_not_reached[i,t-1])
            return model.X[i, j, t] >= model.X[i, j, t - 1] - (1 - model.z_not_reached[i, t - 1])

        model.no_switch_until_reached = pyo.Constraint(model.BUSES, model.CHARGERS, model.TIME_SLOTS, rule=no_switch_until_reached_rule)

        # 大M法约束：健康惩罚辅助变量

        # z_high[i,t] = 1 if SOC[i,t] > 0.9, else 0
        def high_soc_constraint1_rule(model, i, t):
            return model.SOC[i, t] >= 0.9 - M_big * (1 - model.z_high[i, t])

        def high_soc_constraint2_rule(model, i, t):
            return  model.SOC[i, t] <= 0.9 + M_big * model.z_high[i, t]

        model.high_soc_constraint1 = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                   rule=high_soc_constraint1_rule)
        model.high_soc_constraint2 = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                   rule=high_soc_constraint2_rule)

        # z_low[i,t] = 1 if SOC[i,t] < 0.2, else 0
        def low_soc_constraint1_rule(model, i, t):
            return 0.2 - model.SOC[i, t] <= M_big * model.z_low[i, t]

        def low_soc_constraint2_rule(model, i, t):
            return model.SOC[i, t] - 0.2 <= M_big * (1 - model.z_low[i, t])

        model.low_soc_constraint1 = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                  rule=low_soc_constraint1_rule)
        model.low_soc_constraint2 = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                  rule=low_soc_constraint2_rule)

        # 健康惩罚项（简化：使用线性惩罚而不是二次项）
        def health_penalty_high_rule(model, i, t):
            return model.health_penalty_high[i, t] >= (model.SOC[i, t] - 0.9) - M_big * (1 - model.z_high[i, t])

        def health_penalty_high_bound_rule(model, i, t):
            return model.health_penalty_high[i, t] <= M_big * model.z_high[i, t]

        def health_penalty_low_rule(model, i, t):
            return model.health_penalty_low[i, t] >= (0.2 - model.SOC[i, t]) - M_big * (1 - model.z_low[i, t])

        def health_penalty_low_bound_rule(model, i, t):
            return model.health_penalty_low[i, t] <= M_big * model.z_low[i, t]

        model.health_penalty_high_constraint = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                             rule=health_penalty_high_rule)
        model.health_penalty_high_bound = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                        rule=health_penalty_high_bound_rule)
        model.health_penalty_low_constraint = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                            rule=health_penalty_low_rule)
        model.health_penalty_low_bound = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                       rule=health_penalty_low_bound_rule)

        # 充电桩切换惩罚约束（线性化：CBC 只支持 LP/MIP，不能用 X[*,t-1]*X[*,t]）
        # w_switch[i,j_prev,j_curr,t] 线性化 X[i,j_prev,t-1]*X[i,j_curr,t]，仅当 j_prev!=j_curr 时使用
        def charger_switch_penalty_zero_rule(model, i, t):
            if t == 0:
                return model.charger_switch_penalty[i, t] == 0
            return pyo.Constraint.Skip

        def charger_switch_penalty_sum_rule(model, i, t):
            if t == 0:
                return pyo.Constraint.Skip
            # 惩罚 >= 10 * sum(w_switch) for j_prev != j_curr
            return model.charger_switch_penalty[i, t] >= 10 * sum(
                model.w_switch[i, j_prev, j_curr, t]
                for j_prev in model.CHARGERS for j_curr in model.CHARGERS if j_prev != j_curr
            )

        def w_switch_upper_prev_rule(model, i, j_prev, j_curr, t):
            if t == 0 or j_prev == j_curr:
                return pyo.Constraint.Skip
            return model.w_switch[i, j_prev, j_curr, t] <= model.X[i, j_prev, t - 1]

        def w_switch_upper_curr_rule(model, i, j_prev, j_curr, t):
            if t == 0 or j_prev == j_curr:
                return pyo.Constraint.Skip
            return model.w_switch[i, j_prev, j_curr, t] <= model.X[i, j_curr, t]

        def w_switch_lower_rule(model, i, j_prev, j_curr, t):
            if t == 0 or j_prev == j_curr:
                return pyo.Constraint.Skip
            return model.w_switch[i, j_prev, j_curr, t] >= model.X[i, j_prev, t - 1] + model.X[i, j_curr, t] - 1

        model.charger_switch_penalty_zero = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                           rule=charger_switch_penalty_zero_rule)
        model.charger_switch_penalty_sum = pyo.Constraint(model.BUSES, model.TIME_SLOTS,
                                                         rule=charger_switch_penalty_sum_rule)
        model.w_switch_upper_prev = pyo.Constraint(
            model.BUSES, model.CHARGERS, model.CHARGERS, model.TIME_SLOTS, rule=w_switch_upper_prev_rule
        )
        model.w_switch_upper_curr = pyo.Constraint(
            model.BUSES, model.CHARGERS, model.CHARGERS, model.TIME_SLOTS, rule=w_switch_upper_curr_rule
        )
        model.w_switch_lower = pyo.Constraint(
            model.BUSES, model.CHARGERS, model.CHARGERS, model.TIME_SLOTS, rule=w_switch_lower_rule
        )


    def solve_weighted_sum(self, weights):
        """加权和法求解"""
        # 设置权重
        self.model.alpha.set_value(weights['cost'])
        self.model.beta.set_value(weights['health'])
        self.model.gamma.set_value(weights['reliability'])

        # 动态更新每辆车的“充电优先级权重”
        # 依据：SOC 缺口（越低越优先）+ 发车紧迫性（剩余时间越少且缺口越大越优先）
        try:
            dt_h = 0.25
            eff = float(pyo.value(self.model.charging_efficiency))
            # 系数可配置
            k_urg = float(self.config.get('priority_coeff_urgency', 4.0))
            k_def = float(self.config.get('priority_coeff_deficit', 2.0))
            w_cap = float(self.config.get('priority_weight_cap', 20.0))
            # 充电桩最大功率上限（用于估计最大可充能量）
            charger_pmax = 0.0
            for j in self.model.CHARGERS:
                charger_pmax = max(charger_pmax, float(pyo.value(self.model.power_max_charger[j])))

            for i in self.model.BUSES:
                soc0 = float(pyo.value(self.model.soc_initial[i]))
                req = float(pyo.value(self.model.soc_required[i]))
                cap_kwh = float(pyo.value(self.model.battery_capacity[i]))
                deficit = max(0.0, req - soc0)  # SOC 缺口
                energy_need = deficit * cap_kwh

                dep_t = int(self.config.get('departure_times', {}).get(i, self.config.get('time_horizon', 1) - 1))
                remaining_slots = max(1, dep_t)  # 以当前窗口 t=0 为起点估计
                bus_pmax = float(pyo.value(self.model.power_max_bus[i]))
                pmax = min(bus_pmax, charger_pmax if charger_pmax > 0 else bus_pmax)
                max_energy = max(1e-6, eff * pmax * dt_h * remaining_slots)
                urgency = energy_need / max_energy  # >1 表示非常紧迫（理论上需要超满功率）

                w = 1.0 + k_urg * urgency + k_def * deficit
                w = max(1.0, min(w_cap, w))
                self.model.priority_weight[i].set_value(w)
        except Exception:
            # 优先级权重更新失败则保持默认 1.0，不影响求解
            pass
        
        # 仅激活加权目标
        self.model.cost_obj.deactivate()
        self.model.health_obj.deactivate()
        self.model.reliability_obj.deactivate()
        self.model.weighted_objective.activate()
        
        # 使用 CBC / Gurobi / GLPK 求解器
        for name in ('cbc', 'gurobi', 'glpk'):
            solver = pyo.SolverFactory(name)  # 与 pyomo.environ 一致，避免 pyomo.opt 与 pyomo.environ 混用
            if not solver.available():
                if _DEBUG_MODEL_SOLVE:
                    print(f"  [求解器] {name} 不可用 (solver.available()=False)，跳过")
                continue
            try:
                if name == 'cbc':
                    solver.options['seconds'] = 300
                elif name == 'gurobi':
                    solver.options['MIPGap'] = 0.01
                    solver.options['TimeLimit'] = 300
                else:
                    solver.options['seconds'] = 300
                results = solver.solve(self.model, tee=False)
                if results.solver.termination_condition in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.feasible):
                    sol = self.extract_solution()
                    _print_model_solution(name, results.solver.termination_condition, sol, "solver")
                    return sol
                if _DEBUG_MODEL_SOLVE:
                    print(f"  [求解器] {name} 未得到最优/可行解: {results.solver.termination_condition}")
            except Exception as e:
                if _DEBUG_MODEL_SOLVE:
                    print(f"  [求解器] {name} 求解异常: {e}")
                pass
        # 如果所有求解器都不可用或失败，使用启发式充电策略
        sol = self._heuristic_solution(weights)
        _print_model_solution("heuristic", None, sol, "heuristic")
        return sol

    def _heuristic_solution(self, weights):
        """
        启发式充电策略：当没有优化求解器时使用
        基于电价、SOC状态和车辆需求生成合理的充电计划
        """
        solution = {
            'charging_schedule': {},
            'soc_trajectory': {},
            'objective_values': {'cost': 0.0, 'health': 0.0, 'reliability': 0.0}
        }

        # 获取配置参数
        buses = self.config['buses']
        time_horizon = self.config['time_horizon']
        electricity_price = self.config['electricity_price']
        soc_initial = self.config['soc_initial']
        soc_required = self.config['soc_required']
        departure_times = self.config['departure_times']
        charger_max_power = self.config['charger_max_power']
        bus_max_power = self.config['bus_max_power']
        battery_capacity = self.config['battery_capacity']

        # 计算平均电价
        if isinstance(electricity_price, dict):
            prices = list(electricity_price.values())
        else:
            prices = list(electricity_price)
        avg_price = sum(prices) / len(prices) if prices else 0.5

        # 为每辆车生成充电计划
        for bus in buses:
            solution['charging_schedule'][bus] = {}
            solution['soc_trajectory'][bus] = {}
            current_soc = soc_initial.get(bus, 0.5)
            departure_time = departure_times.get(bus, time_horizon - 1)

            # 计算需要充电的能量 (kWh)
            required_soc = soc_required.get(bus, 0.8)
            energy_needed = max(0, (required_soc - current_soc) * battery_capacity.get(bus, 200))
            max_power = min(bus_max_power.get(bus, 120), max(charger_max_power.values()) if charger_max_power else 120)

            # 找到低电价时段进行充电
            low_price_slots = []
            for t in range(min(time_horizon, departure_time)):
                if isinstance(electricity_price, dict):
                    price = electricity_price.get(t, avg_price)
                else:
                    price = electricity_price[t] if t < len(electricity_price) else avg_price

                if price <= avg_price * 0.8:  # 电价低于平均水平的80%
                    low_price_slots.append(t)

            # 如果没有明显的低价时段，使用所有可用时段
            if not low_price_slots:
                low_price_slots = list(range(min(time_horizon, departure_time)))

            # 三档功率：取配置或默认 [0, 40, 120]，选最接近且不超过 max_power 的一档
            power_levels = self.config.get('power_levels', [0, 40, 120])
            if len(power_levels) != 3:
                power_levels = [0, 40, 120]
            valid_levels = [p for p in power_levels if 0 <= p <= max_power]
            if not valid_levels:
                valid_levels = [0]

            # 分配充电功率（取最接近需求功率的档位）
            energy_per_slot = min(energy_needed / max(1, len(low_price_slots)), max_power * 0.25)  # 15分钟 = 0.25小时
            power_per_slot = energy_per_slot / 0.25
            power_level = min(valid_levels, key=lambda p: abs(p - power_per_slot)) if valid_levels else 0

            # 选择充电桩（整段充电不换桩：固定一个桩）
            charger_id = list(charger_max_power.keys())[0] if charger_max_power else 'charger_1'

            total_energy = 0
            total_cost = 0

            for t in range(time_horizon):
                if t in low_price_slots and total_energy < energy_needed:
                    # 充电（使用三档之一，不换桩）
                    power = power_level if power_level <= max_power else (valid_levels[-1] if valid_levels else 0)
                    solution['charging_schedule'][bus][t] = {
                        'power': power,
                        'charger': charger_id
                    }
                    total_energy += power * 0.25
                    total_cost += power * 0.25 * (prices[t] if t < len(prices) else avg_price)

                    # 更新SOC
                    current_soc = min(1.0, current_soc + power * 0.25 / battery_capacity.get(bus, 200))
                else:
                    # 不充电
                    solution['charging_schedule'][bus][t] = {
                        'power': 0,
                        'charger': None
                    }

                solution['soc_trajectory'][bus][t] = current_soc

        # 估算目标值
        solution['objective_values']['cost'] = total_cost
        solution['objective_values']['health'] = 0.0  # 启发式策略下假设健康惩罚为0
        solution['objective_values']['reliability'] = sum(
            max(0, soc_required.get(bus, 0.8) - soc_initial.get(bus, 0.5))
            for bus in buses
        ) * 10  # 可靠性惩罚

        return solution

    def solve_mpc_step(self, weights, initial_state, predictions, horizon=None):
        """
        MPC 单步求解：在给定初始状态和预测下求解子问题。
        horizon: 优化时域，默认取 predictions 长度。
        """
        if isinstance(predictions, dict):
            price = list(predictions.get('electricity_price', [0.5] * 96))
        else:
            price = list(predictions) if hasattr(predictions, '__iter__') else [0.5] * 96
        if horizon is None:
            horizon = len(price)
        price = (price + [price[-1]] * horizon)[:horizon]  # 保证长度为 horizon
        soc_initial = initial_state.get('soc', self.config['soc_initial'])
        mpc_config = {
            'buses': self.config['buses'],
            'chargers': self.config['chargers'],
            'time_horizon': horizon,
            'soc_min': self.config['soc_min'],
            'soc_max': self.config['soc_max'],
            'soc_initial': soc_initial,
            'soc_required': self.config['soc_required'],
            'charger_max_power': self.config['charger_max_power'],
            'bus_max_power': self.config['bus_max_power'],
            'battery_capacity': self.config['battery_capacity'],
            'electricity_price': {t: price[t] for t in range(horizon)},
            'grid_limit': self.config['grid_limit'],
            'departure_times': {b: min(horizon - 1, self.config['departure_times'].get(b, horizon - 1)) for b in self.config['buses']},
            'power_levels': self.config.get('power_levels', [0, 40, 120]),
        }
        if 'available_time' in self.config:
            # 截取当前窗口的可用性
            at = self.config['available_time']
            mpc_config['available_time'] = {(b, t): (at.get((b, t), 1) if isinstance(at, dict) else 1) for b in self.config['buses'] for t in range(horizon)}
        sub_optimizer = MultiObjectiveChargingOptimizer(mpc_config)
        return sub_optimizer.solve_weighted_sum(weights)
    
    def _empty_solution(self):
        """求解失败时返回空解结构"""
        return {
            'charging_schedule': {i: {t: {'power': 0, 'charger': None} for t in self.model.TIME_SLOTS} for i in self.model.BUSES},
            'soc_trajectory': {i: {t: self.config['soc_initial'].get(i, 0.5) for t in self.model.TIME_SLOTS} for i in self.model.BUSES},
            'objective_values': {'cost': 0, 'health': 0, 'reliability': 0},
        }
    
    def solve_epsilon_constraint(self):
        """ε-约束法求解帕累托前沿"""
        pareto_solutions = []
        
        # 将电费成本作为主要目标
        main_obj = self.model.cost_obj
        
        # 对其他目标设置约束
        for epsilon_health in np.linspace(0, 100, 10):  # 电池健康约束值
            for epsilon_reliability in np.linspace(0, 50, 5):  # 可靠性约束值
                
                # 添加约束
                self.model.health_constraint = pyo.Constraint(
                    expr=self.model.health_obj <= epsilon_health
                )
                self.model.reliability_constraint = pyo.Constraint(
                    expr=self.model.reliability_obj <= epsilon_reliability
                )
                
                # 求解
                solver = pyo.SolverFactory('gurobi')
                results = solver.solve(self.model)
                
                if results.solver.termination_condition == pyo.TerminationCondition.optimal:
                    solution = self.extract_solution()
                    pareto_solutions.append(solution)
                
                # 删除约束，为下一次迭代准备
                self.model.del_component('health_constraint')
                self.model.del_component('reliability_constraint')
        
        return pareto_solutions
    
    def extract_solution(self):
        """从求解结果中提取充电计划"""
        solution = {
            'charging_schedule': {},
            'soc_trajectory': {},
            'objective_values': {
                'cost': pyo.value(self.model.cost_obj),
                'health': pyo.value(self.model.health_obj),
                'reliability': pyo.value(self.model.reliability_obj)
            }
        }
        
        for i in self.model.BUSES:
            solution['charging_schedule'][i] = {}
            solution['soc_trajectory'][i] = {}
            
            for t in self.model.TIME_SLOTS:
                # 充电计划
                charging_power = 0
                assigned_charger = None
                
                for j in self.model.CHARGERS:
                    if pyo.value(self.model.X[i, j, t]) > 0.5:
                        charging_power = pyo.value(self.model.P[i, j, t])
                        assigned_charger = j
                        break
                
                solution['charging_schedule'][i][t] = {
                    'power': charging_power,
                    'charger': assigned_charger
                }
                
                # SOC轨迹
                solution['soc_trajectory'][i][t] = pyo.value(self.model.SOC[i, t])
        
        return solution