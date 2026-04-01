"""
示例配置：供层次化控制器与多目标优化器使用。
控制端可基于此结构传入或覆盖参数。
"""
import numpy as np

# 15 分钟时段，24 小时 = 96 时段
TIME_HORIZON = 96
BUSES = ['bus_1', 'bus_2', 'bus_3']
CHARGERS = ['charger_1', 'charger_2']

# 电价：简单峰谷（可被 input_data 中的 electricity_price 覆盖）
def default_electricity_price():
    price = []
    for t in range(TIME_HORIZON):
        h = (t // 4) % 24
        if 8 <= h <= 11 or 18 <= h <= 21:
            price.append(0.9)
        elif 0 <= h <= 5:
            price.append(0.4)
        else:
            price.append(0.6)
    return price

BASE_CONFIG = {
    'buses': BUSES,
    'chargers': CHARGERS,
    'time_horizon': TIME_HORIZON,
    'soc_min': {b: 0.2 for b in BUSES},
    'soc_max': {b: 1.0 for b in BUSES},
    'soc_initial': {'bus_1': 0.3, 'bus_2': 0.5 , 'bus_3': 0.2},
    'soc_required': {b: 0.9 for b in BUSES},
    'charger_max_power': {'charger_1': 120, 'charger_2': 120},
    'bus_max_power': {b: 300 for b in BUSES},
    'battery_capacity': {b: 384 for b in BUSES},
    'electricity_price': dict(enumerate(default_electricity_price())),
    'grid_limit': 1000,
    'power_levels': [0, 40, 120],  # 充电功率三档（kW）：0/低档/高档
    'departure_times': {'bus_1': 80, 'bus_2': 50 , 'bus_3': 40},
    'prediction_horizon': 48,
    'mpc_control_horizon': 8,
    'drl_decision_interval': 4,
}

def get_config(overrides=None):
    """返回合并后的配置。"""
    cfg = dict(BASE_CONFIG)
    if overrides:
        cfg.update(overrides)
    return cfg
