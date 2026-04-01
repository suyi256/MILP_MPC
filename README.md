# 多目标充电优化与层次化控制

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

本项目实现**公交/车队多目标充电优化**，在给定电网与车辆约束下，协调**模型预测控制（MPC）**与**深度强化学习（DRL）**两种方法，通过层次化架构对外提供统一求解接口：控制端提供数据后即可得到充电方案。

---

## 项目概述

本系统同时优化三个核心目标：

- **成本最小化**：利用分时电价降低电费支出
- **电池健康保护**：通过控制充电模式减少电池退化
- **运营可靠性**：确保车辆在发车前达到所需SOC水平

系统采用层次化架构，高层DRL智能体可选择优化策略，MPC层使用数学规划模型执行滚动时域优化。

### 核心特性

- **多目标优化**：同时优化成本、电池健康和可靠性
- **层次化控制**：统一接口结合DRL策略选择和MPC执行
- **滚动时域规划**：基于MPC的方法实时处理不确定性
- **灵活求解器支持**：支持Gurobi、GLPK、CBC等多种求解器
- **可视化工具**：内置充电计划和SOC轨迹可视化

---

## 架构设计

```
┌─────────────────────────────────────────────────────────────┐
│                    层次化控制器                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   数据层    │→ │   策略层    │→ │      优化层         │  │
│  │  (输入)     │  │ (DRL智能体) │  │  (MPC + Pyomo模型)  │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
│                           ↓                                  │
│                  ┌─────────────────┐                         │
│                  │     结果输出     │                         │
│                  │ (充电计划/SOC)   │                         │
│                  └─────────────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

### 模块层次

1. **数据接口层**：接收并预处理控制端输入（当前SOC、电价、优化模式等）
2. **策略决策层（可选）**：DRL智能体选择高层策略（成本/健康/可靠性优先）
3. **优化执行层**：MPC在给定权重下进行滚动优化
4. **结果整合层**：汇总各步解，输出统一充电计划

---

## 项目结构

```
mul_target_test/
├── model_multiobjective.py       # 多目标优化模型（Pyomo）
├── ModelPredictiveController.py  # MPC滚动优化层
├── DRL_charging.py               # DRL环境与DQN智能体
├── hierarchical_controller.py    # 层次化控制器（对外入口）
├── config_example.py             # 示例配置
├── run_main.py                   # 主运行脚本
├── visualize_charging.py         # 可视化工具
├── requirements.txt              # Python依赖
└── README.md                     # 本说明文档
```

---

## 安装

### 环境要求

- Python 3.8 或更高版本
- 以下优化求解器之一：
  - [Gurobi](https://www.gurobi.com/)（推荐，性能最佳）
  - [CBC](https://github.com/coin-or/Cbc)（开源）
  - [GLPK](https://www.gnu.org/software/glpk/)（开源）

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/yourusername/mul_target_test.git
cd mul_target_test

# 安装依赖
pip install -r requirements.txt
```

---

## 使用方法

### 快速开始

使用默认配置运行示例：

```bash
python run_main.py
```

这将：
1. 从 `config_example.py` 加载配置
2. 运行层次化优化
3. 显示结果并生成可视化图表（`charging_schedule.png`）

### 代码调用

```python
from config_example import get_config
from hierarchical_controller import HierarchicalChargingController

# 初始化配置
config = get_config()

# 创建控制器
controller = HierarchicalChargingController(config)

# 准备输入数据
input_data = {
    'current_time': 0,
    'current_soc': {'bus_1': 0.3, 'bus_2': 0.5, 'bus_3': 0.2},
    'electricity_price': [0.18, 0.175, 0.18, ...],  # 96个时段（15分钟间隔）
    'optimization_mode': 'reliability_priority',   # 选项：cost_priority, health_priority, reliability_priority, balanced
    'use_drl': False,                              # 设为True启用DRL策略选择
}

# 求解优化
result = controller.solve(input_data)

if result['status'] == 'ok':
    schedule = result['charging_schedule']      # {车辆: {时段: {'功率': float, '充电桩': str}}}
    soc_trajectory = result['soc_trajectory']   # {车辆: {时段: soc}}
    summary = result['summary']                 # 总成本、总能耗、峰值功率
    objectives = result['objective_values']     # 成本、健康、可靠性数值
```

### 优化模式

| 模式 | 说明 | 权重分配 |
|------|------|----------|
| `cost_priority` | 成本优先 | 成本: 0.8, 健康: 0.1, 可靠性: 0.1 |
| `health_priority` | 健康优先 | 成本: 0.2, 健康: 0.6, 可靠性: 0.2 |
| `reliability_priority` | 可靠性优先 | 成本: 0.1, 健康: 0.2, 可靠性: 0.7 |
| `balanced` | 均衡模式 | 成本: 0.3, 健康: 0.5, 可靠性: 0.2 |

---

## 配置参数

系统通过Python字典进行配置。关键参数：

```python
config = {
    'buses': ['bus_1', 'bus_2', 'bus_3'],           # 车辆ID列表
    'chargers': ['charger_1', 'charger_2'],         # 充电桩ID列表
    'time_horizon': 96,                             # 总时段数（15分钟间隔 = 24小时）
    'prediction_horizon': 48,                       # MPC预测时域
    'mpc_control_horizon': 8,                       # MPC控制时域
    'soc_min': {'bus_1': 0.2, ...},                 # 最小SOC约束
    'soc_max': {'bus_1': 1.0, ...},                 # 最大SOC约束
    'soc_required': {'bus_1': 0.9, ...},            # 发车时要求的SOC
    'departure_times': {'bus_1': 80, ...},          # 发车时段
    'charger_max_power': {'charger_1': 120, ...},   # 充电桩功率限制（kW）
    'battery_capacity': {'bus_1': 384, ...},        # 电池容量（kWh）
    'grid_limit': 1000,                             # 电网功率限制（kW）
    'power_levels': [0, 40, 120],                   # 离散充电功率档位（kW）
}
```

---

## 数学模型

优化问题被建模为混合整数线性规划（MILP），包含三个目标分量：

### 目标函数

```
最小化: w₁ × 电费成本 + w₂ × 健康惩罚 + w₃ × 可靠性惩罚
```

其中：
- **电费成本**：基于分时电价的总电费
- **健康惩罚**：充电模式导致的电池退化成本
- **可靠性惩罚**：未满足发车SOC要求的惩罚

### 约束条件

- SOC动态方程和边界约束
- 充电桩功率限制
- 电网容量约束
- 发车时间要求
- 离散充电功率档位

---

## 可视化

系统生成全面的可视化图表：

- 电价时序曲线
- 各车辆充电功率计划
- 各车辆SOC轨迹
- 充电桩使用时间表

示例输出：

![充电计划](charging_schedule.png)

---

## 依赖项

- `numpy>=1.20` - 数值计算
- `torch>=1.9` - DRL深度学习框架
- `pyomo>=6.0` - 数学优化建模
- `matplotlib` - 可视化

---

## 贡献

欢迎贡献！请随时提交Pull Request。

---

## 许可证

本项目采用 MIT 许可证 - 详见 LICENSE 文件。

---

## 引用

如果在研究中使用本代码，请引用：

```bibtex
@software{ev_charging_optimization,
  title = {Multi-Objective EV Charging Optimization with Hierarchical Control},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/mul_target_test}
}
```

---

## 联系方式

如有问题或建议，请在GitHub上提交Issue。
