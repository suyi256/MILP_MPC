"""
根据求解结果 result 进行可视化：
- 电价随时间变化图
- 每辆车随时间的充电功率图
- 充电桩随时间使用图

result 期望结构（来自 HierarchicalChargingController.solve）：
- result['electricity_price']: list[float] 或 dict[int,float]（可选）
- result['charging_schedule']: {bus: {t: {'power': float, 'charger': str|None}}}
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _to_int_time(k: Any) -> Optional[int]:
    try:
        return int(k)
    except Exception:
        return None


def _normalize_schedule(result: Dict[str, Any]) -> Tuple[Dict[str, Dict[int, Dict[str, Any]]], List[int], List[str], List[str]]:
    """
    标准化 charging_schedule：
    - time key 统一转为 int
    - 返回 (schedule, time_slots, buses, chargers)
    """
    raw = result.get("charging_schedule", {}) or {}
    schedule: Dict[str, Dict[int, Dict[str, Any]]] = {}
    all_t: set[int] = set()
    chargers: set[str] = set()

    for bus, slots in raw.items():
        if not isinstance(slots, dict):
            continue
        bus_key = str(bus)
        schedule[bus_key] = {}
        for tk, act in slots.items():
            t = _to_int_time(tk)
            if t is None:
                continue
            if not isinstance(act, dict):
                act = {}
            p = float(act.get("power", 0) or 0)
            c = act.get("charger", None)
            c = str(c) if c is not None else None
            schedule[bus_key][t] = {"power": p, "charger": c}
            all_t.add(t)
            if c:
                chargers.add(c)

    buses = sorted(schedule.keys())
    time_slots = sorted(all_t) if all_t else list(range(96))
    charger_list = sorted(chargers) if chargers else ["charger_1"]
    return schedule, time_slots, buses, charger_list


def _get_price_series(result: Dict[str, Any], time_slots: List[int], default: float = 0.5) -> np.ndarray:
    """从 result['electricity_price'] 取电价，并对齐 time_slots。"""
    ep = result.get("electricity_price")
    if ep is None:
        return np.array([default] * len(time_slots), dtype=float)
    if isinstance(ep, dict):
        return np.array([float(ep.get(t, default)) for t in time_slots], dtype=float)
    if isinstance(ep, (list, tuple, np.ndarray)):
        arr = np.asarray(ep, dtype=float)
        out = []
        for t in time_slots:
            out.append(float(arr[t]) if 0 <= t < len(arr) else default)
        return np.array(out, dtype=float)
    return np.array([default] * len(time_slots), dtype=float)


def plot_charging(
    result: Dict[str, Any],
    title_prefix: str = "Charging Schedule",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    绘制三张图：电价曲线、每辆车充电功率随时间、充电桩使用情况。
    result: 控制器返回的字典，需包含 charging_schedule；电价从 result['electricity_price'] 读取。
    save_path: 可选，保存图片路径。
    show: 是否弹出显示窗口（默认 True）。在无界面环境可设为 False，仅保存图片。
    """
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Please install matplotlib: pip install matplotlib")
        return

    schedule, time_slots, buses, chargers = _normalize_schedule(result)
    if not schedule or not buses:
        print("No charging schedule in result, cannot plot")
        return

    T = len(time_slots)
    price_arr = _get_price_series(result, time_slots)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(title_prefix, fontsize=14)

    # 1) 电价曲线
    ax1 = axes[0]
    ax1.plot(time_slots, price_arr, color="C0", linewidth=1.5, label="Price")
    ax1.set_ylabel("Price (SGD/kWh)")
    ax1.set_title("Electricity Price Curve")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # 2) 每辆车充电功率
    ax2 = axes[1]
    for bus in buses:
        power_series = [schedule.get(bus, {}).get(t, {}).get("power", 0.0) for t in time_slots]
        ax2.step(time_slots, power_series, where="mid", label=bus, alpha=0.9)
    ax2.set_ylabel("Charging Power (kW)")
    ax2.set_title("Charging Power of Each Vehicle")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    # 3) Charging桩使用情况：横轴时间，纵轴充电桩，颜色/标签表示哪辆车在用
    ax3 = axes[2]
    # Create a mapping from charger to index for line colors
    charger_colors = plt.cm.tab10(np.linspace(0, 1, len(chargers)))
    
    # Plot each charger's utilization (which vehicle is using it)
    for charger_idx, charger in enumerate(chargers):
        # Track which vehicle is using this charger at each time slot
        utilization_series = []
        for t in time_slots:
            current_vehicle = None
            current_power = 0
            # Find which vehicle is using this charger at time t
            for bus in buses:
                act = schedule.get(bus, {}).get(t, {})
                p = float(act.get("power", 0.0) or 0.0)
                c = act.get("charger", None)
                if c == charger and p > 0:
                    current_vehicle = bus
                    current_power = p
                    break
            
            if current_vehicle:
                # Use bus index as numeric value for y-axis
                bus_idx = list(buses).index(current_vehicle) + 1
                utilization_series.append(bus_idx)
            else:
                # 0 means idle
                utilization_series.append(0)
        
        # Plot as step plot to show discrete changes
        ax3.step(
            time_slots, 
            utilization_series, 
            where="mid", 
            label=f"Charger {charger}",
            color=charger_colors[charger_idx],
            alpha=0.8,
            linewidth=2
        )
    
    ax3.set_xlabel("Time Slots")
    ax3.set_ylabel("Vehicle Index")
    ax3.set_title("Charger Utilization (0 = Idle, Number = Vehicle)")
    
    # Create custom y-ticks and labels
    if buses:
        y_ticks = [0] + list(range(1, len(buses) + 1))
        y_labels = ["Idle"] + [f"Vehicle {i+1}" for i in range(len(buses))]
        ax3.set_yticks(y_ticks)
        ax3.set_yticklabels(y_labels)
    
    ax3.legend(loc="upper right", ncol=2 if len(chargers) > 5 else 1)
    ax3.grid(True, alpha=0.3)
    
    # Format x-axis ticks
    if T > 1:
        ax3.set_xticks(np.linspace(0, T - 1, min(12, T), dtype=int))
        ax3.set_xticklabels([time_slots[int(x)] for x in np.linspace(0, T - 1, min(12, T), dtype=int)], 
                           rotation=45 if T > 6 else 0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"已保存: {save_path}")
    if show:
        plt.show()
