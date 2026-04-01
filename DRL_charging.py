import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

class ChargingEnv:
    """充电优化环境（OpenAI Gym风格）"""
    def __init__(self, config):
        self.config = config
        self.reset()
        
    def reset(self):
        """重置环境状态"""
        self.current_step = 0
        self.soc = {bus: self.config['initial_soc'][bus] for bus in self.config['buses']}
        self.charger_status = {charger: None for charger in self.config['chargers']}
        self.total_cost = 0
        self.battery_health_penalty = 0
        
        return self._get_state()
    
    def step(self, action):
        """
        执行动作，返回(next_state, reward, done, info)
        
        action: 字典 {bus_id: {'charger': charger_id, 'power': power_value}}
        """
        # 1. 执行充电动作
        self._apply_charging_actions(action)
        
        # 2. 更新SOC
        self._update_soc(action)
        
        # 3. 计算奖励
        reward = self._calculate_reward(action)
        
        # 4. 检查是否结束
        self.current_step += 1
        done = self.current_step >= self.config['max_steps']
        
        # 5. 获取新状态
        next_state = self._get_state()
        
        return next_state, reward, done, {}
    
    def _calculate_reward(self, action):
        """计算多目标奖励"""
        # 1. 电费成本（负奖励）
        cost = self._calculate_electricity_cost(action)
        
        # 2. 电池健康惩罚
        health_penalty = self._calculate_battery_health_penalty(action)
        
        # 3. 运营可靠性奖励
        reliability_reward = self._calculate_reliability_reward()
        
        # 4. 约束违反惩罚
        constraint_penalty = self._calculate_constraint_penalty(action)
        
        # 加权综合奖励
        w_cost = self.config.get('weight_cost', 0.4)
        w_health = self.config.get('weight_health', 0.3)
        w_reliability = self.config.get('weight_reliability', 0.2)
        w_constraint = self.config.get('weight_constraint', 0.1)
        reward = (
            -w_cost * cost
            - w_health * health_penalty
            + w_reliability * reliability_reward
            - w_constraint * constraint_penalty
        )
        
        return reward

    def _get_state(self):
        """返回当前状态向量（用于 DRL）。"""
        state = []
        for bus in self.config['buses']:
            state.append(self.soc.get(bus, 0.5))
        for _ in self.config['chargers']:
            state.append(1.0 if None in self.charger_status.values() else 0.5)
        state.append(self.current_step / max(1, self.config.get('max_steps', 96)))
        return np.array(state, dtype=np.float32)

    def _apply_charging_actions(self, action):
        """执行充电动作，更新充电桩占用。"""
        if isinstance(action, dict):
            for bus, act in action.items():
                charger = act.get('charger') if isinstance(act, dict) else None
                for c in self.config['chargers']:
                    if self.charger_status.get(c) == bus:
                        self.charger_status[c] = None
                if charger is not None and charger in self.config['chargers']:
                    self.charger_status[charger] = bus

    def _update_soc(self, action):
        """根据充电功率更新 SOC（15 分钟步长，效率 0.95）。"""
        dt = 0.25
        eff = 0.95
        caps = self.config.get('battery_capacity', {})
        if not isinstance(caps, dict):
            caps = {b: 100.0 for b in self.config['buses']}
        for bus in self.config['buses']:
            p = 0.0
            if isinstance(action, dict) and bus in action:
                act = action[bus]
                p = act.get('power', 0) if isinstance(act, dict) else 0
            cap = caps.get(bus, 100.0)
            self.soc[bus] = min(1.0, self.soc.get(bus, 0.5) + eff * p * dt / max(1e-6, cap))

    def _calculate_electricity_cost(self, action):
        """当前步电费。"""
        price = self.config.get('electricity_price', [0.5] * 96)
        idx = min(self.current_step, len(price) - 1) if price else 0
        p = price[idx] if isinstance(price, (list, tuple)) else 0.5
        total_power = 0.0
        if isinstance(action, dict):
            for bus, act in action.items():
                total_power += act.get('power', 0) if isinstance(act, dict) else 0
        return p * total_power * 0.25

    def _calculate_battery_health_penalty(self, action):
        """快充与极端 SOC 惩罚。"""
        penalty = 0.0
        pmax = self.config.get('bus_max_power', {})
        if not isinstance(pmax, dict):
            pmax = {b: 100.0 for b in self.config['buses']}
        for bus in self.config['buses']:
            p = 0.0
            if isinstance(action, dict) and bus in action:
                act = action[bus]
                p = act.get('power', 0) if isinstance(act, dict) else 0
            mx = pmax.get(bus, 100.0)
            penalty += (p / max(1e-6, mx)) ** 2
            s = self.soc.get(bus, 0.5)
            if s > 0.9:
                penalty += (s - 0.9) ** 2 * 10
            elif s < 0.2:
                penalty += (0.2 - s) ** 2 * 10
        return penalty

    def _calculate_reliability_reward(self):
        """运营可靠性：SOC 越接近需求越好。"""
        req = self.config.get('soc_required', {})
        if not isinstance(req, dict):
            req = {b: 0.8 for b in self.config['buses']}
        reward = 0.0
        for bus in self.config['buses']:
            r = req.get(bus, 0.8)
            s = self.soc.get(bus, 0.5)
            reward += 1.0 - max(0, r - s)
        return reward / max(1, len(self.config['buses']))

    def _calculate_constraint_penalty(self, action):
        """约束违反惩罚（功率、分配等）。"""
        penalty = 0.0
        grid_limit = self.config.get('grid_limit', 1e6)
        total_p = 0.0
        if isinstance(action, dict):
            for bus, act in action.items():
                total_p += act.get('power', 0) if isinstance(act, dict) else 0
        if total_p > grid_limit:
            penalty += (total_p - grid_limit) ** 2
        return penalty


class DQNAgent:
    """深度Q网络智能体"""
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95  # 折扣因子
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        
        # 创建Q网络和目标网络
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
    def _build_model(self):
        """构建神经网络"""
        model = nn.Sequential(
            nn.Linear(self.state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.action_size)
        )
        return model
    
    def act(self, state):
        """选择动作（ε-贪婪策略）"""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = torch.FloatTensor(state).unsqueeze(0)
        act_values = self.model(state)
        return torch.argmax(act_values[0]).item()
    
    def remember(self, state, action, reward, next_state, done):
        """存储经验回放"""
        self.memory.append((state, action, reward, next_state, done))
    
    def replay(self, batch_size=32):
        """经验回放训练"""
        if len(self.memory) < batch_size:
            return
        
        minibatch = random.sample(self.memory, batch_size)
        
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                next_state = torch.FloatTensor(next_state).unsqueeze(0)
                target = reward + self.gamma * torch.max(self.target_model(next_state)[0]).item()
            
            state = torch.FloatTensor(state).unsqueeze(0)
            target_f = self.model(state)
            target_f[0][action] = target
            
            # 训练模型
            self.optimizer.zero_grad()
            loss = nn.MSELoss()(self.model(state), target_f)
            loss.backward()
            self.optimizer.step()
        
        # 衰减探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def update_target_model(self):
        """更新目标网络"""
        self.target_model.load_state_dict(self.model.state_dict())