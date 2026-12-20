"""参考 HTML 的学习核心；不依赖 GUI，可单独测试。"""
from __future__ import annotations

import math

WIDTH, HEIGHT = 4, 3
# 状态按行编号；动作索引依次为上、右、下、左，与界面四方向数值对应。
WALL, GOAL, BAD, START = 5, 3, 7, 8
GAMMA = 0.95
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ARROWS = ('↑', '→', '↓', '←')
ACTION_NAMES = ('上', '右', '下', '左')
NORMAL = tuple(s for s in range(12) if s not in (WALL, GOAL, BAD))


def terminal(s):
    return s in (GOAL, BAD)


def move(s, a):
    row, col = divmod(s, WIDTH)
    dr, dc = DIRECTIONS[a]
    row, col = row + dr, col + dc
    if not (0 <= row < HEIGHT and 0 <= col < WIDTH):
        return s
    return s if row * WIDTH + col == WALL else row * WIDTH + col


def reward(s):
    # 终点奖励叠加步进代价，因此实际奖励分别为 +0.96 和 -1.04。
    return -0.04 + (1 if s == GOAL else -1 if s == BAD else 0)


def coordinate(s):
    return f'({s % WIDTH + 1},{HEIGHT - s // WIDTH})'


def expected(s, a, values):
    total = 0.0
    for actual, p in ((a, .8), ((a + 1) % 4, .1), ((a + 3) % 4, .1)):
        nxt = move(s, actual)
        total += p * (reward(nxt) + (0 if terminal(nxt) else GAMMA * values[nxt]))
    return total


def reference():
    # 值迭代仅提供评估参照；训练时的动作选择仍由 Q 表与探索率决定。
    values = [0.0] * 12
    for _ in range(1000):
        updated = values.copy()
        for s in NORMAL:
            updated[s] = max(expected(s, a, values) for a in range(4))
        delta = max(abs(updated[s] - values[s]) for s in NORMAL)
        values = updated
        if delta < 1e-12:
            break
    actions = [[] for _ in range(12)]
    for s in NORMAL:
        scores = [expected(s, a, values) for a in range(4)]
        actions[s] = [a for a, v in enumerate(scores) if max(scores) - v < 1e-8]
    return values, actions


class Learner:
    """包含与 JavaScript 相同的 Mulberry32 随机数和抽样顺序。"""
    def __init__(self):
        self.baseline, self.optimal = reference()
        self.alpha, self.epsilon = .15, .25
        self.reset()

    def reset(self):
        self.q = [[0.0] * 4 for _ in range(12)]
        self.agent = START
        self.trail = [START]
        self.episodes = self.steps = self.episode_steps = 0
        self.history = []
        self.last = None
        self.random_state = 127
        self.awaiting_reset = False

    def random(self):
        mask = 0xFFFFFFFF
        self.random_state = (self.random_state + 0x6D2B79F5) & mask
        t = ((self.random_state ^ (self.random_state >> 15)) * (self.random_state | 1)) & mask
        t = (((t + (((t ^ (t >> 7)) * (t | 61)) & mask)) & mask) ^ t) & mask
        return ((t ^ (t >> 14)) & mask) / 4294967296

    def greedy(self, s, tie_random=False):
        # 训练可随机打破并列；展示和评估默认取首个并列动作，不消耗随机数。
        best = max(self.q[s])
        ties = [a for a, v in enumerate(self.q[s]) if abs(v - best) < 1e-12]
        return ties[int(self.random() * len(ties)) if tie_random else 0]

    def rmse(self):
        return math.sqrt(sum((max(self.q[s]) - self.baseline[s]) ** 2 for s in NORMAL) / len(NORMAL))

    def matches(self):
        return sum(self.greedy(s) in self.optimal[s] for s in NORMAL)

    def step(self):
        if self.awaiting_reset:
            self.agent, self.trail, self.episode_steps = START, [START], 0
            self.awaiting_reset = False
        s = self.agent
        explore = self.random() < self.epsilon
        a = int(self.random() * 4) if explore else self.greedy(s, True)
        u = self.random()
        actual = a if u < .8 else (a + 1) % 4 if u < .9 else (a + 3) % 4
        nxt = move(s, actual)
        r, old = reward(nxt), self.q[s][a]
        # 终止状态不自举；侧滑仍更新意图动作 a，而不是 actual。
        next_max = 0 if terminal(nxt) else max(self.q[nxt])
        target = r + GAMMA * next_max
        value = old + self.alpha * (target - old)
        self.q[s][a] = value
        self.agent = nxt
        self.trail.append(nxt)
        self.trail = self.trail[-28:]
        self.steps += 1
        self.episode_steps += 1
        self.last = dict(from_state=s, to=nxt, a=a, actual=actual, explore=explore,
                         old=old, alpha=self.alpha, target=target, value=value,
                         r=r, next_max=next_max, terminal=terminal(nxt))
        if terminal(nxt) or self.episode_steps >= 300:
            self.episodes += 1
            self.history.append([self.episodes, self.rmse()])
            self.history = self.history[-1000:]
            self.awaiting_reset = True
        return self.last

    def pretrain(self, count=120):
        while self.episodes < count:
            self.step()
        # 与原演示一致：预训练后回到起点，保留 Q、统计和最后事件。
        self.agent, self.trail, self.episode_steps = START, [START], 0
        self.awaiting_reset = False

    def snapshot(self):
        return dict(version=1, q=self.q, agent=self.agent, trail=self.trail,
                    episodes=self.episodes, steps=self.steps, episode_steps=self.episode_steps,
                    history=self.history, last=self.last, random_state=self.random_state,
                    awaiting_reset=self.awaiting_reset, alpha=self.alpha, epsilon=self.epsilon)

    def restore(self, data):
        """先完整校验，再替换状态，损坏文件不会留下半恢复状态。"""
        def number(x):
            return type(x) in (float, int) and math.isfinite(x)
        def state(x):
            return type(x) is int and 0 <= x < 12 and x != WALL
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('状态文件版本无效')
        q = data.get('q')
        if not isinstance(q, list) or len(q) != 12 or any(
            not isinstance(row, list) or len(row) != 4 or not all(map(number, row)) for row in q
        ):
            raise ValueError('Q 表无效')
        if not state(data.get('agent')):
            raise ValueError('智能体位置无效')
        trail, history = data.get('trail'), data.get('history')
        if not isinstance(trail, list) or not all(map(state, trail)):
            raise ValueError('轨迹无效')
        if not isinstance(history, list) or any(not isinstance(v, list) or len(v) != 2
                                               or not all(map(number, v)) for v in history):
            raise ValueError('曲线数据无效')
        for key in ('episodes', 'steps', 'episode_steps', 'random_state'):
            if type(data.get(key)) is not int or data[key] < 0:
                raise ValueError('计数器无效')
        if not number(data.get('alpha')) or not .01 <= data['alpha'] <= 1:
            raise ValueError('学习率无效')
        if not number(data.get('epsilon')) or not 0 <= data['epsilon'] <= 1:
            raise ValueError('探索率无效')
        last = data.get('last')
        if last is not None:
            if not isinstance(last, dict) or not state(last.get('from_state')) or not state(last.get('to')):
                raise ValueError('事件位置无效')
            if any(type(last.get(k)) is not int or last[k] not in range(4) for k in ('a', 'actual')):
                raise ValueError('事件动作无效')
            if not all(number(last.get(k)) for k in ('old', 'alpha', 'target', 'value', 'r', 'next_max')):
                raise ValueError('事件数值无效')
            if not all(type(last.get(k)) is bool for k in ('explore', 'terminal')):
                raise ValueError('事件标记无效')
        if type(data.get('awaiting_reset')) is not bool:
            raise ValueError('回合标记无效')
        self.q = [row[:] for row in q]
        self.agent, self.trail = data['agent'], trail[-28:]
        self.history = [row[:] for row in history[-1000:]]
        for key in ('episodes', 'steps', 'episode_steps', 'random_state', 'awaiting_reset', 'alpha', 'epsilon'):
            setattr(self, key, data[key])
        self.last = last.copy() if last else None
