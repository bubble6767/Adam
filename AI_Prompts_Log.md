[AI_Prompts_Log.md](https://github.com/user-attachments/files/36260262/AI_Prompts_Log.md)
# AI 结对编程记录 · Q-learning 网格世界

`本项目在开发过程中，深度使用了大语言模型进行代码辅助。以下是3次最具代表性的交互记录。`

![Q-learning 学习与评估数据流：学习只使用采样经验，值迭代仅用于独立评估](images/qlearning-ai-workflow.svg)

## 导航

- [01 · 交互一：生成 Q-learning 核心算法](#log-01)
- [02 · 交互二：完成可视化界面](#log-02)
- [03 · 交互三：修复全屏字体与布局问题](#log-03)
- [04 · 最终版本核对与总结](#verification)

---
<a id="log-01"></a>

## 01 · 交互一：生成 Q-learning 核心算法

### 1.1 提示词

```text
你是一名熟悉 Q-learning 的 Python 开发者。请根据参考 HTML，
实现一个用于网格世界演示的 Python 算法模块。

要求：网格为 4×3，保留墙、起点、两个终点和随机侧滑规则；
使用 ε-greedy 选择动作，每走一步更新一个 Q 值。
默认参数为 α=0.15、ε=0.25、γ=0.95。

算法和界面分开编写，算法文件命名为 qlearning_core.py。
提供单步、重置和预训练接口，并记录本步的动作、奖励及更新前后的 Q 值。
只使用 Python 标准库，关键部分添加中文注释。
```

### 1.2 AI 输出与采用结果

AI 生成了 `Learner` 类，并实现网格移动、动作选择和单步学习。最终程序每次只更新所选择动作的 Q 值；即使发生侧滑，也不会把更新对象误换成实际移动方向。

核心更新代码直接摘自最终 `Learner.step()`：

```python
        nxt = move(s, actual)
        r, old = reward(nxt), self.q[s][a]
        # 终止状态不自举；侧滑仍更新意图动作 a，而不是 actual。
        next_max = 0 if terminal(nxt) else max(self.q[nxt])
        target = r + GAMMA * next_max
        value = old + self.alpha * (target - old)
        self.q[s][a] = value
```

例如，旧 Q 为 0、奖励为 −0.04、下一状态最大 Q 为 0 时，新值为 `0 + 0.15 × (−0.04 − 0) = −0.006`。这也是界面单步演示可以核对的一种情况。

<details>
<summary><strong>展开完整算法输出</strong></summary>

```python
"""参考 HTML 的学习核心；不依赖 GUI，可单独测试。"""
from __future__ import annotations

import math

WIDTH, HEIGHT = 4, 3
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
```

</details>

### 1.3 人工介入与调整

审查意见：

1. 核对更新的是哪个动作。审查 `Learner.step()` 时，需要区分选择的动作 `a` 与侧滑后的实际方向 `actual`。更新应写入 `self.q[s][a]`，不能写入实际方向对应的表项。例如选择向右却向上侧滑，学习的仍是“选择向右”可能带来的结果。
2. 检查终点的计算边界。到达终点后，不能继续加上下一状态的未来收益，因此保留 `next_max = 0 if terminal(nxt) else max(self.q[nxt])`。可用简单数值复核：旧 Q 为 0、到达正终点获得 0.96、α 为 0.15 时，新 Q 应为 0.144。
3. 检查回合重置顺序。终点那一步应先保留位置和更新记录，再由 `awaiting_reset` 控制下一次 `step()` 返回起点。若在本步结束时立即复位，界面会跳回起点，无法停下来解释最后一次更新。

`本轮结果：形成独立算法模块；界面可以调用同一套算法完成单步和连续训练。`

---

<a id="log-02"></a>

## 02 · 交互二：完成可视化界面

### 2.1 提示词

```text
你是一名 Python 桌面界面开发者。请使用 Tkinter 为已有算法制作可视化界面，
并参考 UI/UX Pro Max 的设计建议，让界面适合大学课堂展示。

左侧展示 4×3 地图，每格分成四个方向，显示 Q 值、策略箭头和智能体轨迹。
右侧解释这一步的动作、奖励、目标值和新 Q 值，并能切换查看学习误差曲线。
提供单步、开始暂停、清空、批量训练和参数设置功能。

核心算法保持不变，新建 qlearning_studio.py，不覆盖原有界面文件。
同时生成运行预览，便于我们检查效果。
```

### 2.2 AI 输出与采用结果

AI 生成了 **Q-learning Studio** 界面。普通格子用四个三角形显示上、右、下、左动作的 Q 值；正负 Q 值、智能体与轨迹用不同颜色区分。右侧按“动作反馈 → 计算目标 → 更新 Q 值”解释一次学习，并可切换到误差曲线。

界面不重新编写学习算法，而是在 `Studio.take_step()` 中调用已有模型：

```python
        e=self.model.step()
        self.history_event=False
        self.status=f"已更新 {coordinate(e['from_state'])} 的「{ACTION_NAMES[e['a']]}」动作价值 · Ctrl+Enter 单步 / Esc 暂停"
        self.layout()
```

公式所需的数据由算法保存，界面读取这些值进行展示：

```python
        self.last = dict(from_state=s, to=nxt, a=a, actual=actual, explore=explore,
                         old=old, alpha=self.alpha, target=target, value=value,
                         r=r, next_max=next_max, terminal=terminal(nxt))
```

其中 `old` 是旧 Q，`target` 是更新目标，`value` 是新 Q。这样，图上的更新与右侧算式使用的是同一次学习结果。

### 2.3 人工介入与调整

审查意见：

1. 保证公式读取同一次更新的数据。界面应读取 `self.model.last` 中保存的 `old`、`alpha`、`target`、`value`，不能临时拿滑块上的新 α 重算上一步。例如上一事件使用 0.15，之后把参数改为 0.60，旧事件仍应显示 0.15，新参数只作用于下一步。
2. 防止重复创建播放任务。审查开始、单步和批量训练的调用顺序，确保切换前执行 `stop()`，并通过 `after_cancel()` 取消旧的播放与动画任务。否则多次操作可能叠加定时回调，使步数增长快于界面设定的速度。
3. 检查批量训练是否阻塞窗口。批量按钮不能用一个长循环一直训练到结束。最终代码每批最多执行 256 步，再通过 `root.after(1, chunk)` 把控制权还给窗口，让暂停、重绘和其他操作仍能响应。

本轮结果：界面完成地图、三步公式解释、误差曲线、参数调节、明暗主题及训练操作，同时继续复用原算法模块。

---

<a id="log-03"></a>

## 03 · 交互三：修复全屏字体与布局问题

### 3.1 提示词

```text
你是一名熟悉 Tkinter 布局和字体缩放的开发者。
我们决定采用 Studio 版，但试用时发现：全屏后文字仍然太小，
左侧移动地图过大，右侧学习曲线被挤成不合适的比例。

请让字体跟随窗口大小调整，合理分配地图和右侧面板的空间，
让曲线保持合适的宽高比。保留现有功能和算法，
修改后检查普通窗口、全屏、小窗口及课堂大字模式。
```

### 3.2 AI 输出与采用结果

AI 检查后发现，原先右栏最大宽度固定为 490px，地图却会继续放大；字体也没有跟着窗口一起增长。最终调整了三处：

① 字号随窗口变化。窗口扩大时，控件和图中文字一起放大；“课堂大字”在此基础上进一步放大。

```python
        self.viewport_scale = max(1.0, min(1.8, w/1500, h/860))
```

② 按比例分配左右空间。公式页左、右约占 52%、48%；曲线页约占 44%、56%，给曲线更多宽度。

```python
        left_w = available*(.44 if self.view == 'curve' else .52)
        right_w = available-left_w
```

③ 曲线保持合适的形状。绘图区按 1.8:1 计算，不再直接拉伸填满一个又窄又高的区域。

```python
        plot_w=min(room_w,room_h*1.8)
        plot_h=plot_w/1.8
```

AI 还在运行检查中处理了切换视图、进入全屏时的重绘残影，并补充 F11 全屏切换。上述修改只涉及呈现与交互，没有改动 `qlearning_core.py`。

### 3.3 人工介入与调整

审查意见：

1. 从字号计算方式定位问题。全屏后字小，不能只把几个字号常量调大。需要检查 `scale` 和 `font()` 的调用链，让 `viewport_scale` 根据当前窗口宽高重新计算，并同步更新按钮和 Canvas 文字，避免窗口变大而字体仍停留在启动时的尺寸。
2. 把区域分配和曲线比例分开处理。右栏不应受 490px 最大宽度限制；公式页按约 52%／48%、曲线页按约 44%／56% 分配左右区域。曲线再使用 `plot_h = plot_w / 1.8` 保持绘图区比例，只调整显示几何，不改原始 RMSE 数据与计算方法。
3. 限制清除残影的额外重绘。整窗重绘不应在每一步训练时反复触发。检查 `signature` 判断，使窗口大小、视图、主题或大字模式变化时才安排这次重绘；同时核对缩放、切换视图前后的 Q 表和步数应保持不变，防止绘图操作意外触发学习。

本轮结果：完成窗口与字体适配、地图大小限制、右侧比例调整和曲线宽高比约束；全屏展示不再依赖启动时的固定字号。

---

<a id="verification"></a>

## 04 · 最终版本核对与总结

| 核对内容 | 最终实现 |
| :--- | :--- |
| 算法来源 | 本日志完整算法输出与最终 `qlearning_core.py` 一致 |
| 界面调用 | `qlearning_studio.py` 直接调用 `Learner.step()`，没有另写一套学习算法 |
| 公式展示 | 使用本步保存的旧值、奖励、目标值、学习率和新值；更改参数不重算旧事件 |
| 窗口适配 | 字号随窗口变化，左右面板按比例分配，曲线绘图区保持 1.8:1 |
| 验证范围 | 开发过程中检查了单步、暂停、批量训练、清空撤销、普通窗口与全屏；实际投影观看效果仍以课堂设备为准 |

这三次交互,本小组完成了从**表达需求、选择方案，到根据试用问题继续修改**的过程。AI 帮助我们完成代码生成和调试，我们负责确定实现方向、指出使用问题和控制修改范围。
