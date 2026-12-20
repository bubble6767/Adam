# Q-learning Studio · 网格世界交互实验室

**走一步，看见一次学习。**

`42俱乐部`　`Python 3.10+`　`Tkinter`　`表格型 Q-learning`　`MIT`

本项目是“42俱乐部”小组为《计算机与专业基础研讨》大作业开发的桌面演示程序。
本项目面向“计算机科学基础概念可视化探索”综合实验，通过一个 **4×3 随机网格世界**，将动作选择、环境反馈、Q 值更新和策略变化放在同一套桌面界面中。学习者既可以从零单步观察，也可以批量训练后比较策略与误差。

[快速运行](#quickstart) · [界面与操作](#operation) · [课堂演示](#demo) · [团队分工](#team) · [需求与设计](Project_Requirements_and_Design.md) · [AI 结对编程记录](AI_Prompts_Log.md)

![Q-learning Studio 主界面：左侧动作价值地图，右侧三步更新解释](images/qlearning-studio-light.png)

*实际运行界面。右侧依次解释“选择动作与接收反馈 → 计算学习目标 → 更新所选动作的价值”。*

## 一、项目简介

Q-learning 通过与环境交互，逐步估计“在某个状态选择某个动作，长期来看有多好”。本项目不使用神经网络，而是用一张可直接查看的 **Q 表**呈现这一过程。

| 观察对象 | 程序怎样展示 | 学习者可以理解什么 |
| :--- | :--- | :--- |
| 动作价值 | 每个普通格子分成上、右、下、左四个三角形 | 同一个位置，不同动作有不同价值 |
| 随机环境 | 显示意图方向、实际方向与移动轨迹 | 选择某个方向，并不保证按该方向移动 |
| 一次学习 | 高亮更新项，逐项代入目标与 Q 更新公式 | 奖励如何影响一个具体的 Q 值 |
| 当前策略 | 用箭头显示当前贪心动作 | 学到的价值如何影响下一次选择 |
| 学习效果 | RMSE 折线与参考动作匹配数 | 数值估计与动作选择可以分别比较 |

**技术特点：** 算法与界面分离；仅依赖 Python 标准库；支持离线运行、全屏展示、主题切换、课堂大字和本地状态恢复。

<a id="quickstart"></a>

## 二、安装与运行指南

### 2.1 环境要求

| 项目 | 要求或说明 |
| :--- | :--- |
| Python | 建议 3.10 及以上；开发环境为 Python 3.13.17 |
| 界面库 | Tkinter；无需通过 pip 安装第三方运行依赖 |
| 操作系统 | 当前已在 Windows 环境验证；其他系统需具备可用的 Tkinter 环境 |
| 网络 | 程序运行不依赖网络服务或在线字体 |

### 2.2 启动程序

### 2. 运行步骤
打开终端（Terminal）或命令提示符，执行以下命令：
```bash
# 1. 克隆项目到本地
git clone https://github.com/bubble6767/Adam.git

# 2. 运行主程序
python qlearning_studio.py
```


首次启动会载入 **120 回合预训练样本**，便于立即观察结果；点击“从零开始”即可清空 Q 表。正常模式下，关闭窗口会保存当前实验，后续启动优先恢复已有状态。

### 2.3 临时演示与可选参数

```powershell
# 临时预览：不读取、不保存训练状态
python qlearning_studio.py --preview

# 以深色主题启动
python qlearning_studio.py --theme dark

# 减少智能体移动动画
python qlearning_studio.py --reduced-motion

# 指定独立实验存档
python qlearning_studio.py --state-file .\my-experiment.json
```

> **演示建议：** 课堂上使用 `--preview`，可以重复载入同一个预训练起点，也不会覆盖正常模式的实验存档。改变参数或操作顺序后，后续轨迹仍会相应变化。

<a id="operation"></a>

## 三、界面与操作指南

### 3.1 主要操作

| 目标 | 操作 | 说明 |
| :--- | :--- | :--- |
| 观察一次更新 | “单步执行”或 `Ctrl+Enter` | 执行一个动作并显示本步计算 |
| 连续学习 | “连续训练” | 再次点击暂停；速度在实验参数中设置 |
| 批量学习 | “+100 回合”／“+1000 回合” | 批量运行时显示“停止批量”，可随时中断 |
| 从零观察 | “从零开始” | 清空 Q 表、统计与轨迹 |
| 恢复误清空 | “撤销清空” | 恢复最近一次清空前的实验快照 |
| 查看某格 | 点击格子，或地图聚焦后用方向键、`Enter` | 查看该格四个动作的 Q 值 |
| 调整实验 | “实验参数” | 设置 α、ε、速度、箭头、轨迹与动画偏好 |
| 查看误差 | 右侧“学习曲线” | 与“更新过程”切换 |
| 全屏展示 | `F11` 或右上角全屏按钮 | 全屏时 `Esc` 退出；窗口模式下 `Esc` 暂停训练 |
| 放大文字 | “课堂大字” | 在自动适配基础上进一步放大 |

### 3.2 三个学习参数

| 参数 | 默认值 | 可以怎样理解 |
| :--- | ---: | :--- |
| 学习率 α | 0.15 | 本次新经验对旧 Q 值的影响程度；可调范围 0.01～1 |
| 探索率 ε | 0.25 | 随机选择动作的概率；可调范围 0～1 |
| 折扣因子 γ | 0.95 | 对未来收益的重视程度；本项目固定 |

每步时间可在 **50～1200ms** 内调整。参数变更作用于后续学习，右侧已经发生的事件仍使用当时的 α，不会被新参数重新计算。

### 3.3 学习曲线与全屏展示

![全屏学习曲线：地图与误差评估分区展示，图中文字随窗口增大](images/qlearning-studio-fullscreen-curve.png)

曲线页为右侧分配约 **56% 的主体宽度**，绘图坐标区保持 **1.8:1**。窗口变大时，文字同步放大；地图设置大小上限，避免挤占图表空间。

<details>
<summary><strong>如何读懂 RMSE 和“参考动作匹配”？</strong></summary>

- **RMSE：** 比较 9 个非终止可行状态的 `max Q` 与同环境值迭代参照值，越低表示数值越接近。
- **参考动作匹配：** 当前贪心动作属于参照最优动作集合的格子数，分母为 9。
- **两者不是同一个指标。** 动作排序可以已经正确，而 Q 值仍有数值偏差；零初始化时偶然匹配也不代表已经学会。
- **曲线不保证逐回合下降。** 固定学习率和随机采样都会带来波动，单次曲线不能当作严格收敛证明。

</details>

<a id="demo"></a>


## 四、项目结构与技术说明

```text
Adam/
├── qlearning_studio.py                 # 界面、解释面板与训练调度
├── qlearning_core.py                   # 环境规则、Q 表与参照计算
├── README.md                          # 运行与展示指南
├── Project_Requirements_and_Design.md  # 需求与设计
├── AI_Prompts_Log.md                   # AI 结对编程记录
├── LICENSE                            # MIT 许可
└── images/                            # 实际运行截图与架构示意图
```

详细规则、模块关系与验收标准见 [项目需求与设计文档](Project_Requirements_and_Design.md)。AI 使用与审查说明见 [AI_Prompts_Log.md](AI_Prompts_Log.md)。

## 五、代码托管与协作

| 仓库 | 访问权限 |
| :--- | :--- |
| [bubble6767 / Adam](https://github.com/bubble6767/Adam) | 公开 (Public) |

### 5.1 分支记录 (Branch History)

| 分支 | 用途与协作记录 |
| :--- | :--- |
| [`main`](https://github.com/bubble6767/Adam/tree/main) | 集成主分支 |
| [`import/docs`](https://github.com/bubble6767/Adam/tree/import/docs) | README 与需求文档提交分支；由 `sl228-ai` 提交，负责人 `bubble6767` 解决 AI 日志冲突后，通过 [PR #1](https://github.com/bubble6767/Adam/pull/1) 合并。 |
| [`import/screenshots`](https://github.com/bubble6767/Adam/tree/import/screenshots) | 运行截图提交分支；由 `hyun1102` 提交两张截图，负责人将图片移入 `images/` 后，通过 [PR #2](https://github.com/bubble6767/Adam/pull/2) 合并。 |
| [`import/diagrams`](https://github.com/bubble6767/Adam/tree/import/diagrams) | 架构与 AI 流程示意图提交分支；由 `zly-rjgc` 提交，负责人修正两张 SVG 的路径后，通过 [PR #3](https://github.com/bubble6767/Adam/pull/3) 合并。 |
| [`import/ai-log`](https://github.com/bubble6767/Adam/tree/import/ai-log) | 已建立的 AI 日志分支，仍停留在 `e3e41cf`，没有新增提交或对应 PR；实际 AI 日志由 `rafayel71288` 通过 `8c7bb14` 直接提交至 main。 |
| [`import/studio`](https://github.com/bubble6767/Adam/tree/import/studio) | 核心算法代码第二部分的分支:由`2953624980-prog`提交，负责人通过[PR #5](https://github.com/bubble6767/Adam/pull/5)合并。  |

### 5.2 核心提交记录 (Commit History) 与冲突解决 (PR)

| 提交 | PR 与处理记录 |
| :--- | :--- |
| `f5fdc75` | [PR #2](https://github.com/bubble6767/Adam/pull/2)，已合并。 |
| `9471d5c` | [PR #3](https://github.com/bubble6767/Adam/pull/3)，已合并。 |
| `e802674` | [PR #1](https://github.com/bubble6767/Adam/pull/1) 的冲突解决提交。具体冲突和解决见PR1下方的评论[Comment #1](https://github.com/bubble6767/Adam/pull/1#issuecomment-7665713164) |
| `224d6bb` | [PR #1](https://github.com/bubble6767/Adam/pull/1)，已合并。 |
| `a838615` | [PR #5](https://github.com/bubble6767/Adam/pull/5)，已合并。 |


> **冲突处理说明：** `import/docs` 删除了 `AI_Prompts_Log.md`，而 main 更新了该文件，形成删除／修改冲突。负责人 `bubble6767` 在文档分支合并 main，保留 main 的 AI 日志及文档分支的 README、需求文档修改，以 [`e802674`](https://github.com/bubble6767/Adam/commit/e802674) 提交解决结果；随后通过 [PR #1](https://github.com/bubble6767/Adam/pull/1)，以 [`224d6bb`](https://github.com/bubble6767/Adam/commit/224d6bb) 合并回 main。

<details>
<summary><strong>原始记录 · 展开全部 17 条提交</strong></summary>

| 提交 | 提交账号 | 原始提交说明 |
| :--- | :--- | :--- |
| [`47e91ff`](https://github.com/bubble6767/Adam/commit/47e91ff8caf5a9892f7fa01d7cc891cc1668bc21) | `bubble6767` | Initial commit |
| [`c1c699e`](https://github.com/bubble6767/Adam/commit/c1c699ed2d6a1bc3283f0cb80d9c27a31c5609f5) | `bubble6767` | add Project_requirements and AI prompts |
| [`edd3888`](https://github.com/bubble6767/Adam/commit/edd388807feabdcb5480277121d452b827ec7513) | `bubble6767` | project_requirements modified - topic confirmed |
| [`e3e41cf`](https://github.com/bubble6767/Adam/commit/e3e41cfe44b332e4fd16ff3d74259b27e254aed2) | `bubble6767` | docs: 修正图片引用路径 |
| [`cdcf16a`](https://github.com/bubble6767/Adam/commit/cdcf16a43c41adc202957613d913ef7ed52a1ce2) | `sl228-ai` | import/docs: add README.md、Project_Requirements_and_Design.md |
| [`8c7bb14`](https://github.com/bubble6767/Adam/commit/8c7bb144c9e1da834b1c8700175f8d88f71437b9) | `rafayel71288` | Add AI prompts log for Q-learning project |
| [`c816153`](https://github.com/bubble6767/Adam/commit/c8161536fed6b9b5f7c48d540227f71c9e11fd92) | `hyun1102` | 张家璇提交截图 |
| [`d74a6d7`](https://github.com/bubble6767/Adam/commit/d74a6d7dd8fe2875ea7b9908e056e70402e900b3) | `zly-rjgc` | 上传两张示意图 |
| [`0955200`](https://github.com/bubble6767/Adam/commit/09552000aa7ae182ee7eebca8b610dc299969bb2) | `bubble6767` | Rename qlearning-studio-light.png to images/qlearning-studio-light.png |
| [`b2f62e4`](https://github.com/bubble6767/Adam/commit/b2f62e483e7db7b9273580f8ced18c01cd79b807) | `bubble6767` | Rename qlearning-studio-fullscreen-curve.png to images/qlearning-studio-fullscreen-curve.png |
| [`4d81e62`](https://github.com/bubble6767/Adam/commit/4d81e62a5699a77405e380a01e441a313f99c25f) | `bubble6767` | Rename qlearning-architecture.svg to images/qlearning-architecture.svg |
| [`5c077d4`](https://github.com/bubble6767/Adam/commit/5c077d475b061c4a09a3273da7f89f46543e8b94) | `bubble6767` | Rename qlearning-ai-workflow.svg to images/qlearning-ai-workflow.svg |
| [`f5fdc75`](https://github.com/bubble6767/Adam/commit/f5fdc7545c29ebcc94030559214ffbcc91fca3bf) | `bubble6767` | Merge pull request #2 from bubble6767/import/screenshots |
| [`9471d5c`](https://github.com/bubble6767/Adam/commit/9471d5c58d1832b288052e6351359ea8978aa1a4) | `bubble6767` | Merge pull request #3 from bubble6767/import/diagrams |
| [`7737ddb`](https://github.com/bubble6767/Adam/commit/7737ddb2d05e2855514da52fba962b1d1a5d38bc) | `bubble6767` | Delete images/QLearning.png |
| [`e802674`](https://github.com/bubble6767/Adam/commit/e802674ba89795007e79e6e6cd55c0347978c12d) | `bubble6767` | merge: 解决文档分支与 main 的 AI 日志冲突 |
| [`224d6bb`](https://github.com/bubble6767/Adam/commit/224d6bbd44683b3efe30787acbfa5884bb01b3e4) | `bubble6767` | Merge pull request #1 from bubble6767/import/docs |
| [`68b8628`](https://github.com/bubble6767/Adam/commit/68b862817dd03d650bdf79b07d9b7a103a48a69d) | `bubble6767` | 添加commit Log |
| [`bad71df`](https://github.com/bubble6767/Adam/commit/bad71dfc1408514c5413d441465f37d6d280af85) | `bubble6767` | 添加 commit Log原始记录 |
| [`eccaf02`](https://github.com/bubble6767/Adam/commit/eccaf023bbf79703acc19f7155c697e3aa9b460f) | `bubble6767` | 添加演示视频 |
| [`e345a43`](https://github.com/bubble6767/Adam/commit/e345a436a66320d5869b537aad2bec7b1bdba39c) | `bubble6767` | 更改演示视频名称 |
| [`7b32b20`](https://github.com/bubble6767/Adam/commit/7b32b205bd9e5a16ae6d88c59e420bfbe865548d) | `2953624980-prog` | Add files via upload |
| [`df188d4`](https://github.com/bubble6767/Adam/commit/df188d480c86667e9190e5969943ea65a201c9f4) | `bubble6767` | Merge pull request #4 from bubble6767/import/studio |
| [`a838615`](https://github.com/bubble6767/Adam/commit/a8386150c2516c89c5d64e471a8fd22750bace2f) | `2953624980-prog` | docs(core): 补充环境奖励与动作选择规则注释 |
| [`64128c5`](https://github.com/bubble6767/Adam/commit/64128c56611999c0a06c043409c0b5f1f7157155) | `bubble6767` | Merge pull request #5 from bubble6767/import/studio |

</details>

### 5.3 成员账号对照

| GitHub 账号 | 成员 |
| :--- | :--- |
| `bubble6767` | 吴晞彤 |
| `sl228-ai` | 孙柳 |
| `rafayel71288` | 李鹏程 |
| `hyun1102` | 张家璇 |
| `zly-rjgc` | 赵丽媛 |
| `2953624980-prog` | 李坤彦 |

<a id="team"></a>

## 六、贡献者与团队分工

本项目由 **42俱乐部** 开发。

* **吴晞彤**（算法工程师／仓库负责人）：网格规则与学习核心；仓库管理、分支集成与冲突协调
* **李坤彦**（UI/UX 交互设计师）：地图、解释面板、主题和响应式布局
* **李鹏程**（算法工程师／训练控制）：单步、播放、批量训练、参数接口与状态衔接
* **孙柳**（技术文档工程师）：需求文档、AI 日志、README 与材料一致性检查
* **张家璇**（QA 测试与交付）：功能与边界验证、问题复核；按交付需要负责打包检查
* **赵丽媛**（媒体制作）：演示流程、成果录屏与讲解音频制作

## 七、常见问题与验证范围

<details>
<summary><strong>启动时报错，或实验状态与预期不同怎么办？</strong></summary>

- **提示找不到 `qlearning_core`：** 检查两份 Python 文件是否处于同一目录。
- **找不到主程序：** 进入包含 `qlearning_studio.py` 的源码目录再执行命令。
- **缺少 Tkinter：** 通过 Python 安装器或系统包管理器补齐 Tkinter；不要将它当作普通 pip 依赖。
- **打开后不是零状态：** 正常模式会恢复存档，首次启动也会预训练；点击“从零开始”即可归零。
- **希望每次演示从相同样本开始：** 使用 `--preview`。
- **参数与上一条算式中的 α 不同：** 上一事件保留旧参数，这是预期行为。

Windows 默认存档为 `%LOCALAPPDATA%\QlearningLab\studio-state.json`；其他系统位于用户主目录的 `QlearningLab/studio-state.json`。自定义路径使用 `--state-file`。

</details>

## 八、开源协议

本项目仓库采用 [MIT License](LICENSE)。使用、修改或分发时，请保留许可证和原版权声明。

