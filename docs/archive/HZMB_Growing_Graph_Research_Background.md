# 生长图时序预测研究背景与文献记录

整理日期：2026-12-01

本文档记录此前讨论中具有长期参考价值的研究意图、HZMB 数据形态、预测对象及关键文献。它是科研背景记录，而非新对话 Prompt、软件开发规范或已经确定的论文方案。文中区分已确认的研究目标、历史讨论记录、候选研究设想与尚待核实的信息。

## 1. 研究意图（Research Intent）

### 1.1 博士研究背景

- 博士专业为土木工程，研究方向偏向智能建造。
- 生长图时序预测是博士论文中的一项独立研究课题，并非整篇博士论文的全部内容。
- 希望该课题更偏向计算机科学与人工智能领域的方法创新，而不是仅将已有 GNN 或时序预测模型应用于沉降预测。
- IEEE Transactions on Neural Networks and Learning Systems（TNNLS）是目前考虑的目标期刊，并非已经确定的唯一投稿选择。
- 港珠澳大桥沉管隧道（Hong Kong–Zhuhai–Macao Bridge, HZMB）提供实际工程数据和问题背景；希望所研究的方法能够推广至其他具有类似节点增长过程的数据集。

### 1.2 核心研究意图

研究生长图（Growing Graph / Expanding Graph）上的节点级未来时间序列预测（Node-level Time-Series Forecasting）。

区别于固定节点集合的图时序预测，重点关注：

- 节点随时间逐渐进入可观测图，节点集合及可利用关系发生变化。
- 节点具有不同的观测起点、历史长度及数据可用性。
- 新进入节点可能只有少量历史观测，如何利用已有节点的信息帮助其预测。
- 如何实现对训练阶段未见节点的归纳式预测（Inductive Forecasting）。
- 如何在图规模扩大后维持已有节点的预测能力。
- 如何合理利用物理结构信息，同时允许模型学习非局部的潜在预测关系。

**研究输出是各目标节点未来的连续数值时间序列，而非节点分类、链路预测、连接推断或图信号插值。** 后几类任务可以提供技术借鉴，但不能等同于本研究的预测目标。

### 1.3 已讨论的候选科学问题

| 内容 | 当前定位 |
|---|---|
| 生长图节点时序预测 | 已确认的研究主线 |
| 异质观测历史（Heterogeneous Observation Histories） | 重点候选科学问题 |
| 新节点冷启动（Cold-start Forecasting） | 重点候选科学问题 |
| 归纳式预测 | 重点候选研究方向 |
| 动态关系学习 | 候选模型机制 |
| 跨节点及跨历史时期的信息迁移 | 候选模型机制 |
| 物理结构先验引导 | 候选模型机制 |
| 持续学习、灾难性遗忘与在线参数更新 | 潜在方向，尚未确定是否纳入本项工作 |
| 理论分析、稳定性和泛化误差 | 潜在贡献，尚未确定具体形式 |

此前提出过一个候选任务表述：**Inductive Time-Series Forecasting on Growing Graphs with Heterogeneous Observation Histories**（面向异质观测历史的生长图归纳式时间序列预测）。该表述是讨论中的研究定位，不是已经完成查新或确定的论文标题。

结构先验是否必要、历史迁移是否有效、短历史是否构成关键瓶颈，均需通过基线和对照实验验证。当前没有确定最终神经网络架构、模型创新点或理论结论。

## 2. HZMB 数据的基本形态与预测对象

### 2.1 数据基本信息

| 属性 | 此前讨论记录 |
|---|---|
| 工程对象 | 港珠澳大桥沉管隧道 |
| 主要监测变量 | 沉降时间序列 |
| 原始整理文件 | `aligned_absolute_wide.csv` |
| 去重文件 | `aligned_absolute_wide_deduplicated.csv` |
| 起始日期 | 2012-07-26 |
| 结束日期 | 2019-12-31 |
| 历史记录行数 | 2715 行（此前记录） |
| 监测位置数量 | 67 个（此前记录，去重后的实际数量须核验） |
| 时间组织 | 日尺度、绝对日历日期对齐 |
| 文件结构 | Wide-format CSV，首列为日期，其余列为监测位置沉降序列 |
| 监测位置标识示例 | `CW1`、`E1S1`、`E1S2`、`CE1` |
| 缺失特征 | 节点首次有效观测日期不同，观测历史中可能存在内部缺失 |

以上为既有讨论记录，本次未重新读取原始 CSV，不能视为新的数据审计结果。原始采样机制、日尺度整理过程、实际日期覆盖、沉降单位和正负号工程含义仍需核实。

### 2.2 数据结构示意

下表仅用于表达数据形态，非真实数值或实际节点进入顺序。

| Date | CW1 | E1S1 | E1S2 | … | CE1 |
|---|---|---|---|---|---|
| t1 | x | NaN | NaN | … | NaN |
| t2 | x | x | NaN | … | NaN |
| t3 | x | x | x | … | NaN |
| t4 | x | x | x | … | x |
| t5 | x | NaN | x | … | x |

`x` 表示有效观测。首次有效观测之前的空值与节点进入后的缺测需要区别处理。首次有效观测日期不必然等于实际安装、建造或开始运营日期。

### 2.3 节点粒度与工程结构

此前讨论的工程层次：Tunnel → Element → Spatial Segment → Monitoring Point。

`E1S1` 等标识包含 Element 和 Spatial Segment 信息，但空间分段与实际监测点之间的对应关系须由工程资料确认。

| 候选节点定义 | 优点 | 局限 |
|---|---|---|
| Element（整节沉管） | 具有整节沉管的工程结构含义 | 可能需要聚合多个序列，减少节点数量并损失局部变化 |
| 原始监测位置或 Spatial Segment | 直接保留原始序列及观测起点 | 需要明确所属 Element、空间关系及真实监测对象 |

目前倾向于将每个原始监测序列对应的监测位置作为节点，以 Element 和 Spatial Segment 作为结构属性；尚未正式确定最终粒度。层次图是可选扩展，不是现阶段必要条件。

曾讨论的空间顺序为 `CW1 → E1S1 → E1S2 → … → E2S1 → … → CE1`。这一顺序须核实后才能作为真实物理邻接依据；命名顺序本身不能证明工程连接或力学关系。

### 2.4 生长图及观测可用性

设完整物理节点集合为 $V^{phys}$，节点 $i$ 的首次有效观测时间为 $b_i$。候选定义为：

$$V_t=\{i\in V^{phys}:b_i\le t\},\qquad G_t=(V_t,E_t).$$

若节点进入后保持其身份，则 $V_{t-1}\subseteq V_t$。节点暂时缺测不等于节点退出图。

观测掩码 $m_i(t)$ 表示时刻 $t$ 是否具有有效且可用的观测。节点年龄 $a_i(t)=t-b_i$ 表示自首次有效观测以来的时长，不等于实际有效观测数量；还需区分历史覆盖率和缺测情况。

这一增长定义描述的是**可观测节点集合的增长**，不能直接解释为物理隧道结构的增长。真实的节点进入事件数量、时间分布及观测数据是否存在延迟发布，仍待审计。

### 2.5 预测对象和信息边界

在预测时刻 $t$，使用截至该时刻已经可获得的历史观测、有效性掩码及合法的结构属性，对已进入图且满足预测资格的节点预测未来 $H$ 个时间步：

$$\widehat{Y}_{t+1:t+H}=F_\theta(\mathcal I_t),\qquad \widehat{Y}_{t+1:t+H}\in\mathbb R^{|V_t^{target}|\times H}.$$

其中 $\mathcal I_t$ 为预测时刻可用的信息集合，$V_t^{target}$ 为目标节点集合。预测应关注新旧节点；默认不要求预测尚未进入图的未知节点。预测时域、最小历史长度、模型更新方式和未来标签缺失处理尚未确定。

### 2.6 物理信息与预测关系

| 图 | 含义 |
|---|---|
| $G^{phys}$ | 真实物理结构图或经验证的结构先验 |
| $G_t^{obs}$ | 随观测节点加入而增长的可观测图 |
| $G_t^{pred}$ | 服务于未来预测的关系图 |

物理结构关系与预测中的统计信息依赖并不等价。物理邻接可能为短历史节点提供有用先验，但不应未经验证地排除远距离信息利用。数据驱动关系也不能直接解释为真实力学连接。

可考虑的结构信息包括空间顺序、所属 Element、节点距离、接头类型、地质和基础条件，以及合法可用的环境变量。目前尚未掌握完整且经过核验的上述工程属性。

为了保持跨领域适用性，通用模型可考虑使用可选的结构先验，工程特有物理量作为额外输入。物理先验与学习关系融合是候选方法，不是已验证的创新点。

## 3. 前期相关性分析的辅助研究基础

### 3.1 计算思路

在统一绝对日历网格上，分别采用 30、60、90、120、180 天的非重叠时间窗口。每个尺度内只纳入完整有效的 Windowed Series，不填补缺失值，不跨缺测拼接，不跨尺度比较。

| 关系 | 定义 | 可能的信息利用意义 |
|---|---|---|
| A | 同一监测位置、不同时间窗口 | 自身其他历史时期的信息 |
| B | 不同监测位置、相同时间窗口（真实日期一致） | 其他节点同期历史信息 |
| C | 不同监测位置、不同时间窗口 | 跨节点、跨历史时期的信息 |

计算原始 Pearson、窗口内一阶差分 Pearson（差分不跨窗口边界）和 Spearman（并列秩正确处理）。固定尺度下 N 个有效序列的无向非自比较配对数满足：

$$N_A+N_B+N_C=N(N-1)/2.$$

保留全部结构配对及无效原因，不按阈值或 Top-k 删除，不以零替代 NaN。A/C 比较窗口内相对日序，不是同期比较或自动寻找最优时滞；相关性不代表因果关系、力学传播或绝对幅值相近。

### 3.2 研究定位

**相关性分析只承担辅助作用。** 其目的在于为后续利用其他节点其他时期、同一节点其他历史时期的信息提供探索依据，不是下一项论文的主要创新，也不要求未来模型必须使用 A/B/C 系数构图。是否能改善预测需要独立验证。

全历史相关矩阵属于描述性结果，不等于合法预测边。用于预测的历史检索、边权、节点属性、预处理参数均不得依赖预测时刻之后的信息。仅赋予边时间方向不能保证无泄漏。

### 3.3 已有技术规范基础

此前已形成 V2.1 的 01 Windowing、02 Correlation、03 Visualization 和 output 规范，涉及统一窗口、节点元数据、全量 HDF5 上三角主存储及 A/B/C/ALL 查询可视化。技术规范的存在不证明程序已运行成功，也不证明预测假设已经得到验证。

完整窗口准入规则适用于前期相关性分析，不应直接成为冷启动预测的唯一准入规则。新节点短于 30 天的合法历史仍可能用于预测，应另行建立因果预测样本生成流程。

## 4. 关键文献记录（Literature Record）

以下按讨论程度区分。第一组为此前重点讨论过的文献，但没有完整的个人阅读进度记录，不能断言均已精读完毕；第二组为曾检索推荐或调查的候选文献。本次未重新查验 DOI、出版状态及论文全文，正式引用前应核对原始出版物。

### 4.1 此前重点讨论的生长图基础文献

#### Learning Expanding Graphs for Signal Interpolation

- 作者：Das & Isufi。
- 来源：ICASSP 2022。
- 主要任务：扩展图连接学习及图信号插值；依据既有图和节点进入信息估计新节点连接。
- 研究价值：为节点集合增长、图信号处理及新节点连接建模提供基础。
- 与当前任务的区别：图信号插值不是未来节点时间序列预测。
- 此前记录入口：https://rc.signalprocessingsociety.org/conferences/icassp-2022/spsicassp22vid1747

#### Task-Aware Connectivity Learning for Incoming Nodes Over Growing Graphs

- 作者：Das, Hanjalic & Isufi。
- 来源：IEEE Transactions on Signal and Information Processing over Networks（TSIPN），2022。
- 主要任务：结合既有拓扑、图信号及下游任务，学习新进入节点的连接关系。
- 研究价值：为任务驱动的归纳式连接学习提供参考，帮助思考如何针对预测目标建立关系，而非仅按空间邻接构图。
- 与当前任务的区别：重点是连接学习以及插值、平滑等任务，不是节点未来多步时序预测。
- DOI：https://doi.org/10.1109/TSIPN.2022.3206578

#### Online Learning of Expanding Graphs

- 作者：Rey, Das & Isufi。
- 来源：IEEE Open Journal of Signal Processing（OJSP），2025。
- 主要任务：在新节点不断加入时进行在线图拓扑推断与更新。
- 研究价值：为扩展图的在线学习、新旧节点差异化更新和计算扩展性提供参考。
- 与当前任务的区别：主要输出为图结构，而非未来节点信号序列。
- DOI：https://doi.org/10.1109/OJSP.2025.3534692

### 4.2 此前调查的直接相关候选文献

| 文献 | 此前记录的发表来源 | 主要关注点 |
|---|---|---|
| [TrafficStream: A Streaming Traffic Flow Forecasting Framework Based on Graph Neural Networks and Continual Learning](https://doi.org/10.24963/ijcai.2021/498) | IJCAI 2021 | 传感器网络扩展与持续交通预测 |
| [Grow: Continual Spatiotemporal Learning for Traffic Forecasting over Expanding Road Sensor Networks](https://doi.org/10.1016/j.ipm.2026.105100) | Information Processing & Management，2026 在线、2027 刊期 | 参数高效持续预测、新旧节点联合预测 |
| [Cold-Start Traffic State Forecasting at Unseen Sensor Locations via Support-Conditioned Meta-Graph Learning](https://doi.org/10.3390/s26154995) | Sensors，2026 | 未见节点、短历史支持集、元图学习 |
| [Structure-Inductive Meta-Learning Empowers Partial-to-Global Traffic State Forecasting in Dynamic Sensor Networks](https://doi.org/10.1016/j.trc.2026.105564) | Transportation Research Part C，2026 | 可观测集合变化、部分到整体预测 |
| [Overcoming Catastrophic Forgetting in Dynamic Traffic Forecasting via Sub-Graph Continual Spatiotemporal Learning](https://doi.org/10.1109/JIOT.2026.3719001) | IEEE Internet of Things Journal，2026 | 持续学习、遗忘抑制 |
| [From XXLTraffic to EvoXXLTraffic: Scaling Traffic Forecasting to Sensor-Evolving Networks](https://arxiv.org/abs/2605.29768) | 2026 预印本（此前记录） | 长期传感器网络演化与预测基准 |

这些记录属于后续查新、精读及基线比较的参考，不代表用户已读完，也不代表已经确认所提出的研究方向具有新颖性。尤其应区分真实增长、模拟未见节点和固定物理图上的部分观测三个不同任务。

## 5. 公开数据集调查简记

| 数据集 | 研究用途 | 此前记录的资源 |
|---|---|---|
| PEMS3-Stream | 基于真实历史筛选构造的多阶段增长网络、持续预测 | https://github.com/AprLie/TrafficStream |
| EvoXXLTraffic | 长期、大规模传感器网络演化 | https://huggingface.co/datasets/yind7/EvoXXLTraffic |
| METR-LA、PEMS-BAY | 固定节点集合下模拟未见节点、冷启动和归纳泛化 | https://github.com/liyaguang/DCRNN |
| PEMS03/04/07/08 | 常规时空预测与规模对照 | https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets |
| HZMB | 工程验证、异质历史与实际观测起点差异 | 自有数据，公开授权尚未确认 |

此前已另行整理数据集调查文档 `TNNLS_Growing_Graph_Forecasting_Datasets_Survey.md`。此处仅记录索引性信息；下载可用性、许可证、真实节点加入时间、缺失处理、未来信息泄漏和同源数据重叠仍需实际审计。不能把模拟增长视为真实安装历史，也不能将同源 PeMS 数据自动视为独立数据域。

## 6. 尚待确认的研究信息

| 问题 | 当前状态 |
|---|---|
| HZMB 节点准确首次观测时间、增长事件数量与分布 | 尚待引用或核验实际数据审计结果 |
| 实际安装时间、首次记录时间、数据可用时间的关系 | 尚未确认 |
| 预测节点最终粒度 | 尚未确定，倾向原始监测位置 |
| 沉降单位、基准和观测整理方式 | 尚待工程资料确认 |
| 真实物理邻接、节点距离、接头及基础属性 | 未完整掌握 |
| 预测时域、输入历史长度、缺失掩码与样本划分 | 尚未确定 |
| 已完成预测基线及实验误差 | 当前没有足够证据记录 |
| 冷启动、动态关系学习、持续学习的主次关系 | 待实验与文献比较确定 |
| 最终模型、创新点及理论贡献 | 尚未确定 |
| 个人已精读的完整论文清单 | 未完整掌握，不能以推荐文献替代阅读记录 |

本文档仅保留研究背景、既有思考及参考信息。候选研究问题不构成固定的研究计划，具体方法及结论仍应由后续文献查新、真实数据审计和实验结果决定。
