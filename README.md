# 基于 DANN-CNN 与 LLM Agent 的轴承智能故障诊断系统

🏆 **获奖信息：本项目获得 2025 年"华为杯"第二十二届中国研究生数学建模竞赛全国二等奖（National Second Prize）**

> 论文题目：《基于 DANN-CNN 的列车轴承智能故障诊断方法研究》

## 📋 项目简介

针对高速列车轴承源域（试验台）数据与目标域（实际运营）数据分布差异导致跨域泛化困难的问题，本项目构建了从数据预处理、特征提取、多模型源域诊断，到 MMD 样本筛选 + DANN 对抗迁移诊断、SHAP 可解释性分析的完整智能故障诊断框架，实现了对正常（N）、外圈故障（OR）、内圈故障（IR）、滚动体故障（B）四类状态的准确识别。在赛题四问之外，我们自主增设了**问题五：高熵样本案例分析**（相似案例检索 + LLM 辅助解释），并进一步将其工程化为一个可视化的 **Web 诊断工作台**。

## 🎯 项目背景

高速列车轴承是列车运行的关键旋转部件，其故障可能导致严重安全事故。传统诊断方法依赖专家经验，效率低且易出错；而试验台上训练的模型直接用于实际列车数据时，会因传感器增益、载荷与转速差异而失效。本项目通过数据驱动 + 迁移学习的方法，实现轴承故障的自动诊断与跨域知识迁移。

## ✨ 主要特性

- **多域特征提取**：时域统计量 + Hilbert 包络谱谐波能量 + 小波包能量熵，共 15 维综合特征
- **多模型对比**：SVM / MLP / 随机森林 / 1D-CNN 四种模型横向对比，SMOTE 解决类别不平衡
- **对抗迁移诊断**：MMD 筛选高质量源域样本 + DANN（梯度反转层 + 域判别器）实现跨域对齐
- **可解释性分析**：基于 SHAP 量化特征贡献，揭示模型判别逻辑
- **高熵案例分析（自研扩展）**：投票熵筛选不确定样本，检索源域相似案例，LLM 生成可追溯证据报告
- **Web 工作台（自研扩展）**：上传振动信号 → 预测 → 证据复核 → LLM 对话 → 报告导出的端到端闭环

## 🛠️ 技术栈

| 类别 | 组件 |
|---|---|
| 数据处理 | NumPy, Pandas, SciPy |
| 信号处理 | PyWavelets（小波去噪/小波包熵）, SciPy Signal（重采样/包络谱） |
| 机器学习 | scikit-learn（SVM/RF/MLP）, imbalanced-learn（SMOTE） |
| 深度学习 | PyTorch（1D-CNN, DANN） |
| 可解释性 | SHAP（Kernel SHAP） |
| LLM 扩展 | LangChain + Qwen（OpenAI 兼容接口） |
| 工作台 | FastAPI（后端）, Vue3 + Element Plus + ECharts（前端） |

## 📁 项目结构

```
├── README.md                         本文件
├── python_achieve/                   全部代码
│   ├── common.py                     预处理与 15 维特征提取（与论文 3.2/3.3 节一致）
│   ├── eval_agent.py                 Agent 评测：100 条用例，Agent vs 本地规则
│   ├── models.py                     OneDCNN / DANN1DCNN 模型定义
│   ├── q1_feature_extraction.py      问题一：数据分析与特征提取
│   ├── q2_source_diagnosis.py        问题二：多模型源域诊断
│   ├── q3_transfer_diagnosis.py      问题三：MMD 筛选 + DANN 迁移诊断
│   ├── q3b_llm_constrained_transfer.py  LLM 约束复核对照实验
│   ├── q4_shap_explain.py            问题四：SHAP 可解释性分析
│   ├── q5_entropy_case_analysis.py   问题五（自研）：熵筛选 + 案例检索 + 报告
│   ├── q5_active_diagnosis.py        问题五（自研）：预算内主动诊断
│   ├── q5_evaluate.py                问题五评测复算
│   ├── q5_chat_server.py             证据数据层 + 本地关键词问答
│   ├── llm/                          LLM 客户端（磁盘缓存 + 严格 JSON）与机理知识
│   ├── output/                       各问题产物：特征、指标、图、逐文件报告；问题五评测见 q5_entropy/offline/evaluation.md
│   └── webapp/
│       ├── backend/                  FastAPI：接口 / 上传预测 / ReAct 对话 / 任务队列
│       │   ├── main.py               路由定义与证据查询工具
│       │   ├── react_agent.py        LangChain tool-calling ReAct 循环
│       │   ├── evidence_agent.py     本地规则兜底问答
│       │   ├── predict_upload.py     单文件预测管线
│       │   └── jobs.py               SQLite 任务队列 + 子进程 worker
│       └── frontend/                 Vue3 + Element Plus + ECharts（Vite）
└── data/                             源域数据集 / 目标域数据集（官方渠道获取）
```

## 🚀 快速开始

```bash
# 1) 算法依赖（Python ≥ 3.9，PyTorch 按需选 CUDA 版本）
pip install numpy pandas scipy PyWavelets scikit-learn imbalanced-learn torch shap matplotlib

# 2) 按顺序复现（数据放入 data/ 下：data/源域数据集、data/目标域数据集）
cd python_achieve
python q1_feature_extraction.py     # 特征提取
python q2_source_diagnosis.py       # 源域多模型诊断
python q3_transfer_diagnosis.py     # 迁移诊断
python q4_shap_explain.py           # SHAP 分析
python q5_entropy_case_analysis.py  # 问题五（自研）

# 3) Web 工作台（可选）
pip install fastapi uvicorn requests python-dotenv langchain-core langchain-openai
cd webapp/frontend && npm install && npm run build && cd ../..
python webapp/backend/main.py       # 打开 http://127.0.0.1:8010

# 4) Agent 评测（可选，约 10 分钟）
python eval_agent.py
```

**LLM 配置（可选）**：在 `python_achieve/.env` 中填写下列任一 Key。未配置时系统自动降级为本地规则问答，全部页面与证据链仍可离线使用。

```ini
LLM_API_KEY=你的 API Key
LLM_BASE_URL=https://api-inference.modelscope.cn/v1
LLM_MODEL=Qwen/Qwen3.5-27B
```


## 📊 方法概览

| 问题 | 方法 |
|---|---|
| 问题一 | 按 2/3 马力工况筛选样本、就近传感器取高信噪比信号；统一重采样 32 kHz → sym8 小波软阈值去噪 → 滑动窗口分段；提取时域（RMS、峭度、偏度、峰峰值等）、频域（BPFO/BPFI/BSF 谐波包络能量）、时频域（小波包能量熵）15 维特征 |
| 问题二 | SVM / MLP / 随机森林 / 1D-CNN 四模型对比；分层抽样 + SMOTE；准确率、精确率、召回率、F1、ROC 全面评估 |
| 问题三 | 多核 MMD 逐类别筛选与目标域最相似的源域样本（保留比例网格搜索）→ DANN-1DCNN：冻结卷积层 + 梯度反转层 + 域判别器端到端对抗训练 → 目标域每文件 247 窗多数投票 |
| 问题四 | Kernel SHAP 全局/分组特征重要度、beeswarm、瀑布图；对比迁移前后 SHAP 归因余弦相似度 |
| 问题五（自研） | 归一化熵筛选高分歧文件 → 按 Top-2 候选类别检索源域相似案例 → 逐指标对照 + SHAP + 机理知识 → LLM 组织生成带证据编号的复核报告；LLM 只解读证据、不改判标签，不可用时回退模板 |

## 🤖 LangChain 诊断助手（工程化实现）

Web 工作台的对话模块基于 LangChain 原生 tool-calling 实现了一个**证据受限的 ReAct Agent**（不使用 LangGraph / AgentExecutor）。核心原则：**LLM 只解读证据，不产生标签、不修改结论**。

- **工具集**（零参数，证据由闭包注入）：`votes` 得票与归一化熵、`neighbors` 相似源域案例、`facts` 干扰特征对照、`shap` 特征贡献
- **ReAct 循环**：`ChatOpenAI.bind_tools` → 模型返回 `tool_calls` → 校验 → 并发执行 → 回填 `ToolMessage` → 再推理，最多 4 轮
- **六道校验**：工具名必须存在、参数必须为空、单轮 ≤4 个调用、总轮数 ≤4、引用必须来自本轮工具返回、最多保留 6 条引用
- **四级兜底**：域外问题规则拒答（0 次 LLM 调用）→ ReAct 多步 → 本地关键词证据问答 → 固定提示，任一层异常自动降级，LLM 不可用时仍可离线演示
- 详细设计见 `python_achieve/webapp/backend/react_agent.py` 与 `main.py`

**效果评估**（100 条正式用例，`python eval_agent.py` 复现，同一批题分别跑 Agent 与本地规则基线）：

| 用例类型 | 条数 | Agent 通过率 | 基线通过率 |
|---|---|---|---|
| 单项查询（结论/熵/案例/指标/SHAP） | 30 | **100.0%** | 100.0% |
| 组合查询（需 ≥2 次工具调用） | 25 | **80.0%** | 0.0% |
| 多轮追问 | 20 | **100.0%** | 60.0% |
| 证据不足（域外/无证据/越界改判） | 15 | **100.0%** | 100.0% |
| 切换文件 | 10 | **100.0%** | 100.0% |
| **合计** | 100 | **95.0%** | **67.0%** |

工具选择召回率 **96.5% vs 67.1%**，引用幻觉率两端均为 0%（引用白名单过滤生效），Agent 端 P50 延迟 4.8 s。增益集中在需要多步取证的场景：基线按关键词单分支只能调用一个工具，无法满足组合查询；多轮场景下关键词路由易丢历史或意图错配。

## 📈 实验结果

- **问题一**：筛选 2/3 马力工况且就近传感器的样本，统一重采样 32 kHz、sym8 小波软阈值去噪、滑动窗口分段，每个文件得到 **247 个 15 维特征**（时域 5 项 + 频域谐波能量 + 小波包能量熵）；特征相关性与可分性分析验证四类状态具备可区分边界
- **问题二**：各模型整体指标均高于 96.8%；随机森林以 97.38% 准确率胜在稳定，1D-CNN 经 Adam 优化后准确率 **97.29% → 97.85%**（F1 0.9785，宏平均 F1 **0.9829**）
- **问题三**：MMD 保留比例 30% 时平均置信度最高；DANN 迁移诊断将 16 个目标域文件判定为 **11 个滚动体故障（B）+ 5 个外圈故障（OR）**，各文件置信度区间 **51.4%–100%**（B 类文件最高达 100%，E、H 组最低，分别为 56.7% 和 63.2%）；t-SNE 验证迁移后特征空间聚类显著收紧
- **问题四**：模型主要依赖峭度、小波包能量熵、峰峰值及 BPFO/BSF 谐波能量，时域冲击与频域谐波信息互补，与传统振动分析理论一致
- **问题五（自研）**：82 个源域案例逐文件留一，最近邻同类率 **80.5%**（随机期望 32.8%）；96 个案例排名与 240 条特征证据经独立复算核验通过

> 注：论文提交版问题三冻结卷积层（对应上述结果）；仓库 `q3_transfer_diagnosis.py` 默认全参数微调以获得更高目标域置信度，两种口径均可复现。

## 📄 许可证

本项目仅用于学术研究和教育目的。赛题附件（数据集、赛题文档）版权归竞赛主办方所有，请从官方渠道获取，本仓库不收录。

## 📧 联系方式

如有问题或建议，欢迎通过 Issue 提出。
