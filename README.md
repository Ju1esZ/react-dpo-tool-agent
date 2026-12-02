# Qwen3-8B ReAct 与 DPO 工具调用

本项目用 Qwen3-8B 驱动本地计算器和 BM25 检索器。先收集多轮 ReAct 轨迹并逐步评分，再用同一份偏好集训练三个 LoRA adapter，比较 β=0.05、0.1、0.3 在冻结测试集上的表现。

实跑覆盖 20 道冒烟题、192 道训练题和 100 道测试题。β=0.3 在该测试集上有 79 题链路成功，基线为 73 题。各组的分题型结果、错误率和逐题变化见 [对比表](outputs/stage4/comparison.md)。

源码包括 `src/`、`scripts/`、`configs/`、`tests/` 和 `docs/`。仓库也保存关键实验表、正式偏好集和部分逐题记录。运行脚本可生成其他本地产物。完整的分析包收录在 GitHub Releases，解压后可从 `START_HERE.md` 开始复核。

## 环境与一键运行

需要 Linux、Python 3.10 或更高版本、支持 BF16 的 NVIDIA GPU 和兼容的 CUDA 驱动，以及 Bash 和 curl。依赖固定在 [requirements.txt](requirements.txt)。实跑使用 RTX 6000D、PyTorch 2.8.0+cu128、Transformers 4.57.6、TRL 0.24.0 和 PEFT 0.18.1。

```bash
# 从项目根目录准备虚拟环境和固定版本权重
bash scripts/setup.sh

# Hugging Face 权重下载受限时，可从镜像下载分片并按同一 HF SHA-256 校验
bash scripts/setup.sh --mirror modelscope --direct-mirror

# 使用单卡依次完成所有阶段，输出到新的目录
MODEL_PATH=data/model OUTPUT_DIR=outputs/repro bash scripts/run_all.sh
```

本机已配置的虚拟环境复用了 CUDA 12 运行库，GPU 前向和反向检查见 [环境日志](outputs/setup/stage1-supervisor.log)。在这台机器上复用该环境时，先执行 `source outputs/setup/cuda_runtime.env`。标准安装使用 `scripts/setup.sh` 安装 PyTorch 所需的 CUDA 依赖。

`SEED` 默认 42。可以用以空格分隔的 GPU 编号并行运行采样、独立训练和 adapter 评测。本次采用以下设备配置。已有产物可在输入摘要与运行参数一致时续跑。切换种子或运行参数时可用新的 `OUTPUT_DIR` 隔离数据和结果。

```bash
source outputs/setup/cuda_runtime.env
MODEL_PATH=data/model OUTPUT_DIR=outputs/repro \
  SMOKE_GPU=0 BASELINE_GPU=0 SAMPLING_GPUS='1 2 3 6' \
  TRAIN_GPUS='0 1 2' EVAL_GPUS='0 1 2' bash scripts/run_all.sh
```

## 分阶段命令

这些命令使用同一个输出目录并按顺序运行。单阶段可通过对应的 Python CLI 调整参数，使用 `--help` 查看参数。

```bash
export MODEL_PATH=data/model SEED=42
CUDA_VISIBLE_DEVICES=0 bash scripts/stage1.sh --batch-size 20
BASELINE_GPU=0 SAMPLING_GPUS='1 2 3 6' MSAGENT_MODE=required bash scripts/stage2.sh
TRAIN_GPUS='0 1 2' bash scripts/stage3.sh
EVAL_GPUS='0 1 2' bash scripts/stage4.sh
.venv/bin/python -m scripts.verify_experiment --outputs outputs --data data/processed
```

## 模块与协议

| 模块 | 用途 |
|---|---|
| [src/tools](src/tools) | ToolRegistry、AST 白名单计算器及逐题的 BM25 检索 |
| [src/agent](src/agent) | Qwen 聊天模板、严格 JSON 校验、工具执行及错误重试 |
| [src/data](src/data) | 数据校验、冻结划分和同题偏好对构建 |
| [src/prm](src/prm) | 规则评分及独立提示下的冻结 Qwen 评审 |
| [src/train](src/train) | 动作序列的条件对数概率及 TRL 的 sigmoid DPO 损失 |
| [src/eval](src/eval) | 数值容差、问答 EM/F1、链路指标及逐题对比 |

每轮只接受一个 JSON 对象。计算器参数为 `{"expression":"12*(3+2)"}`，检索器参数为 `{"query":"entity or topic"}`，两者都要求 `thought`、`action` 和 `arguments`。结束轮要求 `thought`、`action:"finish"` 和字符串 `answer`。HotpotQA 检索范围是该题的官方 distractor 上下文，默认返回至多三个片段。

单题最多五轮。解析或执行错误作为 Observation 传回。日志覆盖 `invalid_json`、`tool_hallucination`、`arg_error`、`tool_runtime_error`、`loop_call`、`max_steps_exceeded`。最后一轮同时发生调用错误和预算耗尽时，两个计数各自保留。推理统一使用 `apply_chat_template(enable_thinking=False)`。评测用贪心解码，训练轨迹采样用温度 0.7。

## 数据与偏好

训练集包含 136 道 HotpotQA 训练题、50 道内置算术题和 6 道由 MSAgent-Bench 缓存适配的计算题。测试集包含 70 道 HotpotQA 验证题和 30 道内置算术题。三套题的 ID 与归一化题面互斥。算术题按生成模板构造，训练与测试共享部分模板。默认允许在 MSAgent-Bench 下载不可用时用内置算术补足，可设 `MSAGENT_MODE=required` 强制使用通过摘要校验的原始缓存。数据来源与文件摘要见 [数据清单](outputs/stage2/data_manifest.json)。[HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) · [MSAgent-Bench](https://www.modelscope.cn/datasets/iic/MSAgent-Bench/summary)

PRM 对协议错误和终答用规则评分。非空检索和计算步骤将规则分与冻结 Qwen 评审分按 0.4 和 0.6 加权。评审查看该步骤的 thought、action、observation 和前序工具证据，输出 0、1 或 2，映射到 0、0.5 或 1。轨迹分是所有轮次的均值。完整样例见 [逐步 PRM 轨迹](outputs/stage2/prm_example.json)。

每题采 4 条轨迹。正例必须链路成功、全程无错误且 PRM 均分至少 0.62。负例来自链路失败、协议错误，或 PRM 均分至多 0.70 且低于正例至少 0.18 的轨迹。同题共享 prompt，去除重复的负轨迹。768 条训练轨迹得到 75 对偏好，覆盖 40 道题。正负例平均 PRM 分别为 0.9380 和 0.5645。DPO 用每轮实际采到的动作 token 算对数概率，工具观察只影响后续动作的条件上下文。三组共享 LoRA rank 8、同一偏好集、两个 epoch 和 38 个优化步。[偏好集](outputs/stage2/preferences.jsonl) · [偏好统计](outputs/stage2/preference_stats.json) · [TRL DPOTrainer](https://huggingface.co/docs/trl/v0.24.0/dpo_trainer)

## 失败案例与 DPO/GRPO 对照

基线在 `arith-test-022` 算出了 7，但把它作为 JSON 数字提交，导致一次参数错误和一次重试。β=0.3 在同一题用字符串答案在两轮内结束。题目 `hotpot-5a80cf4c55429938b61421f6` 中，基线与 β=0.3 都重复了同一检索请求，随后均答错。四组均观察到零工具幻觉。评测只覆盖一个种子、一份 100 题测试集。[失败与恢复日志](outputs/stage4/failure_cases.jsonl)

| 维度 | DPO 在本项目中的做法 | GRPO 在同类任务中的做法 |
|---|---|---|
| 数据生成 | 固定同题离线偏好对，训练时可反复使用合规字符串答案与带参数错误的训练轨迹 | 从当前策略对同一问题重新采样一组工具轨迹，用组内奖励相对差异更新策略 |
| 负样本依赖 | 需要同题正例和有差异的负例。本次 192 道题中 40 道产出了合格偏好对 | 用组内低奖励轨迹提供相对负信号。全组都成功或都失败时仍可能缺少有效区分 |
| 多步信用 | 整条轨迹的动作对数概率共享偏好信号，重复检索的零分通过筛选影响该轨迹的标签 | 可在重复检索后立即给过程惩罚，并结合终答奖励计算组内相对优势。只给终答奖励时，定位重复调用仍有难度 |
| 算力开销 | 采样、工具执行及评分可离线完成，并由三组 β 共用 | 更新期间反复生成和执行工具，开销随组大小与轮数上升。对本项目而言，主要新增成本来自模型生成及评审 |

上表为基于实测失败案例的方法对照。实测数据来自基线与 DPO 的三个 β 配置。[DPO 原论文](https://arxiv.org/abs/2305.18290) · [DeepSeekMath 与 GRPO](https://arxiv.org/abs/2402.03300)

## 补充复测

额外冻结 200 道盲测题和 80 道开发题，以 ID 与归一化题面校验各套数据互斥。盲测含 140 道 HotpotQA 和 60 道算术题，沿用原版评分规则。原三组 DPO 在这 200 题上的最高链路成功率为 68.0%，对应基线为 66.5%。在原偏好集上用种子 43 和 44 补训 β=0.3，并按相同设置复测。[划分清单](outputs/followup/data/manifest.json) · [原三组盲测结果](outputs/followup/holdout_original.md) · [完整盲测结果](outputs/followup/holdout_extended.md) · [原 100 题补测](outputs/followup/original100_extended.md)

定向训练使用训练轨迹中的证据扩充正负对，覆盖终答跨度、计算器精度与桥接实体检索。附加模型及其中间检查点只用开发集选型。Top‑6 检索用相同检索配置的基线进行对照，开发集另测了证据提示和终答复核。[定向偏好审计](outputs/followup/data_audit.json) · [选型记录](outputs/followup/selection.json) · [开发集对照](outputs/followup/development.md) · [Top‑6 盲测对照](outputs/followup/holdout_topk6.md) · [HotpotQA 盲测错误分析](outputs/followup/qa_error_analysis.json)

```bash
.venv/bin/python -m scripts.extend_eval_data
bash scripts/followup_summary.sh  # 从已有补测轨迹重生成全部对比表
```

## 证据流程改进

在 100 道开发题上排查原 DPO 轨迹。30 道失败的问答题中，6 道漏检了至少一个支持文档，25 道的工具观察包含参考答案字面，12 道的预测与参考答案存在答案范围包含关系。这些情况可以重叠。3 道失败的算术题已经算出正确结果，终答因舍入或重新计算失分。[逐题诊断](outputs/grounded/diagnosis.json)

改进流程按输入是否提供候选文档选择工具路径。文档题先通过 BM25 取得完整文档，然后根据证据作答。比较人物、完整日期和明确计量单位只在观察中能唯一定位时补全。算术题要求模型提交完整计算式，由程序保留计算器的原始精度。输出记录模型原答、工具结果和规则补全，评测仍使用原来的 EM/F1 与工具成功定义。两套新增测试各 200 题，且与开发集、原测试和上一轮补测互斥。[数据清单](outputs/grounded/data/manifest.json) · [开发集对照](outputs/grounded/development.md) · [第一套盲测](outputs/grounded/holdout_comparison.md) · [第二套盲测](outputs/grounded/confirmation_comparison.md) · [原 100 题复测](outputs/grounded/original100_comparison.md) · [工具与评分审计](outputs/grounded/audit.json)

使用同一 β=0.3 adapter，完整文档与证据跨度流程在两套盲测合计从 254/400 提高到 278/400，增益为 6.0 个百分点，配对 95% 区间为 +2.5 至 +9.5 个百分点。原 100 题仍为 79/100，总体 F1 从 83.27% 提高到 85.13%。[两套盲测合并审计](outputs/grounded/audit.json)

## 单步偏好优化

Step-level DPO 在同一观察前缀下比较不同的第二跳检索或终答动作。项目实验记录包含任务划分、负例过滤、训练配置和配对评测的复现方法。[Step-level DPO 实验记录](docs/experiment_report.md)

语义复核后的完整动作实验从 500 道互斥 HotpotQA 训练题中发布 309 对偏好样本，覆盖 44 道题。原 400 题中，改进版 ReAct 基座与轨迹 DPO 均为 278/400，按开发集选出的完整动作单步 DPO 两个种子分别为 278/400 和 280/400。定向分歧和字段评分在共享的独立 1,000 题上分别得到 727/1000 和 729/1000，基座为 729/1000。对回放验证的纠错 token 增加排名损失后，两种子在原 400 题上为 280/400 和 277/400。单步 DPO 的准确率增益未达到双种子复验标准。[两次 Goal 的实验记录](docs/experiment_report.md) · [已复核偏好样本](outputs/step_dpo/preferences.jsonl)

```bash
source outputs/setup/cuda_runtime.env
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.rollout_grounded \
  --model data/model --adapter outputs/stage3/beta-0.3/adapter \
  --mode direct --project-spans --tasks outputs/grounded/data/holdout.jsonl \
  --output outputs/grounded_repro/holdout.jsonl
```

## 产物索引

| 阶段 | 路径 |
|---|---|
| 双工具自检与冒烟 | [单元测试日志](outputs/stage1/unit_tests.log) · [20 题完整轨迹](outputs/stage1/smoke.jsonl) · [冒烟验收](outputs/stage1/smoke.gate.json) |
| 数据、基线与 PRM | [数据清单](outputs/stage2/data_manifest.json) · [基线轨迹](outputs/stage2/baseline.jsonl) · [768 条轨迹](outputs/stage2/train_rollouts.jsonl) · [PRM 样例](outputs/stage2/prm_example.json) |
| DPO 权重与曲线 | [β=0.05](outputs/stage3/beta-0.05) · [β=0.1](outputs/stage3/beta-0.1) · [β=0.3](outputs/stage3/beta-0.3) · [训练验收清单](outputs/stage3/ablation_manifest.json) |
| 评测与失败案例 | [对比表](outputs/stage4/comparison.md) · [完整指标](outputs/stage4/comparison.json) · [失败与恢复案例](outputs/stage4/failure_cases.jsonl) |
| 工程验收 | [端到端审计](outputs/experiment_audit.json) |

## 源码与 GitHub 提交

| 路径 | 内容 |
|---|---|
| [src/agent](src/agent) · [src/tools](src/tools) | ReAct 循环、消息与 JSON 协议、BM25 检索、计算器、全文问答流程 |
| [src/data](src/data) · [src/prm](src/prm) | 数据划分、正负轨迹配对、过程打分 |
| [src/train](src/train) · [src/eval](src/eval) | 轨迹和动作级 TRL DPO、EM/F1、链路成功和逐题配对 |
| [scripts](scripts) · [configs](configs) · [tests](tests) | 环境安装、数据采样、偏好复核、训练、评测和项目自检 |
| [docs](docs) | 两次 Goal 的设置、实验统计和失败案例 |

在 GitHub 新建空仓库，复制它的 HTTPS 地址。本地工作目录已初始化 `main` 并暂存源码。从源码 ZIP 开始时，先在解压后的目录运行 `git init -b main`。首次提交需要设置 Git 姓名与邮箱，可用 GitHub 提供的 noreply 邮箱。

```bash
git add .gitignore README.md requirements.txt src scripts configs tests docs
git diff --cached --stat
git commit -m "Add ReAct tool agent and DPO experiments"
git remote add origin https://github.com/YOUR_ACCOUNT/react-dpo-tool-agent.git
git push -u origin main
```

分阶段运行所需的模型与数据通过项目脚本准备。复核已跑实验时，可以解压分析附件，用其中的 `START_HERE.md` 和逐题轨迹重算表格。
