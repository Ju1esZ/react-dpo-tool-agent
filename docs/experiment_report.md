# ReAct 工具调用智能体实验记录

## 两次 Goal 的实验脉络

### 第一次 Goal · 实现并跑通 ReAct 和轨迹 DPO

1. 用 Qwen3-8B 实现五步预算的 ReAct 循环、严格 JSON 协议和错误重试。用 AST 白名单实现本地计算器，用 BM25 在 HotpotQA 给定的候选文档中检索。20 道冒烟题均生成了完整记录，其中 14 道链路成功，两种工具都成功执行过。
2. 用 192 道训练题生成 768 条轨迹，每题采样四次，温度 0.7。对每步运行规则与冻结 Qwen 组成的 PRM。正例要求链路成功、全程无错误且平均 PRM 至少为 0.62，负例来自终答失败、工具或协议错误，或过程分符合筛选条件的较差轨迹。共得到 75 对轨迹偏好，覆盖 40 道题。
3. 用 TRL 和 BF16 LoRA 训练 β=0.05、0.1、0.3，三组各训练两轮。在同一份 100 道测试题上用贪心解码比较。基座 ReAct 为 73/100，三组分别为 76/100、76/100、79/100。β=0.3 修正 6 题、丢失 0 题，平均轮次从 2.59 降到 2.38，参数错误从 21 次降到 0 次。四组算术同为 28/30，六题净增益都来自 HotpotQA。此结果来自一个种子和一份测试集。
4. 端到端审计回放了 20 条冒烟轨迹、768 条训练轨迹和四组共 400 条评测轨迹。PRM 实际参与打分与筛选。GRPO 部分依据本项目案例做定性比较。[原 100 题对照](../outputs/stage4/comparison.md) · [PRM 轨迹](../outputs/stage2/prm_example.json) · [工程审计](../outputs/experiment_audit.json)

### 两次 Goal 之间 · 修正检索与终答流程

同一 400 题上，Qwen3-8B 无工具直答为 60/400，未微调的普通 ReAct 答对 255 题，采用完整文档 BM25、证据范围补全和计算器原精度后答对 278 题，其中问答增加 21 题，算术增加 2 题。使用同一 β=0.3 轨迹 adapter 时，流程改动让 254/400 升到 278/400，配对增益为 +6.0 个百分点，95% 区间为 +2.5 至 +9.5。把流程固定为改进版以后，基座和轨迹 DPO 都是 278/400，轨迹 DPO 修正 3 道、丢失 3 道。[同题流程对照](../outputs/step_dpo/closed_book/comparison.json) · [轨迹模型流程审计](../outputs/grounded/audit.json)

### 第二次 Goal · 单步偏好优化与准确率复验

1. 冻结额外的 500 道 HotpotQA 多跳训练题。在相同消息前缀下对第二跳查询或终答动作按温度 0.8 采样四条。查询分支实际执行 BM25 并生成终答，终答分支直接按参考答案评分。动作层面的 DPO 只给这一步计算概率，后续轨迹用于确定标签。
2. 初版按字段多样性采样得到 400 对，覆盖 291 道题。后续复查发现一些 EM 错答实际是同一实体的别名、范围差异或歧义。最终发布版改用 500 道互斥难题的完整动作采样。核查 183 个候选错答字符串，人工接受 63 个，排除 95 个可兼容或证据不足的候选，并按题排除其余 25 个。正式发布 309 对，覆盖 44 道题，含终答 203 对、第二跳 106 对。431 个选中分支全部回放，协议错误占 0%。
3. 正式比较 β=0.1 和 0.3，各跑种子 42、43。共享 Qwen3-8B、LoRA r=16、alpha=32、BF16、学习率 1e-5、两轮训练，加入系数 0.1 的正例 NLL，按开发集选择配置。做过的额外对照包括证据排序、先做监督训练、只优化第一次分歧、提高实际错分支的正例概率和约束已答对的终答。提高覆盖率的证据排序和这几种训练对照都没有通过各自的独立确认。
4. 完整动作发布版在原 400 题上，基座与轨迹 DPO 均为 278/400，选出的 β=0.1 两种子为 278/400 和 280/400。它们在第一批独立 1,000 题上得 728/1000 和 726/1000，基座为 722/1000，配对 95% 区间分别为 0.00 至 +1.20 和 −0.10 至 +1.00 个百分点。混合采样版一度在原 400 题达到 286/400 和 284/400，但在另一批独立 1,000 题为 735/1000 和 735/1000，基座为 732/1000，两个区间均为 −0.70 至 +1.30 个百分点。
5. 原 400 题中，基座答对了 120 道算术中的全部 120 道，以及 280 道问答中的 158 道。122 道答错的问答在首次检索时都拿到了标注的支持文档。训练集的 182 道贪心错题中，完整动作采样只能在 50 道产生合格正例，发布集最后覆盖其中 15 道。当前证据指向证据串联、答案范围和真实纠错样本覆盖。88% 对应 352/400，若算术维持 120/120，问答需要从 158/280 增到 232/280。[正式偏好集](../outputs/step_dpo/preferences.jsonl) · [完整动作对照](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json) · [混合采样对照](../outputs/step_dpo/semantic_preferences/dpo/comparison.json)
6. 使用同一批 309 对训练定向分歧和字段评分模型。两方法各自的开发集最优 β 都为 0.3。四个选中模型均为 279/400；在共享的新 1,000 题上，两种方法各得 727 和 729 题，对照基座为 729 题。随后给回放证实可纠错的 token 增加排名损失，原 400 题两个种子分别为 280/400 和 277/400。第二次 Goal 的实现、数据与主评测已验收，可复现的准确率增益这一目标仍未达到。[同题配对复盘](#追加实验的同题配对复盘) · [排名损失复测](#在训练回放确认的分歧处增加排名损失)
7. 针对未覆盖的 167 道训练错题补采，人工确认 4 道新题并做同种子对照。扩到 313 对后，两种子在原 400 题上为 278 和 281 题，四道新增题在自由生成时仍全部答错。强制提供正例思考后，三道题可以答对；只干预首次分歧 token 时，四道都仍答错。随后做训练正例的证据核查，得到 309 对、46 道题的后续候选集。该候选集尚无训练或评测结果。[覆盖率及动作诊断](#在原偏好集未覆盖的基座错题上补采) · [正例复核版本清单](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/manifest.json)

## Step-level DPO 方法与复现

原始 ReAct 的 100 题对比从 73/100 提升到 79/100。后来采用完整文档 BM25、基于观察的答案跨度补全，以及计算器结果原精度保留。在这个改进流程和同一 400 题上，纯基座和旧轨迹 DPO 均为 278/400。旧 adapter 相对纯基座修正 3 题、丢失 3 题，配对 95% 区间为 −1.25 至 +1.25 个百分点。本轮固定评分和原 400 题，检查对检索查询或终答的单步偏好训练能否带来增益。[原始 100 题](../outputs/stage4/comparison.md) · [改进流程复测](../outputs/grounded/audit.json) · [确认集纯基座](../outputs/step_dpo/eval/direct-base-confirmation.jsonl)

训练集从 HotpotQA distractor 的训练分区抽出 500 道需要两个以上支持文档的题。冻结时按题目 ID 和规范化题文排除已有训练、冒烟、开发、测试和确认样本。初始轨迹和分支都用完整文档 BM25。训练标签与支持文档标注只用于筛选和计分，不进入模型提示。既有的 400 题已用于此前项目的流程评测，本轮仅在训练和开发配置冻结后对新权重重评。[数据清单](../outputs/step_dpo/data/manifest.json)

- **分支采样**。常规温度 0.8、K=4 的试采覆盖 84 道训练题，只产生 11 对，很多候选只改写了思考。正式采样先从该题的贪心草稿识别 JSON 字段边界，再在同一消息前缀下改变字段内的 token 路径。一条分支在字段内继续温度 0.8 采样，其余三条以字段位置上的条件 logits 按温度 0.8 无放回抽取替代 token，再用同温度生成其余内容。候选 token 的备选池不使用参考答案。这四条是有多样性约束的模型候选，用于构建训练对。
- **第二跳检索**。第一跳 BM25 观察与原问题组成共同前缀，分支发生在候选查询的 `query` 字段。每个查询实际执行 BM25 并重新排列完整文档，随后贪心生成终答。同一道题中完全相同的文档排序复用贪心续答。入选正负查询必须不同，且实际返回的文档顺序不同。
- **终答提取**。第一跳观察同时含支持文档和参考答案文本时，在共同文档前缀的 `answer` 字段进行分支。是非题要求支持文档齐全。优先保留仍有部分词匹配的错误答案以覆盖完整姓名、实体和日期粒度错误。
- **偏好标签**。筛选要求正例在规则补全前后均为 EM=F1=1，工具成功且无协议错误。负例必须有完整终答，补全前后均为 EM=0 且 F1<1，也不含协议错误。额外剔除明确的日期、单位、缩写等价写法，以及没有文档依据的单字母拼写变动。抽取训练对时优先覆盖独立题，优先选择能复现贪心错误答案或贪心查询的负例。人工同义复核仍有价值。本轮的格式样本混合比例为 0。
- **单步损失**。同一个前缀在两侧共享。训练仅对所选的一个 assistant JSON 动作及其结束 token 计算概率，后续观察和续答只决定标签。冻结参考模型使用同一 Qwen3-8B 基座，四组共用逐对参考概率缓存。TRL sigmoid DPO 增加系数 0.1 的正例 token 平均负对数似然。完整文档不截断，LoRA rank 16、alpha 32、BF16、学习率 1e-5、两轮训练。β 取 0.1 和 0.3，均运行种子 42 和 43，每个 optimizer step 的有效批量为 8。
- **评测对照**。原流程在一次检索后直接作答。另一路在同一批完整文档上让模型实际决定第二跳检索，评估学到的查询策略。HotpotQA distractor 提供每题 10 篇候选文档，这一路的查询通常改变排序，所有全文依然交给终答模型。每路内基座、旧轨迹 DPO 和四组新权重使用相同工作流、temperature=0、Top-10 完整文档和同一 400 题。原流程的 100 道开发题仅用于选择 β，按两种子平均链路成功率、F1、较小 β 的顺序判断。两路的增益均使用各自的纯基座作逐题配对。

优化损失为 $-\log\sigma(\beta[\Delta_+-\Delta_-])+0.1\,\mathrm{NLL}_{+}$，其中 $\Delta_\pm=\log\pi_\theta(a_\pm\mid p)-\log\pi_{\mathrm{ref}}(a_\pm\mid p)$。$p$ 是完全共享的消息前缀，$a_\pm$ 各是一个 JSON 动作。DPO 使用已经采好的离线偏好，训练时不会再调用检索器。

从项目根目录运行。其中 1、2、3、6 为本次实验使用的 CUDA 设备编号。单卡复现时依次运行四个采样分片，再将最后一条命令的设备参数设为 `--gpus 0`。

```bash
source outputs/setup/cuda_runtime.env
.venv/bin/python -m scripts.prepare_step_dpo
gpu_ids=(1 2 3 6)
pids=()
for i in "${!gpu_ids[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpu_ids[i]}" .venv/bin/python -m scripts.mine_step_preferences \
    --num-shards 4 --shard-index "$i" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || exit 1
done
.venv/bin/python -m scripts.mine_step_preferences --num-shards 4 --merge
.venv/bin/python -m scripts.run_step_dpo --gpus 1 2 3 6
```

偏好文件逐行保存同一消息前缀、正负单步动作的原始 token ID 以及两个分支的终答标签。采样台账保留全部四个候选和实际查询后的文档顺序。收到分析附件后，可在解压根目录用 Python 3 从原轨迹重算分数、配对变化和区间。

```bash
python3 -m scripts.compare_step_dpo --metadata-only
```

### 训练样例

| 决策 | 同前缀内的任务 | 正例 | 负例 |
|---|---|---|---|
| 终答提取 | Maine State Route 206 位于哪个县 | 输出 **Knox County** | 输出 **Washington County**，把观察里的 Washington 镇当成了县 |
| 第二跳检索 | 为《Modern Inventions》里机器人理发师配音的演员，中间名是什么 | 查询 `Cliff Edwards middle name`，把他的传记排到第 1，终答 **Avon** | 查询 `voice of robot barber in Modern Inventions middle name`，Cliff Edwards 的传记排到第 5。模型错取了第 3 篇中 Milhouse Van Houten 的中间名 **Mussolini** |

两条样例的训练 ID 分别为 `hotpot-5a834d4355429954d2e2ec88:finish:3:0` 与 `hotpot-5abd487a5542996e802b4765:second_hop:1:3`。原始前缀、动作及分支标签见偏好文件。第二跳的支持文档仍然保留在完整观察中。[初版偏好文件](../outputs/step_dpo/initial_preferences.jsonl) · [分支台账](../outputs/step_dpo/branches.jsonl)

<!-- step-dpo-results-start -->

## Step-level DPO 实验结果

原改进流程下，开发集选定配置的两个种子未同时取得正的盲测增益。现有证据仍不足以确认稳定增益。

额外训练集含 500 道 HotpotQA 题。筛得 400 对样本，覆盖 291 道独立题。
终答提取占 356 对（89.0%），第二跳检索占 44 对（11.0%）。协议类混合样本为 0，全部入选负例均为终答判错。
入选样本中有 48 道独立题的初始贪心终答判错。266 对终答负例与参考答案存在词重叠，13 对第二跳的正例把支持文档排得更靠前。
开发集预先选择 β=0.3，两个种子都进入下面的盲测。
链路成功同时要求 EM 正确和至少一次工具调用成功。错误表分母为每组 400 题，同一题可有多个错误。配对 Bootstrap 按测试批次及题型分层，不拆开同一道题的两个模型结果，重采样 10,000 次。区间和净增益单位为百分点。

| 开发集配置 | 成功 | F1 |
|---|---:|---:|
| Qwen3-8B 基座 | 75/100 | 86.34% |
| Trajectory DPO β=0.3 | 75/100 | 86.34% |
| Step-DPO β=0.1，种子 42 | 76/100 | 87.27% |
| Step-DPO β=0.1，种子 43 | 77/100 | 88.27% |
| Step-DPO β=0.3，种子 42 | 77/100 | 87.33% |
| Step-DPO β=0.3，种子 43 | 77/100 | 87.28% |

最后 20 个优化步中，四组训练的正例动作平均对数概率相对参考模型变化 -0.44 至 -0.06，负例变化 -5.41 至 -3.71。偏好间隔的扩大主要来自负例概率降低。这些数字来自训练批次。

### 原改进流程，第一跳检索后直接作答

| 模型 | Holdout | Confirmation | 共计成功 | EM | F1 | HotpotQA EM | 算术 EM | 平均步数 | 平均工具数 | 新增 / 丢失 | 净增益与 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B 基座 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | — | — |
| Trajectory DPO β=0.3 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] pp |
| Step-DPO β=0.1，种子 42 | 139/200 | 138/200 | 277/400 (69.25%) | 69.25% | 80.74% | 56.07% | 100.00% | 2.00 | 1.00 | 6 / 7 | -0.25 [-2.00, +1.50] pp |
| Step-DPO β=0.1，种子 43 | 140/200 | 139/200 | 279/400 (69.75%) | 69.75% | 80.98% | 56.79% | 100.00% | 2.00 | 1.00 | 7 / 6 | +0.25 [-1.50, +2.00] pp |
| Step-DPO β=0.3，种子 42 | 139/200 | 138/200 | 277/400 (69.25%) | 69.25% | 80.59% | 56.07% | 100.00% | 2.00 | 1.00 | 5 / 6 | -0.25 [-1.75, +1.50] pp |
| Step-DPO β=0.3，种子 43 | 139/200 | 139/200 | 278/400 (69.50%) | 69.50% | 80.84% | 56.43% | 100.00% | 2.00 | 1.00 | 5 / 5 | +0.00 [-1.50, +1.50] pp |

| 模型 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B 基座 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Trajectory DPO β=0.3 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1，种子 42 | 30.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1，种子 43 | 30.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3，种子 42 | 30.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3，种子 43 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### 完整文档流程，增加模型决策的第二跳检索

| 模型 | Holdout | Confirmation | 共计成功 | EM | F1 | HotpotQA EM | 算术 EM | 平均步数 | 平均工具数 | 新增 / 丢失 | 净增益与 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B 基座 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 81.25% | 57.14% | 100.00% | 2.70 | 1.70 | — | — |
| Trajectory DPO β=0.3 | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.43% | 57.50% | 100.00% | 2.70 | 1.70 | 7 / 6 | +0.25 [-1.50, +2.00] pp |
| Step-DPO β=0.1，种子 42 | 139/200 | 137/200 | 276/400 (69.00%) | 69.00% | 80.77% | 55.71% | 100.00% | 2.70 | 1.70 | 7 / 11 | -1.00 [-3.00, +1.00] pp |
| Step-DPO β=0.1，种子 43 | 139/200 | 138/200 | 277/400 (69.25%) | 69.25% | 81.50% | 56.07% | 100.00% | 2.70 | 1.70 | 8 / 11 | -0.75 [-3.00, +1.25] pp |
| Step-DPO β=0.3，种子 42 | 143/200 | 137/200 | 280/400 (70.00%) | 70.00% | 81.26% | 57.14% | 100.00% | 2.70 | 1.70 | 9 / 9 | +0.00 [-2.00, +2.00] pp |
| Step-DPO β=0.3，种子 43 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 81.45% | 56.43% | 100.00% | 2.70 | 1.70 | 6 / 8 | -0.50 [-2.25, +1.25] pp |

| 模型 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B 基座 | 30.00% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Trajectory DPO β=0.3 | 29.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1，种子 42 | 31.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.1，种子 43 | 30.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3，种子 42 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Step-DPO β=0.3，种子 43 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### 原基座答错与 Step-DPO 答对的案例

两例根据可核对的支持文档选取，分别涉及答案粒度与跨文档证据漏读。

#### hotpot-5ae0af5555429945ae95941e（confirmation，direct）

EMU Australia is best known for their unisex style boots that are typically made of what?

参考答案为 **Sheepskin**。

- **base**　终答「sheepskin and Merino Wool」，EM 0。检索「EMU Australia is best known for their unisex style boots that are typically made of what?」，排名前四为 EMU Australia、Ugg boots、Rod Hull、Tricorne → 「{"thought":"The text states EMU Australia is best known for sheepskin and Merino Wool products, with signature products being sheepskin boots. Ugg boots are described as a unisex style of sheepskin boot. The answer combines both entities.","action":"finish","answer":"sheepskin and Merino Wool"}」。
- **trajectory**　终答「sheepskin and Merino Wool」，EM 0。检索「EMU Australia is best known for their unisex style boots that are typically made of what?」，排名前四为 EMU Australia、Ugg boots、Rod Hull、Tricorne → 「{"thought":"The text states that EMU Australia is best known for their sheepskin and Merino Wool products, specifically sheepskin boots.","action":"finish","answer":"sheepskin and Merino Wool"}」。
- **seed42**　终答「sheepskin」，EM 1。检索「EMU Australia is best known for their unisex style boots that are typically made of what?」，排名前四为 EMU Australia、Ugg boots、Rod Hull、Tricorne → 「{"thought":"The text states EMU Australia is best known for sheepskin and Merino Wool products, with signature products being sheepskin boots. Ugg boots are described as a unisex style of sheepskin boot.","action":"finish","answer":"sheepskin"}」。
- **seed43**　终答「sheepskin」，EM 1。检索「EMU Australia is best known for their unisex style boots that are typically made of what?」，排名前四为 EMU Australia、Ugg boots、Rod Hull、Tricorne → 「{"thought":"The text states EMU Australia is best known for their sheepskin and Merino Wool products, specifically sheepskin boots.","action":"finish","answer":"sheepskin"}」。

#### hotpot-5ae394e05542990afbd1e18d（holdout，direct）

"The Fixer" is a song from an album produced by who ?

参考答案为 **Brendan O'Brien**。

- **base**　终答「The text does not mention the producer of Backspacer.」，EM 0。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **trajectory**　终答「The text does not mention the producer of Backspacer.」，EM 0。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **seed42**　终答「Brendan O'Brien」，EM 1。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the album Backspacer, which is mentioned in the excerpt about the band Pearl Jam.","action":"finish","answer":"Brendan O'Brien"}」。
- **seed43**　终答「not mentioned」，EM 0。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"not mentioned"}」。

[初版偏好样本](../outputs/step_dpo/initial_preferences.jsonl) · [采样统计](../outputs/step_dpo/preference_stats.json) · [完整逐题统计及置信区间](../outputs/step_dpo/comparison.json) · [案例完整轨迹](../outputs/step_dpo/improved_cases.json) · [偏好数据审计](../outputs/step_dpo/preference_audit.json) · [开发集选择和权重哈希](../outputs/step_dpo/selection.json)

<!-- step-dpo-results-end -->

### 两个种子共同变化的题

在原改进流程中，开发集选出的 β=0.3 两个种子共同修正 4 题、共同丢失 5 题。逐题核查发现，3 个共同修正主要来自和参考字符串更一致，例如 `Westchester County → Westchester`、`hydrogenated fats → hydrogenated`，以及把证据列出的别称 `Gloriana` 换成 `The Virgin Queen`。剩下一例是 EMU Australia 的靴子材质，两个种子都删掉了从品牌产品总类误带入的 Merino wool。

共同丢失的 5 题都出现了参考答案缩短，例如 `East African Breweries Limited → East African Breweries`、`Tallaght, South Dublin → Tallaght` 和 `Commander James Bond RN → James Bond`。280 道 HotpotQA 题上，基座的规范化终答平均为 2.50 词，两个种子分别为 2.30 和 2.28 词。两种子共同发生的变化很大一部分集中在答案范围。逐题配对和总体区间沿用冻结的 EM/F1，人工核查只用于解释。[逐题配对 ID 与分题型区间](../outputs/step_dpo/comparison.json)

<!-- step-dpo-rate-start -->

### 补充学习率敏感性


主实验开盲后，将 β 固定为开盲前由开发集选出的 0.3，在相同偏好集上加跑学习率 2e-5。筛查规则要求两个种子都达到原有的 77/100，且至少一个种子超过 77/100。

| 种子 | 学习率 1e-5，开发集 | 学习率 2e-5，开发集 | 2e-5 F1 |
|---|---:|---:|---:|
| 42 | 77/100 | 78/100 | 88.41% |
| 43 | 77/100 | 78/100 | 88.41% |

补充配置通过开发集筛查。此阶段的结果仅来自开发集。

[补充配置与开发集结果](../outputs/step_dpo/sensitivity/development.json)

<!-- step-dpo-rate-end -->

<!-- step-dpo-confirm-start -->

### 新确认集与原题探索性复测

新确认集含 280 道 HotpotQA 和 120 道算术题，ID 与规范化题文均与此前各划分互斥。先按开发集门槛确定 2e-5 的两个配置，再读取新确认集的分数。原 400 题在前一轮已经开盲，其 2e-5 结果列为探索性复测。

| 评测 | 模型 | 成功 | F1 | 新增 / 丢失 | 95% 增益区间（百分点） |
|---|---|---:|---:|---:|---:|
| 新确认集 | base | 296/400 | 85.00% | — | — |
| 新确认集 | trajectory | 298/400 | 85.15% | 5 / 3 | [-0.75, +2.00] |
| 新确认集 | step-s42 | 295/400 | 84.85% | 9 / 10 | [-2.25, +1.75] |
| 新确认集 | step-s43 | 293/400 | 84.51% | 8 / 11 | [-2.75, +1.25] |
| 新确认集 | rate2e5-s42 | 297/400 | 84.82% | 10 / 9 | [-1.75, +2.25] |
| 新确认集 | rate2e5-s43 | 294/400 | 85.02% | 8 / 10 | [-2.50, +1.50] |
| 原 400 题探索性复测 | base | 278/400 | 80.60% | — | — |
| 原 400 题探索性复测 | rate2e5-s42 | 279/400 | 80.96% | 6 / 5 | [-1.25, +2.00] |
| 原 400 题探索性复测 | rate2e5-s43 | 280/400 | 80.58% | 6 / 4 | [-1.00, +2.00] |

`step-s42` 和 `step-s43` 为 β=0.3、学习率 1e-5 的两组。
`rate2e5` 为补充学习率对照。
[新确认集清单](../outputs/step_dpo/sensitivity/independent/manifest.json) · [新确认集配对统计](../outputs/step_dpo/sensitivity/independent/comparison.json) · [原题探索性统计](../outputs/step_dpo/sensitivity/original_recheck/comparison.json)

<!-- step-dpo-confirm-end -->

<!-- step-dpo-anchored-start -->

### 长短偏好平衡与正例概率保护

原终答训练对中，正例更短 186 对、等长 114 对、更长 56 对。复测使用原 400 个偏好对，将较短组与较长组的总权重各设为 121，等长组为 114。同组中，基座原先答错的题权重翻倍后再归一化。第二跳每对权重为 1。

原对中 400/400 对共享同一 thought。冻结参考模型已经给 339 对的正例更高的动作概率。只看复现基座实际错误终答的 34 对时，参考模型仅在 1 对中更偏好正例。

两组保留 0.1 的正例 NLL，并在正例概率低于冻结参考模型时加入系数 0.15 的单边惩罚。一组对完整动作计分，另一组只对 JSON 的答案或查询值及结束引号计分。后者仍保留完整上下文。

开发集选定配置为 `balanced`。新确认集与已用数据按 ID 和规范化题文互斥。预设确认标准要求获选配置两个种子的配对区间下界均大于零。本次未达到该标准。

| 配置 | 开发集成功 | 末 20 步正例对数概率差 | 末 20 步负例对数概率差 | 新确认集 QA 平均答案词数 |
|---|---:|---:|---:|---:|
| balanced-s42 | 76/100 | +0.202 | -1.430 | 2.30 |
| balanced-s43 | 75/100 | +0.219 | -1.150 | 2.34 |
| field-s42 | 75/100 | +0.045 | -1.579 | 2.34 |
| field-s43 | 76/100 | +0.045 | -1.329 | 2.33 |

新确认集基座回答平均 2.40 词。对数概率差相对各组对应的冻结参考计算，完整动作与字段计分的范围不同。

| 新确认集配置 | 成功 | EM | F1 | 平均步数 | 新增 / 丢失 | 配对 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| base | 297/400 | 74.25% | 83.96% | 2.00 | 0 / 0 | [+0.00, +0.00] |
| trajectory | 297/400 | 74.25% | 83.74% | 2.00 | 3 / 3 | [-1.25, +1.25] |
| plain-s42 | 295/400 | 73.75% | 83.89% | 2.00 | 4 / 6 | [-2.00, +1.00] |
| plain-s43 | 293/400 | 73.25% | 83.55% | 2.00 | 4 / 8 | [-2.75, +0.75] |
| balanced-s42 | 298/400 | 74.50% | 84.30% | 2.00 | 3 / 2 | [-0.75, +1.25] |
| balanced-s43 | 298/400 | 74.50% | 84.28% | 2.00 | 2 / 1 | [-0.50, +1.00] |
| field-s42 | 298/400 | 74.50% | 84.30% | 2.00 | 3 / 2 | [-0.75, +1.25] |
| field-s43 | 298/400 | 74.50% | 84.22% | 2.00 | 2 / 1 | [-0.50, +1.25] |

| 原 400 题探索性复测 | 成功 | F1 | 新增 / 丢失 | 配对 95% 区间（百分点） |
|---|---:|---:|---:|---:|
| base | 278/400 | 80.60% | 0 / 0 | [+0.00, +0.00] |
| balanced-s42 | 282/400 | 81.67% | 4 / 0 | [+0.25, +2.00] |
| balanced-s43 | 281/400 | 80.97% | 3 / 0 | [+0.00, +1.75] |
| field-s42 | 281/400 | 80.76% | 4 / 1 | [-0.25, +2.00] |
| field-s43 | 280/400 | 80.97% | 3 / 1 | [-0.50, +1.50] |

另在 118 道基座原本答错的训练题上，从相同观察前缀的 thought 早段分支。通过回放审计的偏好有 30 对，覆盖 24 题。相对原 400 对新增 7 道基座答错的题。预设覆盖门槛为 12 题。试采低于门槛，本节四组仍训练原 400 对。
[分支试采审计](../outputs/step_dpo/anchored/reasoning_pilot/decision.json)

原 400 题在前几轮已开盲，因此本节的原题分数用于探索性对照。结果 JSON 包含所有开发分数、错误占比、训练末段正负例概率变化和逐题变动。

[划分与训练协议](../outputs/step_dpo/anchored/protocol.json) · [详细结果](../outputs/step_dpo/anchored/comparison.json)

<!-- step-dpo-anchored-end -->

<!-- step-dpo-anchored-review-start -->

### 新确认集的两条逐题复核

- **《胡桃夹子》相关编舞者。** 两份支持文档分别排第 1 和第 9。基座把被编舞的人 Darci Kistler 当成了答案。完整动作组的两个种子都答对 George Balanchine。
- **两座城堡的位置共性。** 两份城堡文档分别排第 3 和第 5。基座答“两处都是地貌”，完整动作组种子 42 从文档中答出 Scotland，种子 43 仍答成“两者都是地理特征”。

共同修正中还有一题把 `tennis player` 改为 `professional tennis player`。共同丢失的一题把 `Barbara Bush` 写成 `Barbara Bush (née Pierce)`。正式 EM 仍按冻结标签计算，这两题说明多一题的净变化中也包含答案范围与实体别名的影响。

[两题完整轨迹](../outputs/step_dpo/anchored/selected_cases.json)

<!-- step-dpo-anchored-review-end -->

<!-- closed-book-start -->

### 基座直答与两种 ReAct 流程

各组使用同一组 Qwen3-8B 权重、同一批原 400 题，以及贪心解码。两种无工具方式都只接收题面。简短推理组先输出 thought，再取最终 answer。评分时统一读取数值型与字符串型答案。答对率（EM）等于答对题数除以总题数。工具链路成功还要求至少一次工具执行成功。

| 运行方式 | 总体答对率（EM） | HotpotQA | 算术 | 工具链路成功 |
|---|---:|---:|---:|---:|
| 基座直答 | 60/400（15.00%） | 40/280 | 20/120 | 不适用 |
| 基座简短推理，无工具 | 104/400（26.00%） | 48/280 | 56/120 | 不适用 |
| 普通 ReAct | 255/400（63.75%） | 137/280 | 118/120 | 255/400 |
| 改进 ReAct | 278/400（69.50%） | 158/280 | 120/120 | 278/400 |

这里的 120/120 是原评测集的算术子集得分。同一评测集里的 280 道 HotpotQA 题使用文档检索，改进版 ReAct 答对 158 道。后续 Step-level DPO 新采的 500 道训练题全部来自 HotpotQA。

[逐题比较](../outputs/step_dpo/closed_book/comparison.json)

<!-- closed-book-end -->

<!-- step-dpo-evidence-start -->

### 问答错误诊断与证据排序对照

500 道训练题中，贪心基座答对 382 道（76.4%），答错 118 道。118 道错题均已满足支持文档与答案可见检查。六份采样台账合并后，59 道错题产生过符合原条件的正例。只读标注支持文档时，基座在这些错题中答对 29 道，其中 6 道此前没有采到过合格正例。

公开的 HotpotQA 支持标签只用于证据诊断和在训练题上训练文档排序器。在 70 道问答开发题上，BM25 前两篇同时命中两份支持文档的题有 31 道，排序器选出的两篇同时命中 57 道。全部答对数沿用原 EM 规则和观察答案补全。原生思考组增加到 1024 个生成 token。开发集用于探索，数字只描述这批题的表现。

开发轨迹里也有同一实体因写法不同而算错的例子，例如 `Marks & Spencer` 对 `Marks and Spencer plc`，以及 `Yoruba people` 对 `The Yoruba`。这些题仍按冻结参考答案计分。

| 读文档方式 | 答对数 | 修正 / 丢失 | 净变化 95% 区间（百分点） |
|---|---:|---:|---:|
| BM25 全文，原顺序 | 45/70 | 0 / 0 | [+0.00, +0.00] |
| 只读标注支持文档（诊断） | 47/70 | 4 / 2 | [-4.29, +10.00] |
| 只读标注支持句（诊断） | 48/70 | 5 / 2 | [-2.86, +11.43] |
| 只读 BM25 前两篇 | 34/70 | 2 / 13 | [-25.71, -5.71] |
| 只读训练集排序器选出的两篇 | 42/70 | 2 / 5 | [-11.43, +2.86] |
| 排序器选出的两篇优先，保留全文 | 47/70 | 3 / 1 | [-2.86, +8.57] |
| BM25 全文，启用 Qwen 原生思考 | 42/70 | 3 / 6 | [-12.86, +4.29] |

[候选覆盖率与逐题变化](../outputs/step_dpo/evidence_diagnosis/comparison.json)

<!-- step-dpo-evidence-end -->

<!-- step-dpo-reference-errors-start -->

### 复现基座实际错误的偏好对

在相同完整文档观察下，对基座原本答错的训练题采用多组四候选采样。入选的新终答对要求负分支复现基座错误，正分支通过原 EM/F1 和协议检查，两条动作的 thought 不同。

初稿中标签有 EM 差异的 53 道终答题逐题复核后，剔除了 29 道同义或有歧义的题。第二跳复核另剔除 17 对。初稿训练在评测前中止，清理后的版本比同口径的旧样本新增 13 道实际错误题。

新配方含 376 对，覆盖 291 道独立题，其中 24 道题的偏好对复现了基座实际错误。复核后保留 27 对第二跳偏好。
复现基座错误的 32 对占总训练权重的 41.6%，其中 25 对的负例在冻结参考模型下更可能。这一轮同时改变采样与权重。
开发集选出 β=0.1。固定的 800 道新确认题包括 560 道问答与 240 道算术。两个种子的区间未同时满足下界大于零。

| 新确认集 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 新增 / 丢失 | 净变化及 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 589/800 | 73.62% | 84.47% | 62.32% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 587/800 | 73.38% | 84.46% | 61.96% | 2.00 | 1.00 | 3 / 5 | -0.25 [-1.00, +0.38] |
| prior-s42 | 588/800 | 73.50% | 84.36% | 62.14% | 2.00 | 1.00 | 4 / 5 | -0.12 [-0.88, +0.62] |
| prior-s43 | 587/800 | 73.38% | 84.44% | 61.96% | 2.00 | 1.00 | 1 / 3 | -0.25 [-0.75, +0.25] |
| b0.1-s42 | 586/800 | 73.25% | 84.04% | 61.79% | 2.00 | 1.00 | 2 / 5 | -0.38 [-1.00, +0.25] |
| b0.1-s43 | 585/800 | 73.12% | 84.11% | 61.61% | 2.00 | 1.00 | 1 / 5 | -0.50 [-1.12, +0.00] |
| b0.3-s42 | 583/800 | 72.88% | 83.83% | 61.25% | 2.00 | 1.00 | 1 / 7 | -0.75 [-1.50, -0.12] |
| b0.3-s43 | 585/800 | 73.12% | 84.01% | 61.61% | 2.00 | 1.00 | 1 / 5 | -0.50 [-1.12, +0.00] |

| 原 400 题探索性复测 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 新增 / 丢失 | 净变化及 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 280/400 | 70.00% | 80.88% | 57.14% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.1-s43 | 279/400 | 69.75% | 80.85% | 56.79% | 2.00 | 1.00 | 2 / 1 | +0.25 [-0.50, +1.25] |
| b0.3-s42 | 281/400 | 70.25% | 81.00% | 57.50% | 2.00 | 1.00 | 4 / 1 | +0.75 [-0.25, +2.00] |
| b0.3-s43 | 281/400 | 70.25% | 80.95% | 57.50% | 2.00 | 1.00 | 4 / 1 | +0.75 [-0.25, +2.00] |

[采样与回放统计](../outputs/step_dpo/reference_errors/mining.json) · [终答语义复核](../outputs/step_dpo/reference_errors/semantic_review.json) · [第二跳语义复核](../outputs/step_dpo/reference_errors/query_semantic_review.json) · [训练及评测协议](../outputs/step_dpo/reference_errors/protocol.json) · [逐题对比与错误统计](../outputs/step_dpo/reference_errors/comparison.json)

<!-- step-dpo-reference-errors-end -->

### 新单步 DPO 的两条问答修正

- **Alison Castle 编辑的出版物。** 基座看到 Beatles 就选了《The Beatles Tapes from the David Wigg Interviews》，但轨迹没有证据显示 Alison Castle 编辑了这本书。β=0.1 的两个种子都把《Linda McCartney's Life in Photography》和 Linda McCartney 与 Paul McCartney 的关系连起来，答对了书名。题号 `hotpot-5a7f341655429930675136a0`。
- **与 DJ Khaled 合作的唱片公司共同创立者。** 基座答 Plies 的继兄弟。支持文档写明 Plies 与继兄弟共同创立 Big Gates Records，DJ Khaled 的专辑曲目也列出 Plies。β=0.1 的种子 42 答对 Plies，但思考中用了发行年份推断。种子 43 仍答错。题号 `hotpot-5ab472a35542991779162c98`。

[基座轨迹](../outputs/step_dpo/reference_errors/eval/fresh-base.jsonl) · [种子 42 轨迹](../outputs/step_dpo/reference_errors/eval/fresh-b0.1-s42.jsonl) · [种子 43 轨迹](../outputs/step_dpo/reference_errors/eval/fresh-b0.1-s43.jsonl)

<!-- evidence-rerank-confirm-start -->

### 保留全文的证据重排确认

在读取本批验证成绩前，用开发集冻结全文重排配置。两组使用同一 Qwen3-8B 参数和计算器流程。重排器由 500 道训练题拟合，验证时仅使用问题和检索返回的文档。

| 评测 | 基座答对 | 重排答对 | 新增 / 丢失 | 95% 区间（百分点） |
|---|---:|---:|---:|---:|
| HotpotQA | 349/560 | 349/560 | 11 / 11 | [-1.61, +1.61] |
| 全部题目 | 589/800 | 589/800 | 11 / 11 | [-1.12, +1.12] |

[逐题统计](../outputs/step_dpo/evidence_diagnosis/fresh_rerank_comparison.json)

<!-- evidence-rerank-confirm-end -->

<!-- step-dpo-supervised-bridge-start -->

### 先监督证据推理，再做单步 DPO

此前偏好数据里有 317 对常规终答动作首次在答案字段内分歧。复现基座真实错答的 32 对中，有 21 对在答案字段前就已分歧。

在冻结的 500 道训练题上构造 500 条正例示范，覆盖 118 道基座贪心答错的题。教师用标注支持句和参考答案构造正例。学生的提示继续使用原题和 BM25 全文。训练原始数据中有一条支持句索引超出对应文档，教师在该位置读取整篇支持文档。正例示范用于一轮监督训练。随后复用已复核的 376 对同前缀偏好数据。每个种子的监督权重同时作为 DPO 初始权重和固定参考政策。

开发集预先选出 β=0.3。新确认题为 1,000 道互斥题。两种子的 95% 区间下界均大于零时才确认增益。相对基座的综合增益未通过验证。DPO 相对同种子监督模型的增益未通过验证。

在同一训练集重跑贪心解码，基座为 382/500，两份监督权重分别为 386/500 和 387/500。

单种子监督强度对照把错题权重提至 3 倍，训练两轮，学习率 3e-5。训练集为 400/500，开发集为 75/100。此对照只使用训练集和开发集。

基座与两个监督种子共有 95 道未解决的训练错题。从现有偏好集未覆盖的 80 道复采，19 道产生合格正例，18 道在同组四个候选中同时产生了正例和复现错答的负例。逐题语义复核保留 0 道。其余候选涉及同义答案、答案粒度或参考歧义。

| 新确认集 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 734/1000 | 73.40% | 83.87% | 62.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 735/1000 | 73.50% | 84.00% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 6 / 5 | +0.10 [-0.50, +0.70] |
| sft-dpo-b0.1-s42 | 735/1000 | 73.50% | 83.79% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 18 / 17 | +0.10 [-1.10, +1.20] |
| sft-dpo-b0.1-s43 | 735/1000 | 73.50% | 84.07% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 18 | +0.10 [-1.10, +1.30] |
| sft-dpo-b0.3-s42 | 733/1000 | 73.30% | 83.55% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 20 | -0.10 [-1.30, +1.10] |
| sft-dpo-b0.3-s43 | 732/1000 | 73.20% | 83.73% | 61.71% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 21 | -0.20 [-1.50, +1.00] |
| sft-s42 | 726/1000 | 72.60% | 83.53% | 60.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 19 / 27 | -0.80 [-2.10, +0.50] |
| sft-s43 | 723/1000 | 72.30% | 83.18% | 60.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 15 / 26 | -1.10 [-2.40, +0.10] |

| 原 400 题探索性复测 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 3 | +0.00 [-1.25, +1.25] |
| sft-dpo-b0.1-s42 | 281/400 | 70.25% | 81.43% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 9 / 6 | +0.75 [-1.25, +2.75] |
| sft-dpo-b0.1-s43 | 282/400 | 70.50% | 81.34% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 6 | +1.00 [-1.00, +3.00] |
| sft-dpo-b0.3-s42 | 282/400 | 70.50% | 81.15% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 6 | +1.00 [-1.00, +3.00] |
| sft-dpo-b0.3-s43 | 281/400 | 70.25% | 81.23% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 7 | +0.75 [-1.25, +2.75] |
| sft-s42 | 285/400 | 71.25% | 82.46% | 58.93% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 16 / 9 | +1.75 [-0.75, +4.25] |
| sft-s43 | 285/400 | 71.25% | 82.59% | 58.93% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 16 / 9 | +1.75 [-0.75, +4.25] |

| 新确认集 DPO 相对同种子监督模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| sft-dpo-b0.1-s42 | 19 / 10 | +0.90 [-0.10, +2.00] |
| sft-dpo-b0.1-s43 | 20 / 8 | +1.20 [+0.20, +2.30] |
| sft-dpo-b0.3-s42 | 19 / 12 | +0.70 [-0.40, +1.80] |
| sft-dpo-b0.3-s43 | 17 / 8 | +0.90 [-0.10, +1.90] |

#### 两条逐题轨迹

两题都用题面做第一跳检索，随后各模型基于同一批全文作答。

**Nick Hexum of which American rock band helped produce Decomposer by The Matches?** · `hotpot-5a7653d25542992db9473765`

《Decomposer》是 The Matches 的专辑。材料把协助制作的 Nick Hexum 明确归到乐队 311。

- `base` 的轨迹记录了 `The Decomposer album mentions Nick Hexum as one of the producers.`，终答为 `The Matches`。
- `sft-s42` 的轨迹记录了 `Decomposer was produced by Nick Hexum of 311.`，终答为 `311`。
- `sft-s43` 的轨迹记录了 `Decomposer was produced by Nick Hexum of 311.`，终答为 `311`。
- `sft-dpo-b0.3-s42` 的轨迹记录了 `Decomposer's producers include Nick Hexum of 311.`，终答为 `311`。
- `sft-dpo-b0.3-s43` 的轨迹记录了 `Decomposer's producers include Nick Hexum of 311.`，终答为 `311`。

**Who is younger Chris Gould or Robbie Gould ?** · `hotpot-5a778cae55429949eeb29eeb`

Chris Gould 生于 1985 年，Robbie Gould 生于 1981 年。题目问谁更年轻。

- `base` 的轨迹记录了 `Chris Gould was born in 1985 and Robbie Gould in 1981, so Robbie Gould is younger.`，终答为 `Robbie Gould`。
- `sft-s42` 的轨迹记录了 `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is younger.`，终答为 `Robbie Gould`。
- `sft-s43` 的轨迹记录了 `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is younger.`，终答为 `Robbie Gould`。
- `sft-dpo-b0.3-s42` 的轨迹记录了 `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is older.`，终答为 `Chris Gould`。
- `sft-dpo-b0.3-s43` 的轨迹记录了 `Chris Gould was born in 1985, Robbie Gould in 1981. Robbie is older.`，终答为 `Chris Gould`。


从分析包重算配对统计。

```bash
python3 -m scripts.compare_step_dpo_supervised --metadata-only
```

[示范规模和来源](../outputs/step_dpo/supervised_bridge/demonstration_stats.json) · [冻结协议](../outputs/step_dpo/supervised_bridge/protocol.json) · [逐题结果](../outputs/step_dpo/supervised_bridge/comparison.json)

<!-- step-dpo-supervised-bridge-end -->

<!-- step-dpo-first-divergence-start -->

### 对同前缀首次分岔的单步 DPO

从每对已审核的真实动作找出第一个不同 token。在同一个上下文上对比这两个 token 的概率，DPO 的参考模型也只评分该位置。监督锚定继续使用整条正确动作的逐 token 损失。376 对数据、样本权重和其他超参数沿用前一轮完整动作训练。

在 349 对终答偏好中，基座实际在首次分岔处走了正例分支的有 298 对。在标为复现基座错答的 32 对终答偏好中，25 对与基座实际产生的前缀和负例 token 完全一致，占总训练权重的 31.7%。

按开发集选出 β=0.1。原 400 题用于探索性复测。独立确认集含 700 道问答与 300 道算术，完整动作对照使用前一轮开发集选出的 β。相对基座的可复现增益未获确认。

沿着上轮的训练错题继续语义复核。在此前未构成配对的 62 道题中，38 道已有可接受答案，8 道存在答案范围差异，11 道参考或题意有歧义。确认的 5 道内容错误在此前 8 种采样方式中均未产生合格正例。

另在这 5 道训练题上用标注支持文档或支持句提出思考前缀，再以相同 BM25 全文采样。复现基座错误分岔且通过正负轨迹检查的题有 3 道。这次试采独立于表中的 376 对训练。

另在监督模型已修正的 2 道明确内容错题上试采，产生 0 对。据全部复核结果构造的下一版数据集新增 3 道实际纠错题，移除 2 对参考有歧义的旧样本，现有 377 对、覆盖 292 道独立训练题。表中模型仍使用原 376 对。 [改版清单](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)

给定 25 对实际错误的共同前缀，两个选中模型把正确 token 排到第一的分别有 3 和 2 对。这个计数取自训练前缀上的下一 token，整题准确率单独计算。

| 新 1,000 题 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 710/1000 | 71.00% | 81.76% | 58.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 713/1000 | 71.30% | 81.77% | 59.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 6 / 3 | +0.30 [-0.30, +0.90] |
| full-action-s42 | 713/1000 | 71.30% | 81.96% | 59.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 8 / 5 | +0.30 [-0.40, +1.00] |
| full-action-s43 | 714/1000 | 71.40% | 81.94% | 59.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 6 | +0.40 [-0.40, +1.20] |
| b0.1-s42 | 713/1000 | 71.30% | 81.94% | 59.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 10 / 7 | +0.30 [-0.50, +1.10] |
| b0.1-s43 | 712/1000 | 71.20% | 81.91% | 58.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 9 / 7 | +0.20 [-0.60, +1.00] |
| b0.3-s42 | 717/1000 | 71.70% | 82.49% | 59.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 12 / 5 | +0.70 [-0.10, +1.50] |
| b0.3-s43 | 711/1000 | 71.10% | 81.76% | 58.71% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 8 / 7 | +0.10 [-0.60, +0.90] |

| 原 400 题探索性复测 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 279/400 | 69.75% | 80.76% | 56.79% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 3 | +0.25 [-1.00, +1.50] |
| b0.1-s43 | 283/400 | 70.75% | 81.34% | 58.21% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 0 | +1.25 [+0.25, +2.50] |
| b0.3-s42 | 280/400 | 70.00% | 81.30% | 57.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 2 | +0.50 [-0.75, +1.75] |
| b0.3-s43 | 282/400 | 70.50% | 81.10% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 0 | +1.00 [+0.25, +2.00] |

| 新确认集相对同种子完整动作模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| b0.1-s42 | 5 / 5 | +0.00 [-0.60, +0.60] |
| b0.1-s43 | 4 / 6 | -0.20 [-0.80, +0.40] |
| b0.3-s42 | 7 / 3 | +0.40 [-0.20, +1.00] |
| b0.3-s43 | 4 / 7 | -0.30 [-1.00, +0.30] |

```bash
python3 -m scripts.compare_step_dpo_first_divergence --metadata-only
```

[冻结协议与分岔审计](../outputs/step_dpo/first_divergence/protocol.json) · [配对结果](../outputs/step_dpo/first_divergence/comparison.json)

<!-- step-dpo-first-divergence-end -->

### 首次分岔模型的两条纠错轨迹

两题都在新确认集。各模型用题面检索，读取相同的 BM25 全文，然后给出答案。

- `hotpot-5ade595e5542992fa25da761` 问与 Lauren Lane 同演《Interface》且饰演 Punk #1 的演员。基座找到了 Lauren Lane，接着把主演名单中的 John Davies 错配给 Punk #1。两个 β=0.1 模型都在轨迹里把角色匹配到 **Lou Diamond Phillips**，终答也一致。
- `hotpot-5add2ba55542994ed6169ca8` 问指挥家 Malcolm Sargent 在哪所学院任教。基座从他的传记中取出 **Royal Choral Society**。另一段 Frank Bury 的传记写明他在 **Royal College of Music** 师从 Sargent。两个 β=0.1 模型都答对了学院名，生成的说明仍只提及 Sargent 与合唱团的关联。

[基座轨迹](../outputs/step_dpo/first_divergence/eval/fresh-base.jsonl) · [种子 42 轨迹](../outputs/step_dpo/first_divergence/eval/fresh-b0.1-s42.jsonl) · [种子 43 轨迹](../outputs/step_dpo/first_divergence/eval/fresh-b0.1-s43.jsonl)

<!-- targeted-fork-nll-start -->

### 对实际错误分岔增加正确 token 的交叉熵

在修订后的 377 对偏好上训练，覆盖 292 道训练题。首次分岔 DPO、整条正确动作的辅助监督和参考概率下限继续保留。对 28 对与基座实际错误前缀和负例 token 完全一致的偏好，额外增加系数 1 的正确 token 交叉熵。每组训练两轮，保留两个种子。

开发集选出 β=0.3。新 1,000 道确认题在训练前冻结，包含 700 道 HotpotQA 和 300 道算术。对照包括在新题上重跑的上一轮首次分岔模型，其训练数据也与本轮不同。原 400 道题此前已开盲，本轮作为探索性复测。选中配置未通过相对基座的两种子配对确认。

给定实际错误的训练前缀，两个选中模型把正确 token 提到首位的分别是 3 和 1 对。这是给定前缀的训练诊断。

同一批训练分岔上，正确与错误 token 的对数概率差中位数，从基座的 -3.25 变为两种子的 -2.88 和 -2.75。

与上一轮共同的 25 对训练前缀上，本轮首位正确 token 数为 3 和 1。

从原题面重跑这 23 道训练错题。基座正确 0 道，两模型正确 4 和 3 道。上一轮首次分岔模型在相同题面上正确 3 和 4 道。

两个种子的精确分发生变化的题按并集复核。5 道修正中，有 2 道确认为内容修正。13 道丢失中，有 2 道确认为内容错误，8 道答案等价，3 道参考或题意有歧义。配对统计沿用冻结的原评分。 [逐题误差复核](../outputs/step_dpo/targeted_nll/paired_answer_review.json)

| 新 1,000 题 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 738/1000 | 73.80% | 83.65% | 62.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 738/1000 | 73.80% | 83.65% | 62.57% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 4 | +0.00 [-0.50, +0.60] |
| first-divergence-s42 | 733/1000 | 73.30% | 83.46% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 9 | -0.50 [-1.20, +0.20] |
| first-divergence-s43 | 733/1000 | 73.30% | 83.38% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 9 | -0.50 [-1.20, +0.20] |
| b0.1-s42 | 734/1000 | 73.40% | 83.43% | 62.00% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 8 | -0.40 [-1.10, +0.20] |
| b0.1-s43 | 735/1000 | 73.50% | 83.50% | 62.14% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 7 | -0.30 [-1.00, +0.30] |
| b0.3-s42 | 732/1000 | 73.20% | 83.37% | 61.71% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 9 | -0.60 [-1.30, +0.00] |
| b0.3-s43 | 733/1000 | 73.30% | 83.36% | 61.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 10 | -0.50 [-1.30, +0.20] |

| 原 400 题探索性复测 | 成功 | EM | F1 | HotpotQA EM | 平均步数 | 平均工具调用 | 幻觉/循环/参数错 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 56.43% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 282/400 | 70.50% | 81.37% | 57.86% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 1 | +1.00 [-0.25, +2.25] |
| b0.1-s43 | 281/400 | 70.25% | 80.81% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 1 | +0.75 [-0.25, +2.00] |
| b0.3-s42 | 281/400 | 70.25% | 81.30% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 5 / 2 | +0.75 [-0.50, +2.00] |
| b0.3-s43 | 281/400 | 70.25% | 80.84% | 57.50% | 2.00 | 1.00 | 0.00%/0.00%/0.00% | 4 / 1 | +0.75 [-0.25, +2.00] |

| 新确认集相对同种子首次分岔模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| b0.1-s42 | 2 / 1 | +0.10 [-0.20, +0.50] |
| b0.1-s43 | 5 / 3 | +0.20 [-0.30, +0.80] |
| b0.3-s42 | 3 / 4 | -0.10 [-0.60, +0.40] |
| b0.3-s43 | 4 / 4 | +0.00 [-0.50, +0.50] |

#### 两条纠错轨迹

- `hotpot-5a85ee635542994775f606b4` 比较两座湖哪一座更靠南。基座读到了两个湖的位置，终答为 Waterton Lake。两个选中种子都改答 Dal Lake，但生成的说明仍把两个地区的南北关系写反。
- `hotpot-5ab58ee6554299488d4d99d6` 问《Not Another B Movie》中一名演员兼导演和制片人的出生日期。基座和种子 42 选了 James Vallo，终答称材料没有他的出生日期。种子 43 用 Joe Estevez 的职业和传记作匹配，答出 1946 年 2 月 13 日。

[基座轨迹](../outputs/step_dpo/targeted_nll/eval/fresh-base.jsonl) · [种子 42 轨迹](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s42.jsonl) · [种子 43 轨迹](../outputs/step_dpo/targeted_nll/eval/fresh-b0.3-s43.jsonl)

```bash
python3 -m scripts.compare_step_dpo_targeted_nll --metadata-only
```

[冻结协议](../outputs/step_dpo/targeted_nll/protocol.json) · [逐题配对结果](../outputs/step_dpo/targeted_nll/comparison.json) · [偏好数据](../outputs/step_dpo/first_divergence/reviewed_preferences/manifest.json)

<!-- targeted-fork-nll-end -->

### 训练偏好标签的语义复核

从 20 道训练题查到的明确伪负例中，21 对出现在初版训练文件，22 对出现在此前的 377 对修订版。该计数只涉及已核对的题。典型情形包括把带州名的 `Dayton, Ohio` 与 `Dayton` 判成两个答案，以及从两款都采用 Phoenix Command 规则的游戏中只接受其中一款的发行年份。

新增两组训练采样分别对终答和第二跳查询从相同消息前缀完整采样四次，温度为 0.8。语义复核使用相同训练问题的全文检索观察，并结合两份判定提示和人工确认的排除记录。发布前重新执行选中的正负分支，确认正例答对、负例确有实质错误、两支均无工具协议错误。[人工排除记录](../outputs/step_dpo/semantic_preferences/manual_review.json) · [终答采样协议](../outputs/step_dpo/semantic_preferences/finish/protocol.json) · [第二跳采样协议](../outputs/step_dpo/semantic_preferences/second_hop/protocol.json)

对原训练集的第一批复核覆盖 309 道题、517 个去重后的负例答案。两份判定均认为实质错误且通过首轮人工排除清单的有 77 个，涉及 67 道题。每题最多保留三对后，初筛得到 129 对，其中终答 111 对、第二跳查询 18 对。补采从完整观察的贪心思考、标注支持文档产生的思考、高排名干扰文档产生的思考和无预填四个起点出发，并在同一个完整观察和温度 0.8 下继续采样。支持与干扰文档只用于提出思考前缀，回放与评分仍使用完整 BM25 观察。

随后逐条检查了两份判定共同认定的错答和分歧案例。人工额外剔除 37 个答案变体及 7 道题意或参考答案与证据冲突的题，并根据观察中的原文确认 19 个实质错误。例子包括排除将 `Soul Asylum` 转写成 `Soul Asyla` 的表面错答，以及保留把 Damian Lillard 的出生日期从 7 月 15 日错写成 6 月 15 日的候选。应用每题最多三对的筛选后，原训练集该轮剩 95 对，覆盖 47 道题，含终答 76 对和第二跳查询 19 对。补采使用同一套审查标准。[当前逐答案判定](../outputs/step_dpo/semantic_preferences/agreement_provisional.jsonl) · [人工复核及证据](../outputs/step_dpo/semantic_preferences/manual_audit.json)

其中一题问谁创办了发行 The Strokes 首张专辑的唱片公司。文档显示首发在 2001 年、发行方为 RCA Records。参考答案指向的是 2003 年成立的 Shoplifter Records，因此该题整题退出训练候选。

混合难度补采队列冻结了 325 对和 140 道独立题，含终答 315 对与第二跳 10 对。发布时重放了 500 条唯一分支，协议类样本为 0。325 对中有 9 对的正负两条动作都从完整消息前缀直接采样，有 251 对来自证据引导的思考前缀补采。该队列用于诊断补采样本的训练效果。完全直接采样的难题组另行训练和报告。[偏好数据清单](../outputs/step_dpo/semantic_preferences/expanded/manifest.json) · [人工复核依据](../outputs/step_dpo/semantic_preferences/expanded/manual_audit.json)

HotpotQA 原始难度标签显示，旧 500 道额外训练题含 93 道 `easy`、319 道 `medium` 和 88 道 `hard`。旧训练集的 382/500 中，`hard` 子集贡献 53/88。开发集 70 道问答和原 400 题中的 280 道问答全部标为 `hard`。另从 HotpotQA 训练分区冻结 500 道 `hard` 题，按 ID 和规范化题文排除既有训练、开发及评测题，继续使用同一全文 BM25 流程。[难度诊断](../outputs/step_dpo/hard_level/split_diagnostic.json) · [训练集清单](../outputs/step_dpo/hard_level/data/manifest.json)

基座在这 500 道难题上答对 318 道（63.6%）。按支持文档标题和参考答案词面检查，496 道题的首轮观察可进入终答分支采样。对这些题也在已生成动作的答案字段补采替代 token，以增加同一观察下可执行的答案对。[难题训练集贪心轨迹](../outputs/step_dpo/hard_level/seed_decisions.jsonl)

难题组首轮复核覆盖 294 道题和 504 个去重错答候选。人工剔除 42 个近拼写或表述不清的候选和 11 道有歧义或泄露答案的题，并依据原文确认 31 个实质错误。例如，Jacques Tourneur 生于 1904 年，比 Victor Salva 年长。以 1958 年作答是选错了人物。该轮筛选保留 84 对（终答 63 对、第二跳查询 21 对），覆盖 44 道题。[当前逐答案判定](../outputs/step_dpo/hard_level/semantic_review/agreement_provisional.jsonl) · [人工复核及证据](../outputs/step_dpo/hard_level/semantic_review/manual_audit.json)

难题组另做了证据引导的思考前缀补采。合并后有 361 道题和 726 个去重错答候选。两份语义判定连同继承的人工复核保留 214 对，涉及 100 道题，其中 43 对的两条动作都直接从相同消息前缀生成。[补采判定记录](../outputs/step_dpo/hard_level/semantic_review/expanded/agreement_provisional.jsonl)

难题组另按独立种子复采完整单步动作。每轮对同一原始消息前缀以温度 0.8 各采四个候选。终答与第二跳查询各两轮，第二跳的后续终答统一使用贪心解码。每对偏好动作只在同一题、同一步和同一轮的候选中匹配。完整动作样本与预填思考的候选分别记录。正式语义复核训练的默认偏好损失使用完整单步动作，正动作 NLL 权重为 0.1。

第二跳查询两轮共生成 4,000 条动作。3,969 条通过查询和后续终答的完整回放，31 条因协议或生成结束条件被筛除。按 EM/F1 形成 220 个待语义复核的正负组合，统计在配对去重之前。

470 道训练题在首轮查询台账中有可复采的第二跳观察，共有 961 个不同的全文文档顺序。先重放一次已执行的第二跳查询，保留重新排序的全文文档和其中的支持证据，再从这个共享观察生成四个完整终答。961 个观察的 3,844 条动作均通过回放，按 EM/F1 得到待语义复核的 340 个正负组合。额外两轮查询另外提供此前未出现的文档顺序。发布前重放前置查询和两条终答，检查实际文档顺序及答对标签。

完整动作样本先给不同题目分配名额，每题初始上限为五对。达到发布规模所需的最小上限会写入清单。训练时各道题的入选对总权重相同，降低同一事实生成多条轨迹带来的权重偏差。

正式数据集发布 309 对，覆盖 44 道独立题和 63 个已核实的错答。终答 203 对（65.7%），第二跳查询 106 对（34.3%）。全部正负动作来自相同前缀的同一批四候选，发布时重放 431 条唯一分支。协议类样本为 0，每题最多 11 对。其中 44 对使用同批中另一条会产生已核实错答的完整动作。统计以采样动作对为单位，44 道独立题反映实际题目覆盖度。[正式偏好数据](../outputs/step_dpo/preferences.jsonl) · [发布清单](../outputs/step_dpo/canonical_preference_manifest.json) · [语义判定及原文证据](../outputs/step_dpo/hard_level/semantic_review/complete/semantic_decisions.jsonl)

| 正式数据中的决策 | 正分支 | 负分支 |
|---|---|---|
| 终答。Ken Coomer 参与的最后一张 Wilco 专辑何时完成 | 答 `2001`，与同一观察中的完成年份一致 | 答 `2002`，误用了发行年份 |
| 第二跳。Taylor Swift、Max Martin 和 Shellback 共同写了哪一首歌 | 查询 `"State of Grace" and "I Knew You Were Trouble" writers`，续答 `I Knew You Were Trouble` | 查询 `song written by Taylor Swift, Max Martin and Shellback`，续答 `State of Grace` |

两条记录的标识为 `hotpot-5a7a37f05542994f819ef161:finish:1:2:complete-post-query-1` 和 `hotpot-5a8b30c45542995d1e6f1305:second_hop:3:1:original`。

主评测沿用 278/400 的 `direct` 流程。控制器用题面完成一次全文 BM25 检索，模型基于该观察作答。该比较直接测量终答和算术链路，第二跳查询能力需要启用 `two-hop` 流程后单独评估。初版中，`two-hop` 基座为 280/400，β=0.3 两个种子为 280/400 和 278/400。[初版按推理流程划分的对照](../outputs/step_dpo/comparison.json)

### 答案保持约束在独立确认集上的两条纠错轨迹

- `hotpot-5a7baae2554299042af8f794` 问 Gothard Wilhelm Butler 效命的国王在波兰的称呼。基座作答 `Władysław II Jagiełło`。两个 β=0.3 种子都先从 Butler 的传记确认他是 John II Casimir Vasa 的卫队队长，再从该国王的传记取出 `Jan Kazimierz`，与参考答案一致。
- `hotpot-5ae1fc24554299492dc91bbd` 问 John Paesano 为 DreamWorks Dragons 创作的作品。基座把他的另一部作品 `The Maze Runner` 归到该系列。两个 β=0.3 种子都选出该系列的 `Dragons: Riders of Berk`，与参考答案一致。题面把作品称作电影，支持文档将 DreamWorks Dragons 描述为电视系列。

[基座轨迹](../outputs/step_dpo/answer_retention/eval/fresh-base.jsonl) · [种子 42 轨迹](../outputs/step_dpo/answer_retention/eval/fresh-b0.3-s42.jsonl) · [种子 43 轨迹](../outputs/step_dpo/answer_retention/eval/fresh-b0.3-s43.jsonl)

原 400 题上，两个 β=0.3 种子的共同修正都涉及参考答案的范围或写法。`Westchester County` 缩为 `Westchester`，`Golden Valley` 补为 `Golden Valley, Minnesota`，`hydrogenated fats` 缩为 `hydrogenated`。种子 42 另把 `Gloriana` 改成 `The Virgin Queen`，支持文档同时列出这两个别称。种子 43 唯一的丢分把 `Zack Snyder` 扩为 `Zack Snyder's 2004 remake`，支持文档确认这个描述。原表仍按冻结的 EM 判分。[种子 42 Holdout](../outputs/step_dpo/answer_retention/eval/holdout-b0.3-s42.jsonl) · [种子 43 Holdout](../outputs/step_dpo/answer_retention/eval/holdout-b0.3-s43.jsonl) · [种子 42 Confirmation](../outputs/step_dpo/answer_retention/eval/confirmation-b0.3-s42.jsonl) · [种子 43 Confirmation](../outputs/step_dpo/answer_retention/eval/confirmation-b0.3-s43.jsonl)

<!-- step-dpo-answer-retention-start -->

### 对基座已答对的终答加入保留约束

沿用 377 对偏好、292 道训练题。其中终答 352 对，第二跳查询 25 对。在 235 道基座已答对且正例与贪心动作完全一致的训练题上，逐 token 比较正确答案与最强替代 token 的 logit 差。参考差值封顶为 2，低于参考的部分乘以 0.5 纳入损失。其余训练数据和损失沿用上一轮。

开发集选出 β=0.3。新确认集有 700 道 HotpotQA 和 300 道算术。原 400 题作为探索性复测。选中配置未通过新确认集上相对基座的两种子配对确认。

相对基座，两个种子共同修正 11 道题，共同丢失 1 道题。

链路成功同时要求答对和至少一次工具调用成功。错误率按题计算，配对区间使用 10,000 次分层 Bootstrap。

| 新 1,000 题 | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 708/1000 (70.80%) | 70.80% | 82.18% | 58.29% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 712/1000 (71.20%) | 71.20% | 82.51% | 58.86% | 100.00% | 2.00 | 1.00 | 8 / 4 | +0.40 [-0.30, +1.10] |
| targeted-s42 | 719/1000 (71.90%) | 71.90% | 83.08% | 59.86% | 100.00% | 2.00 | 1.00 | 14 / 3 | +1.10 [+0.30, +1.90] |
| targeted-s43 | 719/1000 (71.90%) | 71.90% | 82.99% | 59.86% | 100.00% | 2.00 | 1.00 | 13 / 2 | +1.10 [+0.40, +1.90] |
| b0.1-s42 | 721/1000 (72.10%) | 72.10% | 83.15% | 60.14% | 100.00% | 2.00 | 1.00 | 15 / 2 | +1.30 [+0.50, +2.10] |
| b0.1-s43 | 718/1000 (71.80%) | 71.80% | 83.03% | 59.71% | 100.00% | 2.00 | 1.00 | 10 / 0 | +1.00 [+0.40, +1.70] |
| b0.3-s42 | 716/1000 (71.60%) | 71.60% | 82.91% | 59.43% | 100.00% | 2.00 | 1.00 | 13 / 5 | +0.80 [+0.00, +1.70] |
| b0.3-s43 | 721/1000 (72.10%) | 72.10% | 83.06% | 60.14% | 100.00% | 2.00 | 1.00 | 14 / 1 | +1.30 [+0.60, +2.10] |

| 新 1,000 题 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 29.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 28.80% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| targeted-s42 | 28.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| targeted-s43 | 28.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 27.90% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 28.20% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 28.40% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 27.90% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| 新确认集 HotpotQA 配对 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| base | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 8 / 4 | +0.57 [-0.43, +1.57] |
| targeted-s42 | 14 / 3 | +1.57 [+0.43, +2.71] |
| targeted-s43 | 13 / 2 | +1.57 [+0.57, +2.71] |
| b0.1-s42 | 15 / 2 | +1.86 [+0.86, +3.00] |
| b0.1-s43 | 10 / 0 | +1.43 [+0.57, +2.43] |
| b0.3-s42 | 13 / 5 | +1.14 [+0.00, +2.29] |
| b0.3-s43 | 14 / 1 | +1.86 [+0.86, +3.00] |

| 原 400 题探索性复测 | Holdout | Confirmation | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 143/200 | 137/200 | 280/400 (70.00%) | 70.00% | 80.91% | 57.14% | 100.00% | 2.00 | 1.00 | 4 / 2 | +0.50 [-0.75, +1.75] |
| b0.1-s43 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 80.63% | 57.14% | 100.00% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.3-s42 | 144/200 | 138/200 | 282/400 (70.50%) | 70.50% | 81.16% | 57.86% | 100.00% | 2.00 | 1.00 | 4 / 0 | +1.00 [+0.25, +2.00] |
| b0.3-s43 | 142/200 | 138/200 | 280/400 (70.00%) | 70.00% | 80.49% | 57.14% | 100.00% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |

| 原 400 题 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 29.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

上一轮对照训练使用 β=0.3。β 相同的两次实验用于比较是否加入答案保留约束。

| 新确认集相对上一轮同种子模型 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| b0.1-s42 | 4 / 2 | +0.20 [-0.30, +0.70] |
| b0.1-s43 | 4 / 5 | -0.10 [-0.70, +0.50] |
| b0.3-s42 | 3 / 6 | -0.30 [-0.90, +0.30] |
| b0.3-s43 | 5 / 3 | +0.20 [-0.30, +0.80] |

下表在已知正确的训练前缀上逐 token 评分。所有答案 token 排首位是一项局部训练指标。

| 模型 | 所有答案 token 排首位 | 低于基座上限的 token |
|---|---:|---:|
| base | 235/235 | 0/1022 |
| b0.3-s42 | 235/235 | 2/1022 |
| b0.3-s43 | 235/235 | 1/1022 |
| targeted-s42 | 235/235 | 1/1022 |
| targeted-s43 | 235/235 | 2/1022 |

#### 原 400 题的纠错轨迹

**hotpot-5adf72095542992d7e9f935d（holdout）** The New York, Westchester and Boston Railway has a terminus at the New York city in what county?

参考答案为 **Westchester**。

- **base** 终答「Westchester County」，EM 0。检索「The New York, Westchester and Boston Railway has a terminus at the New York city in what county?」，排名前四为 New York, Westchester and Boston Railway、Quaker Ridge (NYW&amp;B station)、New York State Route 9A、Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester County"}」。
- **seed42** 终答「Westchester」，EM 1。检索「The New York, Westchester and Boston Railway has a terminus at the New York city in what county?」，排名前四为 New York, Westchester and Boston Railway、Quaker Ridge (NYW&amp;B station)、New York State Route 9A、Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester"}」。
- **seed43** 终答「Westchester」，EM 1。检索「The New York, Westchester and Boston Railway has a terminus at the New York city in what county?」，排名前四为 New York, Westchester and Boston Railway、Quaker Ridge (NYW&amp;B station)、New York State Route 9A、Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester"}」。
- **trajectory** 终答「Westchester County」，EM 0。检索「The New York, Westchester and Boston Railway has a terminus at the New York city in what county?」，排名前四为 New York, Westchester and Boston Railway、Quaker Ridge (NYW&amp;B station)、New York State Route 9A、Esplanade (Bronx) → 「{"thought":"The railway ran from the southernmost part of the South Bronx to Mount Vernon, which is in Westchester County.","action":"finish","answer":"Westchester County"}」。

**hotpot-5ae057fd55429945ae959328（holdout）**  Robert Smith founded the multinational company headquartered in what city?

参考答案为 **Golden Valley, Minnesota,**。

- **base** 终答「Golden Valley」，EM 0。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}」。
- **seed42** 终答「Golden Valley, Minnesota」，EM 1。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}」。
- **seed43** 终答「Golden Valley, Minnesota」，EM 1。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}」。
- **trajectory** 终答「Golden Valley」，EM 0。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}」。


```bash
python3 -m scripts.compare_step_dpo_answer_retention --metadata-only
```

[冻结协议](../outputs/step_dpo/answer_retention/protocol.json) · [逐题配对结果](../outputs/step_dpo/answer_retention/comparison.json) · [案例完整轨迹](../outputs/step_dpo/answer_retention/improved_cases.json)

<!-- step-dpo-answer-retention-end -->

<!-- step-dpo-semantic-mixed-start -->

### 语义复核后的单步 DPO（原训练集重新筛选）

训练题共 500 道。入选 325 对，覆盖 140 道题。其中终答 315 对，第二跳检索 10 对。其中 9 对的两侧都从完整消息前缀直接采样。选中分支共重放 500 条。所有样本均通过协议及答案评分复核。训练使用 Qwen3-8B、LoRA r=16、alpha=32、BF16、学习率 1e-5 和两轮训练，偏好损失对比同前缀的完整单步动作，正动作 NLL 权重为 0.1。对照 β=0.1 与 0.3，每组使用两个随机种子。

开发集选出 β=0.1。独立确认集使用 700 道问答和 300 道算术。在独立确认集上，未获得两个种子配对区间下界均大于零的证据。

原 400 题为探索性复测。链路成功要求答对且至少成功调用一次工具。错误占比以题为分母，置信区间由 10,000 次分层配对 Bootstrap 计算。

| 原 400 题探索性复测 | Holdout | Confirmation | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 144/200 | 142/200 | 286/400 (71.50%) | 71.50% | 81.93% | 59.29% | 100.00% | 2.00 | 1.00 | 11 / 3 | +2.00 [+0.25, +4.00] |
| b0.1-s43 | 143/200 | 141/200 | 284/400 (71.00%) | 71.00% | 81.77% | 58.57% | 100.00% | 2.00 | 1.00 | 9 / 3 | +1.50 [+0.00, +3.25] |
| b0.3-s42 | 141/200 | 138/200 | 279/400 (69.75%) | 69.75% | 80.74% | 56.79% | 100.00% | 2.00 | 1.00 | 4 / 3 | +0.25 [-1.00, +1.50] |
| b0.3-s43 | 141/200 | 140/200 | 281/400 (70.25%) | 70.25% | 80.85% | 57.50% | 100.00% | 2.00 | 1.00 | 6 / 3 | +0.75 [-0.75, +2.25] |

| 原 400 题 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 28.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 29.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 30.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 29.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

启用模型的第二跳查询后，仍使用原 400 题，配对基准为同一流程下的基座。

| 两跳流程诊断 | Holdout | Confirmation | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 81.25% | 57.14% | 100.00% | 2.70 | 1.70 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.43% | 57.50% | 100.00% | 2.70 | 1.70 | 7 / 6 | +0.25 [-1.50, +2.00] |
| b0.1-s42 | 143/200 | 142/200 | 285/400 (71.25%) | 71.25% | 82.18% | 58.93% | 100.00% | 2.70 | 1.70 | 12 / 7 | +1.25 [-0.75, +3.50] |
| b0.1-s43 | 142/200 | 140/200 | 282/400 (70.50%) | 70.50% | 81.89% | 57.86% | 100.00% | 2.70 | 1.70 | 11 / 9 | +0.50 [-1.75, +2.75] |

| 两跳流程诊断 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.00% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 29.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 28.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 29.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| 新 1,000 题 | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 732/1000 (73.20%) | 73.20% | 82.20% | 61.71% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 733/1000 (73.30%) | 73.30% | 82.25% | 61.86% | 100.00% | 2.00 | 1.00 | 5 / 4 | +0.10 [-0.50, +0.70] |
| b0.1-s42 | 735/1000 (73.50%) | 73.50% | 82.33% | 62.14% | 100.00% | 2.00 | 1.00 | 15 / 12 | +0.30 [-0.70, +1.30] |
| b0.1-s43 | 735/1000 (73.50%) | 73.50% | 82.44% | 62.14% | 100.00% | 2.00 | 1.00 | 15 / 12 | +0.30 [-0.70, +1.30] |
| b0.3-s42 | 734/1000 (73.40%) | 73.40% | 82.24% | 62.00% | 100.00% | 2.00 | 1.00 | 13 / 11 | +0.20 [-0.70, +1.20] |
| b0.3-s43 | 737/1000 (73.70%) | 73.70% | 82.43% | 62.43% | 100.00% | 2.00 | 1.00 | 15 / 10 | +0.50 [-0.50, +1.50] |

| 新 1,000 题 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 26.80% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 26.70% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 26.50% | 0.30% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 26.50% | 0.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 26.60% | 0.30% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 26.30% | 0.30% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| 新确认集 HotpotQA 配对 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| base | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 5 / 4 | +0.14 [-0.71, +1.00] |
| b0.1-s42 | 15 / 12 | +0.43 [-1.00, +1.86] |
| b0.1-s43 | 15 / 12 | +0.43 [-1.00, +1.86] |
| b0.3-s42 | 13 / 11 | +0.29 [-1.00, +1.71] |
| b0.3-s43 | 15 / 10 | +0.71 [-0.71, +2.14] |

下表取训练最后 20 次优化更新的均值。对数概率的变化以冻结基座为参照。

| 模型 | 正动作 NLL | 正动作 log 概率变化 | 负动作 log 概率变化 |
|---|---:|---:|---:|
| b0.1-s42 | 0.193 | -2.005 | -20.714 |
| b0.1-s43 | 0.228 | -1.943 | -18.407 |
| b0.3-s42 | 0.166 | -0.978 | -14.084 |
| b0.3-s43 | 0.203 | -1.009 | -12.501 |

#### 原 400 题的纠错轨迹

**hotpot-5ae394e05542990afbd1e18d（holdout）** "The Fixer" is a song from an album produced by who ?

参考答案为 **Brendan O'Brien**。

- **base** 终答「The text does not mention the producer of Backspacer.」，EM 0。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **trajectory** 终答「The text does not mention the producer of Backspacer.」，EM 0。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the Backspacer album, which is Pearl Jam's ninth studio album. The text does not mention the producer of Backspacer.","action":"finish","answer":"The text does not mention the producer of Backspacer."}」。
- **seed42** 终答「Brendan O'Brien」，EM 1。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from the album Backspacer, which is mentioned in the excerpt about the band Pearl Jam.","action":"finish","answer":"Brendan O'Brien"}」。
- **seed43** 终答「Brendan O'Brien」，EM 1。检索「"The Fixer" is a song from an album produced by who ?」，排名前四为 The Fixer (song)、Como Tu Mujer、Bigger Hands、Owari no Hoshi no Love Song → 「{"thought":"The Fixer is from Pearl Jam's album Backspacer, which was produced by Brendan O'Brien.","action":"finish","answer":"Brendan O'Brien"}」。

**hotpot-5aba902455429901930fa834（holdout）** Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"

参考答案为 **Gene Serdena**。

- **base** 终答「Michael Sheen and Laurence Fishburne are already listed, so no additional names are provided in the excerpt.」，EM 0。检索「Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"」，排名前四为 Passengers (2016 film)、The Gospel of Us、The Hunger Games (film)、Ant-Man and the Wasp → 「{"thought":"The excerpt mentions other actors in Passengers besides the listed ones.","action":"finish","answer":"Michael Sheen and Laurence Fishburne are already listed, so no additional names are provided in the excerpt."}」。
- **trajectory** 终答「Michael Sheen and Laurence Fishburne are already listed, so the answer is no additional actors are mentioned.」，EM 0。检索「Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"」，排名前四为 Passengers (2016 film)、The Gospel of Us、The Hunger Games (film)、Ant-Man and the Wasp → 「{"thought":"The excerpt mentions other actors in 'Passengers' besides the listed ones.","action":"finish","answer":"Michael Sheen and Laurence Fishburne are already listed, so the answer is no additional actors are mentioned."}」。
- **seed42** 终答「Gene Serdena」，EM 1。检索「Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"」，排名前四为 Passengers (2016 film)、The Gospel of Us、The Hunger Games (film)、Ant-Man and the Wasp → 「{"thought":"The excerpt mentions Gene Serdena as a set decorator nominated for an Academy Award for 'Passengers' but does not list any other actors.","action":"finish","answer":"Gene Serdena"}」。
- **seed43** 终答「Gene Serdena」，EM 1。检索「Besides Jennifer Lawrence, Chris Pratt, Michael Sheen, and Laurence Fishburne, who else acted in the movie, "Passengers?"」，排名前四为 Passengers (2016 film)、The Gospel of Us、The Hunger Games (film)、Ant-Man and the Wasp → 「{"thought":"The excerpt mentions Gene Serdena as a set decorator nominated for an Academy Award for 'Passengers' but does not list any other actors.","action":"finish","answer":"Gene Serdena"}」。


```bash
python3 -m scripts.compare_step_dpo_semantically_reviewed mixed --metadata-only
```

[冻结协议](../outputs/step_dpo/semantic_preferences/dpo/protocol.json) · [逐题统计](../outputs/step_dpo/semantic_preferences/dpo/comparison.json) · [完整轨迹](../outputs/step_dpo/semantic_preferences/dpo/improved_cases.json)

<!-- step-dpo-semantic-mixed-end -->

<!-- step-dpo-semantic-hard-start -->

### 语义复核后的单步 DPO（难题训练集）

训练题共 500 道。入选 309 对，覆盖 44 道题。其中终答 203 对，第二跳检索 106 对。其中 309 对的两侧都从完整消息前缀直接采样。选中分支共重放 431 条。所有样本均通过协议及答案评分复核。其中 44 对采用同组内会产生已核实错答的另一个不同动作，训练按题平衡总权重。训练使用 Qwen3-8B、LoRA r=16、alpha=32、BF16、学习率 1e-5 和两轮训练，偏好损失对比同前缀的完整单步动作，正动作 NLL 权重为 0.1。对照 β=0.1 与 0.3，每组使用两个随机种子。

开发集选出 β=0.1。独立确认集使用 700 道问答和 300 道算术。在独立确认集上，未获得两个种子配对区间下界均大于零的证据。

原 400 题为探索性复测。链路成功要求答对且至少成功调用一次工具。错误占比以题为分母，置信区间由 10,000 次分层配对 Bootstrap 计算。

| 原 400 题探索性复测 | Holdout | Confirmation | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.60% | 56.43% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.68% | 56.43% | 100.00% | 2.00 | 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| b0.1-s42 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.65% | 56.43% | 100.00% | 2.00 | 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| b0.1-s43 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 80.71% | 57.14% | 100.00% | 2.00 | 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.3-s42 | 141/200 | 137/200 | 278/400 (69.50%) | 69.50% | 80.71% | 56.43% | 100.00% | 2.00 | 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| b0.3-s43 | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 80.71% | 57.14% | 100.00% | 2.00 | 1.00 | 4 / 2 | +0.50 [-0.75, +1.75] |

| 原 400 题 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 30.50% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 30.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

启用模型的第二跳查询后，仍使用原 400 题，配对基准为同一流程下的基座。

| 两跳流程诊断 | Holdout | Confirmation | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 141/200 | 139/200 | 280/400 (70.00%) | 70.00% | 81.25% | 57.14% | 100.00% | 2.70 | 1.70 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.43% | 57.50% | 100.00% | 2.70 | 1.70 | 7 / 6 | +0.25 [-1.50, +2.00] |
| b0.1-s42 | 142/200 | 139/200 | 281/400 (70.25%) | 70.25% | 81.75% | 57.50% | 100.00% | 2.70 | 1.70 | 4 / 3 | +0.25 [-1.00, +1.50] |
| b0.1-s43 | 145/200 | 138/200 | 283/400 (70.75%) | 70.75% | 81.91% | 58.21% | 100.00% | 2.70 | 1.70 | 6 / 3 | +0.75 [-0.75, +2.25] |

| 两跳流程诊断 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 30.00% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 29.75% | 0.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 29.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 29.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| 新 1,000 题 | 成功 | EM | F1 | 问答 EM | 算术 EM | 平均步数 | 平均工具调用 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 722/1000 (72.20%) | 72.20% | 82.67% | 60.29% | 100.00% | 2.00 | 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 728/1000 (72.80%) | 72.80% | 82.94% | 61.14% | 100.00% | 2.00 | 1.00 | 9 / 3 | +0.60 [+0.00, +1.30] |
| b0.1-s42 | 728/1000 (72.80%) | 72.80% | 83.00% | 61.14% | 100.00% | 2.00 | 1.00 | 8 / 2 | +0.60 [+0.00, +1.20] |
| b0.1-s43 | 726/1000 (72.60%) | 72.60% | 82.79% | 60.86% | 100.00% | 2.00 | 1.00 | 6 / 2 | +0.40 [-0.10, +1.00] |
| b0.3-s42 | 725/1000 (72.50%) | 72.50% | 82.66% | 60.71% | 100.00% | 2.00 | 1.00 | 7 / 4 | +0.30 [-0.30, +0.90] |
| b0.3-s43 | 730/1000 (73.00%) | 73.00% | 83.20% | 61.43% | 100.00% | 2.00 | 1.00 | 8 / 0 | +0.80 [+0.30, +1.40] |

| 新 1,000 题 | 答错或未答 | JSON 无效 | 工具幻觉 | 参数错误 | 工具运行失败 | 循环调用 | 超出步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 27.80% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| trajectory | 27.20% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s42 | 27.20% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.1-s43 | 27.40% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s42 | 27.50% | 0.10% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| b0.3-s43 | 27.00% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

| 新确认集 HotpotQA 配对 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|
| base | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 9 / 3 | +0.86 [-0.14, +1.86] |
| b0.1-s42 | 8 / 2 | +0.86 [+0.00, +1.71] |
| b0.1-s43 | 6 / 2 | +0.57 [-0.14, +1.43] |
| b0.3-s42 | 7 / 4 | +0.43 [-0.43, +1.43] |
| b0.3-s43 | 8 / 0 | +1.14 [+0.43, +2.00] |

下表取训练最后 20 次优化更新的均值。对数概率的变化以冻结基座为参照。

| 模型 | 正动作 NLL | 正动作 log 概率变化 | 负动作 log 概率变化 |
|---|---:|---:|---:|
| b0.1-s42 | 0.093 | +0.099 | -0.351 |
| b0.1-s43 | 0.097 | +0.129 | -0.317 |
| b0.3-s42 | 0.093 | +0.103 | -0.242 |
| b0.3-s43 | 0.097 | +0.127 | -0.317 |

#### 原 400 题的纠错轨迹

**hotpot-5ae057fd55429945ae959328（holdout）**  Robert Smith founded the multinational company headquartered in what city?

参考答案为 **Golden Valley, Minnesota,**。

- **base** 终答「Golden Valley」，EM 0。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}」。
- **trajectory** 终答「Golden Valley」，EM 0。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"The text states Robert Smith founded General Mills in 1856. The General Mills headquarters is in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley"}」。
- **seed42** 终答「Golden Valley, Minnesota」，EM 1。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}」。
- **seed43** 终答「Golden Valley, Minnesota」，EM 1。检索「 Robert Smith founded the multinational company headquartered in what city?」，排名前四为 Robert Smith (Illinois politician)、Corey Smith (artist)、Hyrum W. Smith、Equinix → 「{"thought":"Robert Smith founded General Mills, which is headquartered in Golden Valley, Minnesota.","action":"finish","answer":"Golden Valley, Minnesota"}」。

**hotpot-5a8f03855542997ba9cb3186（confirmation）** The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?

参考答案为 **hydrogenated**。

- **base** 终答「hydrogenated fats」，EM 0。检索「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，排名前四为 The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated fats"}」。
- **trajectory** 终答「hydrogenated」，EM 1。检索「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，排名前四为 The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated"}」。
- **seed42** 终答「hydrogenated」，EM 1。检索「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，排名前四为 The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated"}」。
- **seed43** 终答「hydrogenated」，EM 1。检索「The Collection at RiverPark is anchored by Target and an American supermarket chain that features foods without what type of fat?」，排名前四为 The Collection at RiverPark、Whole Foods Market、Shun Fat Supermarket、WinCo Foods → 「{"thought":"The Collection at RiverPark is anchored by Target and Whole Foods Market. Whole Foods Market features foods without hydrogenated fats.","action":"finish","answer":"hydrogenated"}」。


```bash
python3 -m scripts.compare_step_dpo_semantically_reviewed hard --metadata-only
```

[冻结协议](../outputs/step_dpo/hard_level/semantic_review/dpo/protocol.json) · [逐题统计](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json) · [完整轨迹](../outputs/step_dpo/hard_level/semantic_review/dpo/improved_cases.json)

<!-- step-dpo-semantic-hard-end -->

#### 完整动作 DPO 的逐题诊断

开发集选中的 β=0.1 两个种子在原 400 题上共同修正 2 题。两题分别补出 `Golden Valley, Minnesota` 的州名，以及把 `hydrogenated fats` 缩为参考答案 `hydrogenated`。两组同时出现把 `Zack Snyder` 写成 `Zack Snyder's 2004 remake` 的 EM 回退。这几题仍按同一参考答案评分，案例中的事实和答案范围变化可以从轨迹直接核对。[原 400 题的逐题结果](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json)

按题核对基座首次成功检索的观察，原 400 题里答错的 122 道问答都返回了全部标注支持文档。其中 120 道为非是非题，规范化后的参考答案在这 120 道题的支持文档中都有连续词匹配。独立确认集答错的 278 道问答也全部返回了支持文档，274 道非是非题中 273 道有相同的词面覆盖。词面覆盖衡量证据进入观察的情况，串联证据和确定终答仍由模型完成。[原题基座统计](../outputs/step_dpo/hard_level/semantic_review/dpo/comparison.json) · [确认集基座轨迹](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-base.jsonl)

1,000 题确认集也包含可核实的内容修正与回退。下列组别用题面发起同一次 BM25 检索，两种子在所列题目上给出相同终答。

| 已核对的问答 | 观测到的证据 | 基座终答 → 两个 Step-DPO 种子的终答 |
|---|---|---|
| Morrie Schwartz 生前葬礼的电影由谁执导 | `Living funeral` 将葬礼关联到 `Tuesdays with Morrie`，电影条目标出导演 Mick Jackson | Mitch Albom → Mick Jackson |
| Champlain Canal 与 Warren County Canal 哪条更靠东 | 观察分别给出纽约州与俄亥俄州的位置 | 认为无法判断 → Champlain Canal |
| 2013 年 6 Hours of Silverstone 的一位获胜者为哪家媒体解说 | `Allan McNish` 给出其解说工作为 BBC Formula One | BBC Formula One → Allan McNish |

原轨迹 DPO 在这三道题上也给出了与 Step-DPO 相同的终答。在训练动作上，两个选中种子的正例平均对数概率分别增加 0.099 和 0.129。给定 36 对复现基座错误的终答前缀时，两种子分别在 5 对和 6 对上把正确 token 排到首位。这 36 对来自 12 道训练题，合并重复后共有 21 个不同前缀，两种子分别在 3 个和 4 个前缀上把已核实的正分支 token 排首位。[基座确认集轨迹](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-base.jsonl) · [种子 42](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-b0.1-s42.jsonl) · [种子 43](../outputs/step_dpo/hard_level/semantic_review/dpo/eval/fresh-b0.1-s43.jsonl)

500 道难题中，基座贪心终答答错 182 道。完整动作采样执行过全部 500 道。在这 182 道错题中，50 道在完整动作采样记录中至少有一个无协议错误、EM 为 1 的分支，132 道没有这样的分支。最终训练集覆盖 15 道基座答错题和 29 道基座答对题。按题平衡权重可以降低重复分支的影响，实际用来学习纠错的题面仍然有限。[基座训练题动作](../outputs/step_dpo/hard_level/seed_decisions.jsonl) · [人工复核记录](../outputs/step_dpo/hard_level/semantic_review/complete/semantic_decisions.jsonl) · [偏好集](../outputs/step_dpo/preferences.jsonl)

#### 追加实验的冻结设置

复查原始 token 后，36 对错误复现样本的首次分歧都在 `thought` 字段。追加两组实验。第一组对比首次分歧处的 token，并在这 36 对上增加定向正例监督。第二组保留各自的动作上下文，对终答的 `answer` 或第二跳的 `query` 字段计算偏好和正例 NLL。两组用同一批 309 对样本、两个 β 和两个种子。新确认集有 1,000 题，按 ID 和规范化题文与此前用过的各划分互斥。两组共享这批题和对照，组内 β 依据开发集确定，三种训练方法也按开发集的预定规则比较。[错误分歧监督协议](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/protocol.json) · [字段评分协议](../outputs/step_dpo/hard_level/semantic_review/dpo_fields/protocol.json) · [方法选择规则](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/method_selection_protocol.json)

两种追加方法都选出 β=0.3。两种子在开发集的成功数合计分别为完整动作 150/200、定向分歧 152/200、字段评分 151/200，因此定向分歧进入主要确认比较。定向分歧在 21 个训练错答前缀上将已核实的正确 token 排到首位的次数为 3 和 5。同一评测对完整动作权重得到 3 和 4，局部贪心行为的变化很小。[开发集选择记录](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/method_selection.json) · [定向种子 42 的 token 检查](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/learned-forks-s42.json) · [定向种子 43 的 token 检查](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/learned-forks-s43.json)

<!-- matched-reviewed-methods-start -->

### 追加实验的同题配对复盘

三种单步方法各自用开发集确定 β，再按两种子开发集表现提前确定比较口径。下面三种方法使用完全相同的确认题、基座、轨迹 DPO 和评测流程。原 400 题在此前已使用，配对区间按相同题目和划分计算。

| 模型 | 原 400 题成功 | 修正 / 丢失 | 净变化与 95% 区间（百分点） | 独立 1,000 题成功 | 修正 / 丢失 | 净变化与 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| 改进版 ReAct | 278/400 | 0 / 0 | +0.00 [+0.00, +0.00] | 729/1000 | 0 / 0 | +0.00 [+0.00, +0.00] |
| 轨迹 DPO | 278/400 | 3 / 3 | +0.00 [-1.25, +1.25] | 721/1000 | 4 / 12 | -0.80 [-1.60, -0.10] |
| 完整动作 β=0.1，42 | 278/400 | 2 / 2 | +0.00 [-1.00, +1.00] | 727/1000 | 4 / 6 | -0.20 [-0.90, +0.40] |
| 完整动作 β=0.1，43 | 280/400 | 3 / 1 | +0.50 [-0.50, +1.50] | 727/1000 | 4 / 6 | -0.20 [-0.80, +0.40] |
| 定向分歧 β=0.3，42 | 279/400 | 2 / 1 | +0.25 [-0.50, +1.25] | 727/1000 | 5 / 7 | -0.20 [-0.90, +0.50] |
| 定向分歧 β=0.3，43 | 279/400 | 2 / 1 | +0.25 [-0.50, +1.25] | 729/1000 | 5 / 5 | +0.00 [-0.60, +0.60] |
| 字段评分 β=0.3，42 | 279/400 | 3 / 2 | +0.25 [-0.75, +1.50] | 727/1000 | 4 / 6 | -0.20 [-0.80, +0.40] |
| 字段评分 β=0.3，43 | 279/400 | 2 / 1 | +0.25 [-0.50, +1.25] | 729/1000 | 4 / 4 | +0.00 [-0.60, +0.60] |

开发集选出定向分歧。原 400 题未通过双种子配对区间下界大于零的标准，独立 1,000 题未通过该标准。方法内超参及跨方法排序均按冻结的开发集规则确定。[方法选择](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/method_selection.json) · [确认集共用对照](../outputs/step_dpo/hard_level/semantic_review/dpo_fields/shared_controls.json)

<!-- matched-reviewed-methods-end -->

追加复验以上表的开发集选定模型直接流程收尾。完整动作发布版的两组 β 消融和两跳诊断在前文给出。

### 强制正确分支后的贪心续写

在正式偏好集里找到 36 对终答偏好，涉及 12 道训练题和 21 个不同的动作前缀。逐对重建 BM25 观察并比较完整消息，确认这 36 对的负分支从与基座相同的消息开始，且直到首次分歧 token 都复现基座路径。用冻结基座在相同历史下分别保留负分歧 token、替换为正分歧 token、保留正例到终答字段起始处，并以温度 0 生成剩余动作。最后一项直接回放此前通过复核的完整正动作。保留正例思考的条件未填入终答字段内容，思考文本本身可能已写出相关事实或答案。

| 给基座的动作前缀 | 符合正式正例标准的配对 | 至少有一条正确续写的独立前缀 |
|---|---:|---:|
| 保留原负分歧 token | 0/36 | 0/21 |
| 只替换首次分歧 token | 27/36 | 16/21 |
| 保留采样正例的思考 | 31/36 | 17/21 |
| 回放完整采样正动作 | 36/36 | 21/21 |

负分歧对照有 34/36 条复现原终答。另两条来自同一道题，终答发生变化，评分仍为错误。冻结基座在 36 对上的正负分歧 token 对数概率差中位数为 −1.125。定向训练使两个种子的中位数分别变为 −0.500 和 −0.750。在 16 个可以靠一个 token 恢复的前缀中，按同一前缀的全部缓存预测都选中可恢复 token 的口径，完整动作和定向训练的两个种子均只有 **3/16 和 4/16**。这说明已采到的部分纠错分支可以靠贪心续写走通，训练后仍很少成为首选。这些计数只描述 12 道训练题，主评测继续使用冻结的原始推理流程。[诊断协议](../outputs/step_dpo/hard_level/semantic_review/continuation_diagnostic/protocol.json) · [逐分支结果](../outputs/step_dpo/hard_level/semantic_review/continuation_diagnostic/comparison.json) · [冻结基座分歧概率](../outputs/step_dpo/hard_level/semantic_review/dpo_targeted/reference_logps.json)

```bash
python3 -m scripts.diagnose_step_dpo_continuations
```

<!-- recovery-margin-dpo-start -->

### 在训练回放确认的分歧处增加排名损失

沿用正式发布的 309 对偏好。在已有首次分歧 DPO、正例 NLL 与答对样本保留约束上，对 27 对回放可纠错样本增加损失，使同一前缀下任一个经过回放验证的 token 至少领先其余词表 token 0.5 个 logit。额外损失系数为 4，β 固定为此前开发集选中的 0.3。

| 模型 | 原 400 题成功 | EM | F1 | 平均步数 / 调用 | 修正 / 丢失 | 净变化与配对 95% 区间（百分点） | 纠错 token 首位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 改进版 ReAct | 278/400 | 69.50% | 80.60% | 2.00 / 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] | — |
| 轨迹 DPO | 278/400 | 69.50% | 80.68% | 2.00 / 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] | — |
| b0.3-s42 | 280/400 | 70.00% | 80.98% | 2.00 / 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] | 4/16 |
| b0.3-s43 | 277/400 | 69.25% | 80.56% | 2.00 / 1.00 | 1 / 2 | -0.25 [-1.25, +0.50] | 6/16 |

上一版定向训练的两个种子在同一批前缀上分别为 3/16 和 4/16。两种子在开发集的答对数合计从 152/200 变为 151/200。

原 400 题复测未达到独立确认的预设门槛。

[协议](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/protocol.json) · [完整统计与同种子对照](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/comparison.json)

用原始提示重新贪心作答时，两个种子在这些训练错题上分别答对 4/12 和 5/12。该统计检查模型是否自然走到可修复的路径。[训练题直接回放](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/training_diagnostic.json)

<!-- recovery-margin-dpo-end -->

逐题复核两个种子相对基座的成功状态变化，共涉及 5 道题。新增成功来自补出州名、把 `hydrogenated fats` 缩短为 `hydrogenated`，以及把 `Germany` 写成参考答案的 `German`。回退来自把 `Zack Snyder` 写成电影版本，以及把 `Marvel` 写成 `Marvel Comics`。这五题的基座和新模型使用了相同的关键事实。所有组的 JSON、工具幻觉、参数、执行、循环和超步数错误率均为 0。[holdout 种子 42 轨迹](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/eval/holdout-b0.3-s42.jsonl) · [confirmation 种子 43 轨迹](../outputs/step_dpo/hard_level/semantic_review/dpo_recovery_margin/eval/confirmation-b0.3-s43.jsonl)

### 在原偏好集未覆盖的基座错题上补采

在原 500 道训练题中按文件顺序冻结 167 道题。这些题的基座贪心终答未通过 EM、首次观察含支持证据，且题面未进入已发布的 309 对。使用两份冻结的监督 LoRA 各在同一套未改写的全文 BM25 提示下采 4 条完整动作，温度 0.8、top-p 0.98。两份 LoRA 的训练示范来自另一份 HotpotQA 训练划分，经 ID 和规范化题文核对与这批难题互斥。生成新的动作时，模型获取题面与原 BM25 观察。[单轮监督采样协议](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/supervised/protocol.json) · [两轮监督采样协议](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/supervised-intensive/protocol.json)

此前三路基座直接采样合计在其中 22 道题产生过合格正动作。两路监督模型分别在 42 道和 51 道题产生正动作，合并有 60 道，其中 41 道在上述基座记录中没有合格正例。58 道题有原评分下的正负动作。继承原有歧义排除并过滤表面差异后，复核池含 35 道题和 52 个独立错答提案。比如早期核查的演员题可以串起人物关系，题干把角色的亲属关系写成演员本人的关系，按原有歧义规范排除。[补采统计和数据指纹](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/review_protocol.json) · [复核提案](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/review_questions.jsonl)

原文支持四道新增事实纠错，每道保留 1 对。四个负分支均复现基座错答，正负动作共 8 条已重放并通过协议及评分检查。实例包括将 `Grendel` 改为题目所问的相似水灵 `Grindylow`，以及用两部电影的年份判断 `Planes` 上映较晚。候选版共 **313 对、48 道独立题**，其中终答 207 对、第二跳 106 对。正式发布版与此次数据加量对照分别保留，以便复算原 309 对实验。[人工证据和判定](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/manual_confirmations.json) · [新增样本清单](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/manifest.json) · [313 对候选偏好](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/preferences.jsonl)

此前三路基座直接采样在这四道题上均未生成合格正例。四对新增样本占按题平衡后总训练权重的 8.33%，均复现相同的基座错答文本。在正负样本的首次分歧位置，与基座实际贪心 token 路径精确一致的有 0 对。这一轮测试的是完整动作偏好能否迁移到基座的自然解码路径。[训练权重](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/weights.json) · [基座的训练题记录](../outputs/step_dpo/hard_level/seed_decisions.jsonl)

313 对模型的两个种子均完成 80 次优化步。用原始提示贪心复答时，两个种子都给出了与基座完全相同的四个错答。这四对新增偏好的正动作可在采样时出现，训练后自然解码仍沿用原错答。[种子 42 的复答轨迹](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/eval/added-training-b0.1-s42.jsonl) · [种子 43 的复答轨迹](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/eval/added-training-b0.1-s43.jsonl)

<!-- coverage-step-dpo-start -->

#### 新增内容纠错偏好后的原题复测

固定此前在开发集选出的 β=0.1。两种子均沿用完整动作 DPO、正例 NLL 0.1、学习率 1e-5、两轮和按题平衡的训练权重。

| 模型 | 成功 | EM | F1 | 平均步数 / 调用 | 修正 / 丢失 | 净变化与配对 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| base | 278/400 | 69.50% | 80.60% | 2.00 / 1.00 | 0 / 0 | +0.00 [+0.00, +0.00] |
| trajectory | 278/400 | 69.50% | 80.68% | 2.00 / 1.00 | 3 / 3 | +0.00 [-1.25, +1.25] |
| original-s42 | 278/400 | 69.50% | 80.65% | 2.00 / 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| b0.1-s42 | 278/400 | 69.50% | 80.62% | 2.00 / 1.00 | 2 / 2 | +0.00 [-1.00, +1.00] |
| original-s43 | 280/400 | 70.00% | 80.71% | 2.00 / 1.00 | 3 / 1 | +0.50 [-0.50, +1.50] |
| b0.1-s43 | 281/400 | 70.25% | 81.23% | 2.00 / 1.00 | 4 / 1 | +0.75 [-0.25, +2.00] |

用原提示直接复答 4 道新增基座错题，两个模型分别答对 0/4 和 0/4。
两种子未共同达到独立确认门槛。
[完整结果](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/comparison.json) · [训练协议](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/protocol.json)

<!-- coverage-step-dpo-end -->

和同种子的 309 对模型逐题配对后，种子 42 的成功题完全一致。种子 43 修正 2 道并丢失 1 道，净变化 +0.25 个百分点，配对 95% 区间为 −0.50 至 +1.25。修正包括把同为伊丽莎白一世别名的 `Gloriana` 换成参考用语 `The Virgin Queen`，以及 `Germany` 到 `German`。回退发生在靴子材质题，终答从 `sheepskin` 扩为 `sheepskin and Merino Wool`。表中各组的工具及协议错误率均为 0。[逐题对照](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/comparison.json) · [种子 43 的 holdout 轨迹](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/dpo/eval/holdout-b0.1-s43.jsonl)

<!-- coverage-decision-start -->

#### 新增四道题的完整动作概率与实际贪心分歧

在相同的全文 BM25 提示下，对采样正动作、采样负动作、基座原贪心动作做逐 token 评分。从正动作与基座原贪心动作首次不同的位置读取正 token 的排名，并回放干预后剩余的动作。只保留首次分歧时，强制给出正例到该 token 为止。保留思考时，强制给出正例到终答字段开头，终答由各模型自行生成。

| 模型 | 对照 | 正动作对数概率变化中位数 | 正动作对采样负动作的对数概率差变化 | 正动作对原贪心动作的对数概率差变化 | 正 token 首位 | 自由 / 首次分歧 / 思考后答对 |
|---|---|---:|---:|---:|---:|---:|
| base | base | +0.00 | +0.00 | +0.00 | 0/4 | 0 / 0 / 3 |
| 309-s42 | base | +0.43 | +0.33 | +0.17 | 0/4 | 0 / 0 / 3 |
| 309-s43 | base | -0.20 | -0.27 | -0.57 | 0/4 | 0 / 0 / 3 |
| 313-s42 | 309-s42 | +0.30 | +1.45 | +0.21 | 0/4 | 0 / 0 / 3 |
| 313-s43 | 309-s43 | +1.74 | +1.97 | +1.96 | 1/4 | 0 / 0 / 3 |

对照使用相同种子的 309 对模型或冻结基座。[逐题概率、首位 token 与续写结果](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/comparison.json)

从真实分歧位置逐 token 增加正例思考的前缀，冻结基座最早在额外预填 12、6、13 个 token 后答对三道题。第四道题在终答字段开始前的各个长度上均答错。预填文本包含候选思考，结果衡量人工干预下的续写能力。[逐长度回放](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/prefix-sweep.json)

<!-- coverage-decision-end -->

新增样本训练后，两个种子的正动作对数概率中位数分别上移 0.30 和 1.74。它们相对采样负动作的优势分别增加 1.45 和 1.97。两种子在真正贪心分歧处把正 token 排到首位的题数是 0 和 1。唯一首位案例是两部电影的上映先后。强制给出这个 token 时，模型后续仍答成上映较早的电影。四道题都需要后续动作内容才能走到正确答案。[模型概率和回放轨迹](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/313-s43.json)

#### 新增正例的思考证据复核

四个新增正动作都通过原来的终答和协议标准。额外查对思考内容时，发现一条正例声称 Heller 处理了第十四修正案。其观察明确说判决未处理相关条款是否对各州适用的问题。这是三道通过前缀干预答对的题之一。其余三条新增思考的关键事实都能在原观察中找到依据。以上判断只依据训练记录中的检索文段。[四条正例及其证据](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/decision_diagnostic/positive_rationale_review.json)

移除这条思考缺乏支持的正例后，供后续训练的候选版为 **312 对、47 道题**，含 206 对终答和 106 对第二跳检索。该版本沿用原来复核过的 309 对与 3 对新增样本。本次概率和配对结果仍对应实际训练过的 313 对模型。[312 对候选集版本清单](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/rationale_reviewed/manifest.json) · [候选偏好文件](../outputs/step_dpo/hard_level/semantic_review/coverage_sampling/rationale_reviewed/preferences.jsonl)

#### 既有正例的思考证据复核

对 312 对、47 道训练题的候选数据去重后，得到 222 个正动作。逐个验证用于复核的文段原文存在于该动作采样的观察中。冻结的 Qwen3-8B 用两种提示和排序分别筛查。两轮各完成 47 次生成，其中分别有 14 次和 6 次未产生有效审查格式。合并有效输出后，66 个动作进入人工核查，涉及 27 道题、104 对偏好。筛查误报较多，例如，把证据直接支持的 Saki 出生日期标成冲突。该筛查只记录有证据确认的问题，无法估计其漏报率。[范围和摘要](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/protocol.json) · [筛查统计](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/shortlist_stats.json)

确认一个正动作的思考没有支持其终答。题目问 Faxe 和 Heineken 共同在哪个国家酿造。正例思考把两者分别归到丹麦和荷兰，终答却填丹麦。观察中的 Royal Unibrew 文段明确说明该公司也在丹麦酿造 Heineken，这是这个终答需要的证据。同一思考因对应三个负动作而出现在三对偏好里。原前缀的同组采样无可用替代正动作，移除这三对。得到 **309 对、46 道题** 的候选版，含 203 对终答和 106 对第二跳。正式评测所用的数据仍可通过原路径回放，本次候选数据未训练、未做测试集评测。[人工核查凭据](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/manual_review.json) · [数据版本清单](../outputs/step_dpo/hard_level/semantic_review/positive_reasoning/manifest.json)

```bash
python3 -m scripts.audit_positive_reasoning --shortlist
python3 -m scripts.audit_positive_reasoning --publish-reviewed
```
