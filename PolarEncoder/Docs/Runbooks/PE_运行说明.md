# PolarEnc 运行说明：可暂停、可恢复

当前实现使用仓库根的 `.venv`，无需另建环境。以下命令从 `PolarEncoder/` 执行（PowerShell）。环境缺失时先回仓库根按[仓库 README](../../../README.md)同步锁定版本。不借用 PolarLIF 的环境。

## 1. 合成验收和准备官方训练数据

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
..\.venv\Scripts\python.exe -m polarenc.fetch_train
```

数据命令校验 [GLUE 官方 SST-2 ZIP](https://dl.fbaipublicfiles.com/glue/data/SST-2.zip) 和其中 `SST-2/train.tsv` 的 SHA-256；只提取这一份 TSV，不打开 ZIP 中的 `dev.tsv` 或 `test.tsv`。训练入口接受相同字节的原版 `train.tsv`，拒绝将持出文件或合成替代品传入真实训练。

## 2. 计时冒烟与 PE1 pilot

```powershell
..\.venv\Scripts\python.exe -m polarenc.pilot smoke --device cuda
..\.venv\Scripts\python.exe -m polarenc.pilot pilot --device cuda
..\.venv\Scripts\python.exe -m polarenc.pilot status results/pe1-pilot-v1
```

默认分别使用 `results/pe1-smoke-v1/` 和 `results/pe1-pilot-v1/`（本地目录）。计时冒烟用种子 `100`、每臂 1 轮，只用于预算外推，不用于挑超参。pilot 用 `100,101`，每个正则档完整跑三臂；按共同活动率与负支暴露准入，不按领先准确率选档。进入正式阶段仅接受完整且通过的 pilot。

**计时不等于效率验证。** 电池供电、供电状态未记录，或跨不同供电条件累计的训练时间、吞吐和每步时间只用于调度、预算与恢复排期；不用于模型间快慢比较、硬件效率或能耗结论。若要验证效率，另立实测方案，统一接电状态、电源模式、设备和负载，并按同一预热与同步口径重复测量。供电条件是执行记录，不修改已冻结的训练协议。

**暂停和恢复：**

- 前台按一次 **Ctrl+C**，当前批次优化步骤完成后保存并停在安全边界。正在校准、独立验证或重放时，当前只读阶段可能需要重算；下次启动不会重训已提交的 batch。
- 后台训练也可从另一个 PowerShell 请求暂停：

  ```powershell
  ..\.venv\Scripts\python.exe -m polarenc.pilot pause results/pe1-pilot-v1
  ..\.venv\Scripts\python.exe -m polarenc.pilot pilot --device cuda --resume
  ```

  对计时冒烟将 `pilot` 改为 `smoke`、目录改为 `results/pe1-smoke-v1`。正常 Ctrl+C 或 `--minutes 10` 的主动时间片暂停无需 `--resume`；重复原命令即可。`--resume` 只清除显式暂停标记，不删除检查点。
- 批次光标、模型、优化器、随机状态、历史和最早最佳权重存入同一原子替换的 `resume.pt`。每 32 个优化步、每轮和正常暂停保存。进程被强制杀死至多回滚到上一次完整提交；如果中断的是验证或重放，会重新执行该项。阶段预算累计到最近一次记录；强杀后，区间内未记录的时间不精确计入。
- 同一运行目录只允许一个写入者。代码、锁文件、配置、数据指纹或设备更改时拒绝续跑；修订协议使用新目录，不修改旧清单，也不要手工改 checkpoint 来绕过准入。

## 3. 正式训练、符号位置与留出评估

仅在 PE1 通过后运行。如果计划做联合确认，先跑 PE3 位置 pilot，再一次性登记 PE2/PE3 共有臂；否则仅冻结 PE2。二者使用不同输出目录，不能在留出揭盲后追加实验臂冒充共同冻结。

```powershell
# 只做 PE2
..\.venv\Scripts\python.exe -m polarenc.formal formal --device cuda

# 或先验收 PE3 位置，再登记并训练联合矩阵
..\.venv\Scripts\python.exe -m polarenc.formal position-pilot --device cuda
..\.venv\Scripts\python.exe -m polarenc.formal formal --device cuda `
  --directory results/pe-joint-v1 --joint-position results/pe-position-pilot-v1
```

独立评估命令只在正式目录状态为 `ready_for_holdout` 时可用；它会先校验完整矩阵和 checkpoint，再读取官方 `dev`。未过暴露审计要如实标记，不能把留出结果倒用于超参、选模或补臂。PE1 和正式训练入口不读留出。

```powershell
..\.venv\Scripts\python.exe -m polarenc.holdout --device cuda `
  --directory results/pe-formal-v1 --train data/SST-2/train.tsv --archive data/SST-2.zip
```

联合方案把 `--directory` 改为共同冻结的运行目录。正式运行同样支持 Ctrl+C、`--minutes` 与显式暂停标记；留出评估通过 Ctrl+C 独立暂停，重新执行原命令恢复。

## 4. PE4：冻结编码器并重训下游

详见 [PE4 判别协议](../Plans/PE4_冻结编码器判别实验.md)。训练只读取原联合运行的 `SB/MB` checkpoint 和 SST-2 官方训练文件，另写本地 `results/pe4-frozen-prefix-v1/`，不改原联合记录。先准备同字节版本的 [Stanford IMDb 压缩包](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz)（也可用 [D2L 镜像](https://d2l-data.s3-accelerate.amazonaws.com/aclImdb_v1.tar.gz)），存到本地 `data/aclImdb_v1.tar.gz`，不要解包。独立评估器校验冻结的 SHA-256、SHA-1 与 MD5。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.frozen_probe train --device cuda
..\.venv\Scripts\python.exe -m polarenc.frozen_probe pause
..\.venv\Scripts\python.exe -u -m polarenc.frozen_probe train --device cuda --resume
# 训练状态为 ready_for_holdout 后：
..\.venv\Scripts\python.exe -u -m polarenc.frozen_probe evaluate --device cuda
```

训练和评估都支持 Ctrl+C 与 `--minutes N`。显式 `pause` 后对正在执行的阶段加 `--resume`；若只想在终端看状态，查看本地 `summary.json`（外部评估另写 `holdout/summary.json`）。训练每 128 步、每轮和安全退出时原子保存；突然终止可能回退到最近已保存步。外部评估按完整单元提交预测，未提交单元需要重测。运行目录与原联合目录不能嵌套；改动已冻结源码、数据或环境后不得在相同目录续跑。

## 5. PE4-L：少量种子，长预算

[PE4-L 协议](../Plans/PE4L_长训练诊断.md)从原 PE4 的第 6 轮末模型、优化器、RNG 和批次状态继续。默认在本地 `results/pe4-long-v1/` 写入新记录。只训练 `signed/abs × 0,1,2`，续到第 24 轮；新外部面板为同一原版 IMDb 归档的官方 `train` 有标签部分，不进入模型拟合。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.frozen_probe_long train --device cuda
..\.venv\Scripts\python.exe -m polarenc.frozen_probe_long pause
..\.venv\Scripts\python.exe -u -m polarenc.frozen_probe_long train --device cuda --resume
# 训练状态为 ready_for_holdout 后：
..\.venv\Scripts\python.exe -u -m polarenc.frozen_probe_long evaluate --device cuda
```

暂停和恢复方式同上。评估按种子、臂、轮次提交；固定执行第 6/24 轮末状态，不以验证最佳权重替代。

## 6. PE4-D：掩码碰撞与逐槽只读重放

[PE4-D 协议](../Plans/PE4D_碰撞与逐槽重放.md)在原 SST-2 内部验证上读取 10 个正式 `SB` checkpoint，不重训或打开外部评估数据。逐种子原子提交到本地 `results/pe4-slot-diagnostics-v1/`；暂停中未提交的种子下次重算，既有完整种子经摘要校验后复用。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.slot_diagnostics run --device cuda
..\.venv\Scripts\python.exe -m polarenc.slot_diagnostics pause
..\.venv\Scripts\python.exe -u -m polarenc.slot_diagnostics run --device cuda --resume
```

正常 Ctrl+C 或 `--minutes N` 暂停后重复原命令即可。显式 `pause` 后用 `--resume`。诊断目录必须与原正式目录分开。

## 7. PE5：符号剂量冒烟与实际训练

[PE5 方案](../Plans/PE5_符号剂量方案.md)将同一个冻结 `SB` 码只在选定槽保留正负。冒烟只加载源 checkpoint、使用合成样本和标签；小批次里的正确数不作结果。预定的 `k=2` 自动在第一步检查安全续跑。冒烟单独写入本地 `results/pe5-dose-smoke-v1/`。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.sign_dose smoke --device cuda
..\.venv\Scripts\python.exe -m polarenc.sign_dose pause --directory results/pe5-dose-smoke-v1
..\.venv\Scripts\python.exe -u -m polarenc.sign_dose smoke --device cuda --resume
```

**本次冒烟已通过。** 使用原 `SB` 种子 0，`k=0/2/4` 各 4 个合成优化步；`k=2` 从第 2 批恢复。三组输入掩码、下游初始化、参数量及冻结前缀检查通过；根环境 88 项测试通过。见[本地冒烟摘要](../../results/pe5-dose-smoke-v1/summary.json)。

实际 `train` 是另一个子命令，要求先获得用户明确授权，并校验同版本冒烟通过。正式训练单独写入本地 `results/pe5-dose-train-v1/`。仅处理 SST-2 官方训练文件及原内部验证划分，不解析任何外部留出；完成状态为 `internal_training_complete`。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.sign_dose train --authorize-training --device cuda
..\.venv\Scripts\python.exe -m polarenc.sign_dose pause --directory results/pe5-dose-train-v1
..\.venv\Scripts\python.exe -u -m polarenc.sign_dose train --authorize-training --device cuda --resume
```

## 8. PE6：Yelp 跨域独立评估

[PE6 冻结方案](../Plans/PE6_Yelp跨域评估方案.md)统一评估原 PE2 的 `SB/MB` 及 PE5 四剂量模型。不重训，不改变旧 checkpoint、阈值或 SST-2 词表。将协议指定的 [Yelp 发布档案](https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz) 下载至本地 `data/yelp_review_polarity_csv.tgz`，不用解包。先验证两源运行与全部 60 个 checkpoint，再验证归档并只解析外部 `test` 成员。结果单独写入本地 `results/pe6-yelp-v2/`；早先 `v1` 在首次保存前因缺少写入函数导入退出，没有留存任何模型预测。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.yelp_transfer evaluate --device cuda
..\.venv\Scripts\python.exe -m polarenc.yelp_transfer pause
..\.venv\Scripts\python.exe -u -m polarenc.yelp_transfer evaluate --device cuda --resume
```

评估按完整模型保存分类 margin，恢复时校验旧单元而不会重算其前向。Ctrl+C 或 `--minutes N` 后可重复原命令；显式 `pause` 后加 `--resume`。

## 9. PE7：Amazon 与 TweetEval 冻结模型评估

按 [PE7 方案](../Plans/PE7_双新域端到端迁移方案.md)取得指定 Amazon CSV 原档案和 TweetEval 固定提交的两份官方测试文件，放在本地 `data/pe7/`，不用解包或下载 TweetEval 训练数据。[推理入口](../../polarenc/new_domain_transfer.py)验证原 PE2 与 PE6 的模型身份、确定性环境和数据摘要，随后冻结两块测试面板；每个「域 × checkpoint」原子完成，支持 Ctrl+C、`--minutes N` 和显式 `pause`。不重训或校准，不从 Amazon 训练成员解码文本。独立的 [审计入口](../../polarenc/new_domain_review.py)只读取保存分数，输出四面板的对照汇总及 SVG，不做推理。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.new_domain_transfer evaluate --device cuda
..\.venv\Scripts\python.exe -m polarenc.new_domain_transfer pause
..\.venv\Scripts\python.exe -u -m polarenc.new_domain_transfer evaluate --device cuda --resume
..\.venv\Scripts\python.exe -m polarenc.new_domain_review
```

正式推理和四面板审核分别用本地 `results/pe7-new-domains-v1/` 和 `results/pe7-review-v1/`；审计可用 `--output` 指定未使用的新目录。

## 10. PE8：两种训练来源的一种子四格试跑

[PE8 方案](../Plans/PE8_训练域与符号四格方案.md)只允许这一次种子 0 的四格试跑，不包含正式训练或外部结果入口。[试跑入口](../../polarenc/source_domain_pilot.py)只读取指定 SST-2 `train.tsv` 和官方 Amazon 档案的 `train.csv`，验证编码缓存后才续跑。首次执行会在 `sst2/MB` 的第一个优化步提交后主动退出（`forced_pause_after_one_step`）；第二条命令从第 2 批接续，四格各做到 3 轮、96 步并核对所选最佳轮。过程输出在本地 `results/pe8-source-pilot-v1/`，不写入之前任何阶段。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.source_domain_pilot pilot --device cuda
..\.venv\Scripts\python.exe -u -m polarenc.source_domain_pilot pilot --device cuda --resume
..\.venv\Scripts\python.exe -m polarenc.source_domain_pilot pause
```

Ctrl+C 或 `--minutes N` 为协作式停机；显式暂停标记和首步强制暂停都用 `--resume` 接续。正式多种子及对应未揭盲留出另行登记、授权。

## 11. PE9-S：同起点四臂合成冒烟

[冒烟协议](../Plans/PE9S_一次合成冒烟协议.md)只读取原联合模型种子 0 的 `SB` 最佳前缀和合成输入，无真实训练数据及留出入口。第一次预检失败目录已封存；修复与授权复跑用本地 `results/pe9-adaptive-smoke-v2/`。第一条命令会完成 FS/FA/US 及不停跑的 UA 对照，主 UA 保存第 1 步后退出；再用 `--resume` 续完并逐项核对与对照的模型、最优状态、AdamW、RNG 和光标。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.adaptive_probe smoke --device cuda --directory results/pe9-adaptive-smoke-v2
..\.venv\Scripts\python.exe -u -m polarenc.adaptive_probe smoke --device cuda --directory results/pe9-adaptive-smoke-v2 --resume
..\.venv\Scripts\python.exe -m polarenc.adaptive_probe pause --directory results/pe9-adaptive-smoke-v2
```

见 [冒烟记录](../Results/PE9S_同起点四格冒烟记录.md)。[候选正式方案](../Plans/PE9_同起点冻结解冻方案.md)及[留出元数据核验](../Plans/PE9_留出候选元数据核验.md)不构成正式训练和揭盲许可。

## 12. PE9 正式训练入口与完成复核

按 [正式锁定和交接](../Plans/PE9_正式锁定和交接.md)先取得真正的批准、独立保管方承诺和锁定抽样协议；没有这三份材料就不执行。下列 PowerShell 变量分别填写审核通过的批准 JSON、元数据承诺 JSON、抽样协议文件，不是评论原档或逐样本标签。入口只把摘要和预算传给训练器；不会打开或释放面板。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.adaptive_formal_gate train --device cuda `
  --directory results/pe9-adaptive-formal-v1 --approval $Approval --commitment $Commitment --holdout-protocol $HoldoutProtocol
..\.venv\Scripts\python.exe -m polarenc.adaptive_formal_gate pause --directory results/pe9-adaptive-formal-v1
```

可加 `--minutes N` 做协作式时间片；显式暂停后在原训练命令末尾加 `--resume`。改批准或总预算不能复用旧身份。非正常硬停留下的账本标记需独立审查，禁止绕过自动续跑。训练完整后，`python -m polarenc.adaptive_formal_verify --directory results/pe9-adaptive-formal-v1` 只读复核全部 checkpoint、配对种子和最早最佳轮，不读取真实数据或启动外部评估。

## 13. PE9-ED：已批准的一次性外评

[外评入口](../../polarenc/adaptive_eval.py)先复核全部 40 格的所选和末轮权重、正式环境、[密封承诺](../Results/PE9_ED_留出锁定记录.md)及复取规则，再取原版压缩包、重建 8,000 条的选中键／标签承诺。用原 SST-2 词表和零阈值；不重训、改分词或挑阈值。压缩包只存系统临时目录，序列和标签不写项目目录；未发布的状态记录用 Windows DPAPI 当前账户保护。中断后同账户同命令续做未提交状态（不发布部分成绩）；所有所选和末轮状态都评分后才写出完整汇总。已发布时同一命令仅验证正式前提与输出身份，不重新获取数据或评分。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.adaptive_eval --confirm-authorized-release
```

## 14. PE8F：正式训练准备与后续授权

[准备入口](../../polarenc/source_domain_prepare.py)只从两个官方训练源生成编码缓存、共享词表与指纹，不训练、不读取任何测试文本。运行目录不与一种子试跑或其他阶段重用。已准备的目录再次执行仅复核，不重复解析原件。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.source_domain_prepare
```

[正式冻结方案](../Plans/PE8F_完整训练冻结方案.md)需另锁共同留出。待有真实用户批准 JSON、保管方目录（`commitment.json`及 `permission/eligibility/embargo_evidence.json`）、已签核最终留出协议后，将其路径分别赋给 `$Approval`、`$Custody`、`$HoldoutProtocol` 才可调用[准入入口](../../polarenc/source_domain_gate.py)。保管方材料仅为摘要与计数，不是样本或原档；不能用测试 fixture 顶替。

```powershell
..\.venv\Scripts\python.exe -u -m polarenc.source_domain_gate train --device cuda `
  --directory results/pe8-formal-v1 --approval $Approval --custody $Custody --holdout-protocol $HoldoutProtocol --minutes 30
..\.venv\Scripts\python.exe -m polarenc.source_domain_gate pause --directory results/pe8-formal-v1
```

手动暂停后原命令加 `--resume`；时间片截止可以接续同一配置和预算。只有经重新核对的相同批准可继续；硬停的时钟异常或正式审计失败需要独立审核，预算耗尽不自动追加。训练入口不含外部评分；评估另行批准。

## 15. PE8X：先做 Amazon → SST-2 探索对照

[修订方案](../Plans/PE8X_Amazon主训练与SST2跨域对照.md)复用 §14 的固定训练缓存和 40 格训练逻辑，使用新的运行身份。它不以已揭盲的官方 `dev` 伪造盲态承诺，不绕过 §14 的正式独立新留出门槛。ScandiSent 不再是做 **PE8X 探索性对照**的前置条件；不进入本轮评估。

```powershell
..\.venv\Scripts\python.exe -m polarenc.source_domain_sst2_gate binding
# 仅在另行批准训练且审查批准 JSON 后，才执行下一条：
..\.venv\Scripts\python.exe -u -m polarenc.source_domain_sst2_gate train --approval $Approval --minutes 30
..\.venv\Scripts\python.exe -m polarenc.source_domain_sst2_gate pause
```

[PE8X 入口](../../polarenc/source_domain_sst2_gate.py)的 `binding` 仅打印目标、数据、协议和程序摘要，不生成用户批准。训练只接收这些摘要，既不读取 SST-2 `dev` 也不评分。手动暂停后用相同批准和目录加 `--resume`；训练完成不自动启动探索性评估。可用[只读复核器](../../polarenc/source_domain_verify.py) `python -m polarenc.source_domain_verify --directory results/pe8-sst2-dev-exploration-v1 --approval $Approval` 核对 40 格及训练预算；不读共同目标。

历史 `dev` 对照须另获评估批准，再执行 `..\.venv\Scripts\python.exe -u -m polarenc.source_domain_sst2_eval --confirm-authorized-evaluation`。此入口仅打开固定原版 `dev` 成员；全部 80 个状态完成前不写汇总，中途停止则不发布部分结果。同一冻结目录已完整发布后再次执行只检查身份和状态，不重新评分。详情见[探索结果](../Results/PE8X_SST2跨域探索结果.md)。
