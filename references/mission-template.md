---
research_mode: <conservative|aggressive>
mode_confirmed_by_user: <explicit-user-confirmation-required>
development_domains: []
confirmation_domains: []
control_server: gpu-ctrl
project_dir: /mnt/nas/projects/<project_name>
repo_dir: /mnt/nas/projects/<project_name>/repo
dataset_nas_path: /mnt/nas/datasets/<dataset_name>
dataset_key: <dataset_key>
conda_env: <conda_env>
run_cmd_template: 'python train.py --data-dir "$RGO_DATA_DIR" --out-dir "$RGO_JOB_DIR"'
venue: <CVPR|ICCV|ECCV|NeurIPS|ICML|ICLR|TPAMI>
primary_metric: <val_acc>
direction: <maximize|minimize>
secondary_metrics:
  - <tail_acc>
  - <ood_acc>
eval_files:
  - <eval.py>
  - <data/splits.json>
stage_a_min_gain: 0.005
max_gpus: <K>
max_hours: <H>
max_waves: <N>
github_repo: <owner/repo|none>
profile: <economy|balanced|research-max|research-ultra>
reasoning_effort: ""
model: gpt-6.3-astra
service_tier: ""
# Optional paper benchmark validation suites (flat strings: "name | /abs/nas/path | description"):
# stage_b_suites:
#   - "main_ext | /mnt/nas/datasets/<ext_name> | Main external & ablation table (read-only, zero feedback tuning)"
# stage_c_blind_suites:
#   - "blind_holdout | /mnt/nas/datasets/<blind_name> | One-shot prospective zero-tuning blind table (after human confirmation)"
# Optional scheduling & graduation governance overrides (defaults shown; surfaced in launch confirmation table):
max_active_focus: 3
max_wait_waves: 2
incubation_trials: 3
reserve_capacity: 8
max_auto_revisits: 1
explore_gpu_reserve: auto
new_family_cadence: 4
pareto_protection: true
batch_fill_gpus: true
graduation_min_signals: 2
graduation_require_nonnegative_primary: true
max_stage_b_per_lineage: 1
max_stage_b_candidates: 4
---

# CCF-A Autoresearch Mission Charter (任务书模板)

> **落盘前强制校验闭环**：
> 每个新项目必须先请用户明确选择保守或激进模式。不得沿用其他项目的选择，也不得根据推理档位猜测。确认后填入对应英文值并将 mode_confirmed_by_user 设为 true。分别列出获准开发域和全新确认域。激进模式需约定局部信号、探索预算及确认条件。
> 1. 用户可直接口述需求或提供半成品草稿；Codex 先在对话中整理为上方 YAML Frontmatter + 下方中文正文，**不要先写盘**。
> 2. 运行 `python3 scripts/research_state.py validate-mission --mission-file - --offline` 进行离线体检，按 **🔴 红灯必改项** 与 **🟡 黄灯科研建议** 逐项提示修改并给出补全选项，**有问题先和用户讨论**。
> 3. 用户确认无误后，再运行实机预检并原子落盘至 NAS：
>    `python3 scripts/research_state.py validate-mission --mission-file - --project-dir /mnt/nas/projects/<name> --research-mode <USER_SELECTED_MODE> --write-to-nas`
> 4. `research_daemon.py` 启动时也会自动复验 `<project_dir>/.autoresearch/mission.md`（🔴 红灯阻断，🟡 黄灯醒目提示放行；加 `--strict-mission` 可连黄灯也阻断）。

---

## 1. NAS 路径与运行环境（必填，默认在 `gpu-ctrl` 控制节点运行）
- **默认控制节点**：`gpu-ctrl`（直挂 NAS `/mnt/nas`，守护进程跑在 `gpu-ctrl` 的 `tmux` 里，通过 `$remote-gpu-orchestrator` 跨全集群调度空闲卡）
- **NAS 项目根目录 (`project_dir`)**：`/mnt/nas/projects/<project_name>`
- **NAS 代码仓路径 (`repo_dir`)**：`/mnt/nas/projects/<project_name>/repo`
- **数据集 NAS 路径 & Scratch Key**：`/mnt/nas/datasets/<dataset_name>`（`dataset_key`: `<dataset_key>`）
- **远端 Conda 环境 / 启动命令模板**：`env=<conda_env>`，例如 `python train.py --data-dir "$RGO_DATA_DIR" --out-dir "$RGO_JOB_DIR"`
- **单任务算力约束**：如 `单卡 <= 24GB/40GB/80GB`，并行最多占 `K` 张空闲卡

## 2. 论文定位与核心科学问题（必填，3–5 句）
- **目标会议**：`CVPR / ICCV / ECCV / NeurIPS / ICML / ICLR / TPAMI`
- **研究课题与核心痛点**：现有 SOTA 在什么场景/切片下存在什么本质缺陷？我们想提出什么类型的原则性贡献？
- **不接受的伪创新**：例如「不接受靠换更大骨干/额外外部数据刷点」「不接受推理开销翻倍」「不接受堆砌无关 Trick」

## 3. 评测契约与防作弊红线（必填）
- **主指标与方向**：如 `val_acc` (`maximize`) 或 `val_loss` (`minimize`)
- **重点关注的副指标 / 诊断切片（强烈建议填写）**：如 `tail_acc`、`small_ap`、`ood_acc`、`ece`、`modality_gap`、`visual_ablation_drop`、`peak_vram_gb`
- **必须锁死 SHA256 的只读文件 (`eval_files`)**：如 `eval.py,data/splits.json`
- **Stage-A 过关参考门槛 (`stage_a_min_gain`)**：如 `+0.005`（另支持目标切片显著改善或 2 点缩放斜率证据放行）

## 4. Stage-A（小规模验证）与 Stage-B（全量实验）口径（必填）
- **Stage-A 缩小问题宽度的方式**（*建议缩小问题宽度而非人为截断 Epoch，保证完整收敛与顿悟空间；若属于 LoRA/VLM 微调类天然短 epoch 任务，请在交互确认时说明*）：
  - 例如：使用 20% 分层子集 / 小基准（如 CIFAR-100 / Mini-Bench）/ 轻量骨干（如 ViT-S / ResNet-50）/ 单固定 Seed
- **Stage-B 全量标准（建议含多 Seed、核心消融与论文验收表）**：
  - 例如：全量数据集 + 目标旗舰骨干 + 3 Seeds（报 mean ± std）+ 核心 SOTA 基线与消融
  - 若论文还有**跨基准主表 / 完整外域消融表**，请显式填入顶部 `stage_b_suites`（格式 `name | /abs/nas/path | description`，只读防回喂调参）；若仅单数据集，请在此写明「仅主数据集」。
  - 若有 **prospective zero-tuning blind** 一次性盲测表，请显式填入 `stage_c_blind_suites`（并在第 5 节写明对 `stage_b_suites`/`stage_c_blind_suites` 的只读豁免，避免与“禁止读取其他项目”禁令冲突）。
  - **毕业晋升门禁**默认：`>= 2` 项 Stage-E 正向信号且主开发指标 `>= 0`（或源域/切片/缩放斜率通道达标），每谱系最多 `1` 个代表、全局最多 `Top-4` 谱系进入 Stage-B 套件。

## 5. 可修改边界与绝对禁区
- **允许探索与修改的模块**：如 `models/`、`losses/`、`train.py`、采样/对齐策略
- **禁止触碰或违反的约束**：如 `eval.py`、`splits.json`、禁止引入重量级新外部依赖、训练显存/推理延迟硬上限

## 6. 已有进展与避坑记录（老课题交接选填）
- **当前已测 Baseline 指标**：`Stage-A = ...` / `Stage-B = ...`
- **已踩过的坑 / 已证伪的死路（避免重跑）**：列出之前试过无效的方向
- **当前正在运行的 `run_id`**（若有）：`run_...`

## 7. 启动前必确认项（6 项缺一不可，顶部 Frontmatter 与脚本硬门禁双向校验）
- **研究模式（必填）** 每个新项目由用户明确选择 conservative 或 aggressive，禁止默认。
- **最大并发用卡数 (`max_gpus`)【必填】**：正整数，如 `2`（超额会被守护脚本硬拦截）
- **持续时长或波次上限 (`max_hours` / `max_waves`)【至少填一项】**：如 `max_hours: 12` 或 `max_waves: 6`（另一项可留 `null` 或 `0`）
- **实验存档的 GitHub 项目 (`github_repo`)【必填】**：明确写 `owner/repo` 或完整 URL（如暂不推 GitHub 请显式写 `none`）
- **推理算力档位 (`profile` 或 `reasoning_effort`)【必填】**：四选一显式指定 `economy` / `balanced` / `research-max` / `research-ultra`（已全档合并 `explore+idea` 为单次 `strategy`、合并 `design` 进 `builder`、去掉冗余 `analysis` 回合并引入 0-Token 证据包与 `critic_light`）：
  - `economy`（🟢 省钱档：战略探索+Idea `Medium`，关键 Critic/终审 `High`，轻量复核/核心实现 `Medium`，常规码/Debug `Low`）
  - `balanced`（🔵 均衡档：战略探索+Idea/关键 Critic/终审 `XHigh`，轻量复核/核心实现 `High`，常规码/Debug `Medium`）
  - `research-max`（Max）创新构思、深度评审和终审用 Max，常规评审和核心实现用 High，常规实现和排错用 Medium。
  - `research-ultra`（Ultra）创新构思、深度评审和终审用 Ultra，常规评审和核心实现用 Max，常规实现和排错用 High。
- **模型与加速（可选）**：默认 `model: gpt-6.3-astra`（在 `gpu-ctrl` 若需继承其默认配置可填 `""`）；通宵挂机默认标准档 `service_tier: ""`（省 33%–50% 成本，仅交互调试需要加速时设 `priority`）
- **调度防饿死与并发治理（可选，默认展示在启动参数确认表中供用户核对）**：
  - `max_active_focus: 3`（同时在研 `INCUBATE`/`DEEPEN` 谱系上限 `M`）、`max_wait_waves: 2`（超 2 波未跑自动 P0 强制抢占）、`incubation_trials: 3`（单谱系孵化上限）
  - `reserve_capacity: 8`（候选池上限，优先淘汰被前沿严格支配项）、`max_auto_revisits: 1`（每节点自动最多复审 1 次）
  - `explore_gpu_reserve: auto`（`>=4` 卡留 2 张探索专卡、`2–3` 卡留 1 张、单卡留 0 张）、`new_family_cadence: 4`（连续 4 波无新机制家族强制插入）
  - `pareto_protection: true`（主指标未崩且任一次指标/切片有明确增益时禁直接 `KILL`）、`batch_fill_gpus: true`（多卡空闲时同波批量填槽并发）
- **看门狗与故障模式（可选）**。默认 `--stall-minutes 25 --nan-kill-lines 5`。已授权无人值守时，Stage A 的普通工程故障默认自动修复，同一节点更换运行编号后仍累计，默认最多 2 次。显存不足、数据或评测风险、未知错误、数值发散、进程失联或卡死、Stage B 故障均暂停复核。如需所有失败都只读诊断，加 `--pause-on-failure`。


## 规划与证据

按 [分级规划](planning.md) 区分局部、分支和全局转向。记录方案的假设、对照、触发条件、失败分支、资源与去重配置。规划队列只提供候选，执行前重查授权与证据。保留最近三波进展、长期发现和原始档案，逐波记录用量。明确开发域判据和反证标准，独立评审、数据边界及预算始终有效。
