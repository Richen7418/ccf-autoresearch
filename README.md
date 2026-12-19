# ccf-autoresearch (`v1.1.3`)

**CCF-A 顶会级自主科研迭代 Skill（CV / Multimodal / ML Algorithms）**  
*An event-driven, zero-token-wait autonomous research & HITL workbench skill for Codex CLI targeting CCF-A venues (CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, AAAI, TPAMI, ACM MM).*

---

## 为什么需要它？ / Why `ccf-autoresearch`?

传统在单个 Codex 对话里靠“定时发消息”做自主科研，很容易在跑多小时 GPU 实验时出现 **中断停滞、上下文腐烂（Context Rot）、空烧 Token、只刷 Trick 缺乏跨领域启发、盲目截断 Epoch 错过顿悟（Grokking）** 等问题。

`ccf-autoresearch` 用 **外层零 Token 事件守护进程 + NAS 状态机 + 独立 Critic / Planning / Builder 隔离回合** 彻底重构了自治科研闭环：

- **100% NAS 持久化（零本地落盘）**：代码仓、方案树、文献卡片、评审日志、实验输出全部落盘在共享 NAS，本机不留任何项目文件。
- **前置任务书校验与引导补全（`validate-mission`）**：落盘前先做离线合规体检（🔴 红灯阻断 / 🟡 黄灯建议 + 短 Epoch 提醒）并引导补全，确认后再做 NAS 实机预检并原子落盘；守护进程启动时强制二次复验。
- **代码级 Stage-A → Stage-B 硬门禁（反假阴性保护）**：
  - 只有通过小规模验证（主指标提升、目标错误切片显著改善，或验证过的多尺度 Scaling-Slope 证据）+ 独立 Critic 批准 + 评测文件 SHA256 防作弊校验后，才允许自动发起大规模 / 多 Seed 的 Stage-B 实验。
  - **不人为截断 Epoch**：通过缩小问题宽度做 Stage-A，并监测常规延迟提升与静默预顿悟（Silent Pre-Grokking）信号，优先 `EXTEND` 而非误杀。
  - **Tier-1 原生超参校准 vs. 禁止无原则堆 Trick**，支持协同机制对 `(A+B)`、Pre-Kill Fidelity 保真门禁、Per-Slice Champions 跨分支综合、Serendipity 意外发现保护（`REFRAME`）。
- **双研究模式与预算治理（`conservative` / `aggressive` + `policies/`）**：每次启动新项目显式确认**保守模式**（经典 7 路裁决 + 严格逐级晋升）或**激进模式**（增设 Stage-E 低成本冻结快筛、`EXPLORE`/`INCUBATE` 与一次性 Stage-C 独立确认域）；配套 L0/L1/L2 分级规划器（`scripts/research_planner.py`）与同角色有界会话复用（`--role-context`，`scripts/role_context.py`）。
- **无损省 Token、分级记忆与原子批量 CLI（`v1.1.3` 新增）**：
  - **0-Token 审计表 + 缓存 `CLI_CHEAT_SHEET` + `mission.md` 变更检测**：消除回合内重复 `cat SKILL.md` / `references/*.md` / `scripts/*.py` 的开销，每波直出 0-Token Markdown 审计表（`ΔBase / ΔParent`、次指标、Stage-E、保真状态）；`mission.md` SHA256 变更时自动触发单波重读提醒；
  - **L1/L2 分级记忆与无损指令保留**：摘要内置 L1 方法家族索引（上限 15 个家族 + 溢出指针）与只读 L2 `research_state.py query` 检索（`--nodes`/`--family`/`--keyword`/`--top-stage-e`/`--include-reviews`），当前波与 `starved_p0` / `stage_b_pending` / `graduation_ready` 关键指令 100% 原文保留；
  - **保守 `critic_light` 路由与稳定会话复用**：仅对 `<2` 信号、负 `macro_bacc` 且无新前沿/毕业/意外发现/Stage-B 的常规筛查走轻量 `critic_light`；`role_context` 调整为 `28 min` TTL 并稳定 `contract_key`（纳入 `stage_b_suites`/`stage_c_blind_suites`/`scheduling`）；
  - **`starved_p0` 精准 L0 放行**：已有可执行 `critic_directive` 时保留 L0 执行而不误触发 L2（请求 `[NEW_IDEA]` 与四项文献调研 L2 保证完整不变）；
  - **两阶段原子批量写入 CLI**：新增 `add-nodes-batch --file -` 与 `record-review-batch --file -`，内存深拷贝校验回滚（出错零残留 `reviews/*.md`）、延迟单次候选池淘汰，混合 `REFRAME` 保留同批评审并置位 `REFRAME_ALERT`；同等高并发负载预计净省 **~35%–55%** Token 且不牺牲探索深度。
- **候选毕业晋升门禁与多表论文验收套件体检（`v1.1.2` 新增）**：
  - **为什么升级**：在长期探索中，成熟且跨域显著领先的 `INCUBATE` 谱系容易因缺乏毕业通道而永久卡死在 Stage-A、同时任务书漏配跨基准/消融表或与“禁读外部项目”条款冲突会导致论文主表无人执行，且候选池仅按源域淘汰会误踢跨域冠军。
  - **毕业门禁（`graduation_policy`）**：默认 `graduation_min_signals=2`、`graduation_require_nonnegative_primary=true`、`max_stage_b_per_lineage=1`、`max_stage_b_candidates=4`，成熟前沿谱系自动上浮 `graduation_ready`，强制 Critic 裁决 `DEEPEN --approve-stage-b` 或 `--reject-graduation-reason`；
  - **任务书多表校验（`stage_b_suites` / `stage_c_blind_suites`）**：`validate-mission` 自动拦截盲测重叠、外部路径与正文禁令冲突（红灯），并在漏配验收表或缺少盲测计划时给出黄灯提醒，同时展示在启动参数确认表；
  - **Stage-E Pareto 驱逐修复与 10 项审计加固**：候选池支配比较纳入 Stage-E 指标且保护 `graduation_ready` 永不被驱逐；修复 `DEEPEN` 状态恢复、WIP 误拦毕业、`focus_for_wave` 遮蔽、Stage-B 卡片与 `service_tier` 默认值等问题。
- **Pareto 保护、防饿死调度与多卡同波批量填槽（`v1.1.1` 新增）**：
  - **在研谱系上限（`M=3`）+ 老项目 WIP 过渡期**：限制并发 `INCUBATE`/`DEEPEN` 谱系数防“同时挖多坑烂尾”，超额老项目平滑过渡（只出不进）；
  - **老化 P0 抢占（`W_max=2`）**：获批方向连续等待 `>= 2` 波自动升格为 `starved_p0` 强制抢占，绝不因排队或耗时不匹配被饿死；
  - **Pareto 反早杀门禁**：主指标未崩且任一次指标/切片明确变好时阻止永久 `KILL`（带 `NaN/±Inf/bool` 安全校验与小切片噪声提示），优先进 `INCUBATE` 或候选池；
  - **有界候选方法池（Top-8 + Pareto 优先淘汰）**：保留池容量升至 `8`，溢出时优先淘汰被前沿严格支配的旧方案；每节点最多自动复审 `1` 次，前沿耗尽或命中 `reopen_trigger` 自动展开；
  - **新方向探索保底 + 多卡 `jobs.json` 并发打包**：4 卡以上自动保留 `2` 张探索专卡（2–3 卡留 `1` 张、单卡 `0` 张）且连续 `4` 波无新机制家族强制插入；同波多卡优先打包进同一 `jobs.json`（跨协议拆多 `run_id`）并按相近耗时配对（P0 除外）；
  - **启动前强制「启动参数确认表」**：`validate-mission` 与守护进程启动日志自动展示完整科研模式、算力预算、调度防饿死参数、看门狗与自提醒设定。
- **双通道跨领域文献与 GitHub 挖掘（`lit_search.py`）**：免费接入 arXiv / Semantic Scholar（429 自动降级 OpenAlex）/ OpenReview（支持审稿意见）/ GitHub（`gh` + 纯标准库 REST API 兜底），与 Codex 原生检索互补。
- **四档 0-Token 预打包 + 动态推理路由（`--profile`）**：
  - 🟢 `economy`（省钱档） / 🔵 `balanced`（均衡档） / 🟣 `research-max` / 🚀 `research-ultra`（科研旗舰档）；
  - 全档位已消除冗余 `analysis` 与独立 `design` 回合，合并 `explore + idea` 为单一 `strategy` 回合，引入 **0-Token Python 自动录入证据包 + 纯 Baseline 0-Token 快通 + 分级 `critic_light`**，单波冷启动次数压缩至 2–3 次（节省 50%–75% Token），且通宵无人值守默认标准 `service_tier`（省去 33%–50% 加速溢价），含会话级缓存的 `ultra -> max -> xhigh -> high -> medium -> low` 自动降级阶梯。
- **零 Token 自治看门狗与分级故障守卫**：双信号卡死检测（日志静默 + GPU 利用率 ≤ 2% 连续确认）、Silent NaN/Inf 熔断、排队自动续排退避、Codex 超时自动重试、评测文件 SHA256 与 GPU 配额事后硬熔断；自动修复严格限定于已验证的 Stage-A 普通工程故障（跨替换 `run_id` 仍按节点计次，默认上限 2 次），OOM、评测/数据泄漏风险、Stage-B 故障、数值发散与卡死均先做只读诊断并暂停等人审批。
- **零 Token 邮件自提醒 + 可选 Mac 桌面提醒**：控制节点内置纯标准库 SMTP 自提醒（`scripts/notify_email.py`，支持 QQ 邮箱 SSL 465 自动重试 3 次与 587 STARTTLS 回退），合盖休眠或外出时也能手机秒收需人工确认、异常中断、到达预算与正常收工汇总邮件；可选叠加 macOS 本地桌面弹窗守护（`scripts/attention_mac.py`）。
- **交互式探索树 & HITL 闭环工作台 + 底部候选方法池（`v1.1.0` 新增）**：零构建零外网依赖的纯 Python Web 工作台（`scripts/web_ui.py` + `ui/`），支持左→右 / 上→下探索树拖拽缩放、多节点方案与诊断切片横向对比、纵向训练曲线、底部全宽 **Reserve Pool（候选方法池）** 停靠栏一键 **「设为探索方向」** 提拔并写入 `.autoresearch/human_directives.json`，下一波 Critic / Strategy / Builder 自动最高优先级注入。
- **三层中文化 + 低成本旁路批量翻译（`v1.1.0` 新增）**：新波次源头直出简体中文（0 额外 Token）；历史英文项目支持工作台一键或命令行 `scripts/translate_zh.py` 调用 `gpt-6.3-astra (low)` 批量翻译并永久缓存至 `.autoresearch/zh_cache.json`（不改原始 `tree.json`），界面内置「中文 / 原文」0-Token 即时切换。
- **GitHub 策展同步（不污染 `main`）**：通过 NAS 临时 `git worktree` 自动把 `TREE.md`（Mermaid 方案树）、`PROTOCOL.md`、`EXPERIMENTS.md`、`DECISIONS.md` 同步到专用分支 `research/log`。

---

## 目录结构 / Repository Layout

```text
ccf-autoresearch/
├── SKILL.md                          # Skill 入口路由、启动参数确认门禁与硬不变量
├── policies/
│   ├── aggressive.yaml               # 激进模式预算与调度治理默认配置
│   └── conservative.yaml             # 保守模式与调度治理默认配置
├── references/
│   ├── mission-template.md           # 结构化任务书模板（含调度参数默认值）
│   ├── aggressive.md                 # 激进模式（Stage-E / INCUBATE / Stage-C）协议
│   ├── planning.md                   # L0/L1/L2 分级规划、反饿死与批打包规范
│   ├── attention.md                  # 零 Token 邮件自提醒与可选 Mac 桌面提醒规范
│   ├── exploration-ccfa.md           # 探索分层、协同机制对、缩放漏斗与保留池规范
│   ├── literature-crossdomain.md     # 跨领域类比检索、问题导向查新与灵感卡片规范
│   ├── analysis-cv-ml.md             # CV/多模态/ML 诊断切片、预顿悟与意外发现契约
│   └── gatekeeper-critic.md          # 独立 Area Chair 审稿人与 7/9 路裁决协议
├── scripts/
│   ├── nas_bridge.py                 # 零依赖 NAS 直挂 / SSH 透明读写桥
│   ├── research_policy.py            # 研究模式契约、调度治理分析器与启动参数确认表
│   ├── research_planner.py           # L0/L1/L2 分级规划器、防饿死路由与批卡片生成
│   ├── research_state.py             # 状态机、任务书校验、Pareto/WIP 门禁与 HITL 指令
│   ├── research_daemon.py            # 事件驱动 0-Token 守护进程、派发前恢复与看门狗
│   ├── reasoning_profiles.py         # 四档动态推理路由预设（省 Token 优化版 + HITL 触发）
│   ├── role_context.py               # Strategy/Builder 同角色有界会话复用与用量采集
│   ├── usage_report.py               # 逐波逐角色 Token 用量统计工具
│   ├── lit_search.py                 # arXiv / S2 / OpenAlex / OpenReview / GitHub 检索工具
│   ├── web_ui.py                     # 零依赖探索树可视化与 HITL Web 工作台后端
│   ├── translate_zh.py               # `low` 档低成本批量中文翻译 + SHA256 旁路缓存
│   ├── convex_logistic.py            # Stage-A 小规模凸逻辑回归二阶牛顿精修工具
│   ├── notify_email.py               # 零依赖 QQ 邮箱 / SMTP 自提醒（3 次重试 + 587 回退）
│   ├── check_attention.py            # 只读守护状态快照分类器（0 Token）
│   └── attention_mac.py              # 可选 macOS 本地 launchd 决策提醒守护
├── ui/
│   ├── index.html                    # 中文科研工作台主界面 + 底部候选方法池停靠栏
│   ├── styles.css                    # 浅色/深色主题样式（零外部 CDN）
│   └── app.js                        # 交互式 SVG 方案树、切片对比、HITL 控制与中/原切换
├── tests/
│   ├── test_decision_guards.py       # 故障守卫、邮件重试脱敏去重与提醒兼容性单测
│   ├── test_modes.py                 # 保守/激进模式边界、Stage-E/C 与孵化上限单测
│   ├── test_planning.py              # L0/L1/L2 规划路由、队列指纹与会话复用单测
│   ├── test_precision_repair.py      # 凸优化残差精修守卫单测
│   ├── test_predispatch.py           # 派发前无提交回执与同波恢复单测
│   ├── test_role_context.py          # 四档推理路由、焦点摘要与同角色上下文轮换单测
│   ├── test_scheduling_governance.py # WIP 上限/过渡期、P0 老化、Pareto 保护与确认表单测
│   ├── test_graduation_and_suites.py # 毕业晋升门禁、多表校验、Stage-E Pareto 驱逐与 Stage-B 路由单测
│   ├── test_token_efficiency_and_batch.py # CLI 速查表校验、原子批量回滚、L1/L2 记忆、L0 放行与 critic_light 路由单测
│   └── test_web_ui_hitl.py           # Web UI 鉴权、HITL 闭环与批量翻译缓存单测
└── examples/
    └── cluster.example.json          # GPU 集群与 NAS 配置示例（无隐私信息）
```

---

## 环境依赖 / Requirements

- **Python 3.7+**（全部脚本仅依赖 Python 标准库，无需 `pip install` 任何第三方包）
- **[Codex CLI](https://github.com/openai/codex)**（安装在 Linux 控制节点或本机）
- **`tmux`**（推荐在直挂 NAS 的 Linux 控制节点内持久化运行守护进程）
- **`remote-gpu-orchestrator`**（用于多机空闲 GPU 探测与调度；配置参考 `examples/cluster.example.json` 放到 `~/.config/remote-gpu-orchestrator/cluster.json`）

---

## 快速安装 / Installation

直接克隆到 Codex 的 Skills 目录（推荐安装在直挂 NAS 的 Linux GPU 控制节点上；如需从 macOS 远程编排，也可在 macOS 同步克隆一份）：

```bash
git clone https://github.com/Richen7418/ccf-autoresearch.git ~/.codex/skills/ccf-autoresearch
```

*(可选)* 如果你的集群有多个节点且想从 macOS 指定默认控制节点，可设置环境变量：

```bash
export CCF_AR_CONTROL_SERVER="gpu-ctrl"
```

*(可选)* 如果服务器直连外网文献 API 受限，可为 `lit_search.py` 设置代理环境变量：

```bash
export RGO_PROXY_URL="http://127.0.0.1:7890"
```

*(可选)* 如需开启**零 Token 邮件自提醒**（推荐在 Linux 控制节点配置，电脑合盖休眠也能手机秒收提醒），在控制节点创建仅自己可读的 `~/.config/ccf-autoresearch/email.env`（**绝对不要放进任何 Git 仓库**）：

```bash
mkdir -p ~/.config/ccf-autoresearch && chmod 700 ~/.config/ccf-autoresearch
cat > ~/.config/ccf-autoresearch/email.env <<'EOF'
CCF_AR_SMTP_HOST=smtp.qq.com
CCF_AR_SMTP_PORT=465
CCF_AR_SMTP_USER=your_qq@qq.com
CCF_AR_SMTP_PASS=your_16char_smtp_auth_code
CCF_AR_NOTIFY_TO=your_qq@qq.com
EOF
chmod 600 ~/.config/ccf-autoresearch/email.env

# 检查配置（不打印密钥）并发送一封自提醒测试邮件：
python3 ~/.codex/skills/ccf-autoresearch/scripts/notify_email.py --check
python3 ~/.codex/skills/ccf-autoresearch/scripts/notify_email.py --test
```

*(配置完成后 `research_daemon.py` 会自动启用邮件自提醒，默认覆盖 `needs_confirmation,unexpected_stop,finished,deadline` 四类事件；单次运行可用 `--no-email-notify` 关闭或 `--email-events` 过滤。QQ 邮箱需在网页版「设置 → 账号与安全」开启 IMAP/SMTP 服务并使用 16 位授权码而非登录密码。)*

---

## 端到端使用流程 / Quick Start

### Phase -1：起草并校验任务书（落盘前必做）

参考 `references/mission-template.md` 填写任务书（或在 Codex 对话里直接口述需求，由 Codex 帮你整理草稿）。先做纯离线文本体检：

```bash
python3 ~/.codex/skills/ccf-autoresearch/scripts/research_state.py validate-mission \
  --mission-file /path/to/draft_mission.md \
  --offline
```

确认无误后，执行 NAS 实机预检并原子落盘至 `<project_dir>/.autoresearch/mission.md`：

```bash
python3 ~/.codex/skills/ccf-autoresearch/scripts/research_state.py validate-mission \
  --mission-file /path/to/confirmed_mission.md \
  --project-dir /mnt/nas/projects/my_project \
  --write-to-nas
```

### Phase 0：初始化 NAS 项目契约

```bash
python3 ~/.codex/skills/ccf-autoresearch/scripts/research_state.py init \
  --project-dir /mnt/nas/projects/my_project \
  --repo-dir /mnt/nas/projects/my_project/repo \
  --title "My CCF-A Research Topic" \
  --venue "CVPR" \
  --primary-metric "val_acc" \
  --direction "maximize" \
  --stage-a-min-gain 0.005 \
  --eval-files "eval.py,data/splits.json" \
  --github-repo "owner/my-project"
```

### Phase 1：在控制节点的 `tmux` 中启动 0-Token 自主科研循环

启动前必须显式指定 **最大用卡数（`--max-gpus`）**、**时长/波次预算（`--max-hours` / `--max-waves`）**、**目标 GitHub 仓库（若开 `--sync-github`）** 以及 **推理档位（`--profile`）**：

```bash
tmux new -s autoresearch
python3 ~/.codex/skills/ccf-autoresearch/scripts/research_daemon.py \
  --project-dir /mnt/nas/projects/my_project \
  --max-gpus 2 \
  --max-hours 12 \
  --github-repo "owner/my-project" \
  --model gpt-6.3-astra \
  --profile balanced \
  --poll-interval 180 \
  --sync-github
```

*(默认使用标准 `service_tier=""` 节省通宵挂机成本，交互调试需要加速时可加 `--service-tier priority`；查看三档精简路由配置：`python3 ~/.codex/skills/ccf-autoresearch/scripts/reasoning_profiles.py`；仅做一次模拟三审稿人 + AC 评审可加 `--final-review-only`。)*

### Phase 2（可选）：打开交互式方案树 & HITL 科研工作台

```bash
# 方式 1：在 macOS 本机直接打开（自动通过 SSH 批量读取远端 NAS，无需手动开隧道）
python3 ~/.codex/skills/ccf-autoresearch/scripts/web_ui.py --projects-root /mnt/nas/projects --open

# 方式 2：在直挂 NAS 的 Linux 控制节点运行（支持 --host 0.0.0.0 --token <口令> 局域网访问）
python3 ~/.codex/skills/ccf-autoresearch/scripts/web_ui.py --projects-root /mnt/nas/projects --host 127.0.0.1 --port 8765
```

- 点击顶部 **「🌐 翻译中文」** 或运行 `python3 scripts/translate_zh.py --project-dir /mnt/nas/projects/my_project` 可使用 `gpt-6.3-astra` (`low`) 将历史英文节点一次性翻译并永久缓存到 `.autoresearch/zh_cache.json`。

---

## 四档动态推理算力路由（省 Token 优化版） / Reasoning Compute Tiers

| 研究阶段 | 🟢 `economy` 省钱档 | 🔵 `balanced` 均衡档 | 🟣 `research-max` | 🚀 `research-ultra` |
|---|---|---|---|---|
| 战略探索 + 跨领域文献 + 核心 Idea + 理论推导 (`strategy`，单回合合并) | Medium | XHigh | **Max** | **Ultra** |
| 关键科学裁决 Critic (`critic`：Stage-B 晋级 / `KILL` / `PIVOT` / `REFRAME`) | High | XHigh | **Max** | **Ultra** |
| 轻量复核 Critic (`critic_light`：未收敛续跑 / 全崩溃 / 基线兜底) | Medium | High | High | **Max** |
| 核心算法实现 & 实验设计 (`core`，合并无额外 design 回合) | Medium | High | High | **Max** |
| 常规代码编写 / 续跑 / 配置 Wiring (`routine`) | Low | Medium | Medium | High |
| 首次工程 Debug / OOM / NaN 初修 (`debug`) | Low | Medium | Medium | High |
| 最终模拟多审稿人评审 (`final`，仅 `--final-review-only`) | High | XHigh | **Max** | **Ultra** |
| GPU 监控、指标聚合、证据打包、`verify-eval`、纯 Baseline 首跑快通 | **0 Token** | **0 Token** | **0 Token** | **0 Token** |

---

## 更新日志 / Changelog

### `v1.1.3`
- **更新原因**：在不削弱探索深度、毕业门禁、文献调研频率与审计严格度的前提下，消除高频自治循环中的重复读取文档、过度唤醒重型 Critic/L2、冗余碎片化 CLI 写入及会话键抖动等工程级 Token 浪费（同等高并发负载预计净省 **~35%–45% 保守 / ~45%–55% 典型** Token）。
- **0-Token 审计表、缓存速查表与任务书变更通知（`research_daemon.py`, `research_state.py`, `research_policy.py`）**：
  - 新增 `build_zero_token_audit_table()` 每波自动输出结构化 Markdown 指标对比表，配合经 `build_parser()` 自动校验的 `CLI_CHEAT_SHEET` 缓存前缀，常规回合不再反复 `cat SKILL.md` / `references/*.md` / `scripts/*.py`；
  - 新增 `last_mission_sha256` 任务书变更检测，仅在 `mission.md` 实际改动时发出 `[MISSION_CHARTER_UPDATED]` 单波重读提示；`build_mission_digest()` 扩展至 `max_chars=2400`。
- **L1/L2 分级记忆与无损关键指令保留（`research_state.py`）**：
  - 摘要内置 L1 方法家族索引（上限 15 个家族 + 溢出提示），新增只读 L2 查询子命令 `query`（`--nodes` / `--family` / `--keyword` / `--top-stage-e` / `--include-reviews` / `--max-chars` / `--format`）；
  - 当前波与 `starved_p0`、`stage_b_pending`、`graduation_ready` 节点的 Critic 指令 100% 原文保留，仅对已过期的旧波次折叠为 220 字符 + `reviews/*.md` 指针。
- **保守 `critic_light` 路由、`starved_p0` 精准 L0 放行与稳定会话复用（`reasoning_profiles.py`, `research_planner.py`, `role_context.py`）**：
  - `choose_critic_stage(..., spec=spec)` 仅将 `<2` 信号、负 `macro_bacc` 且无新前沿/毕业候选/意外发现/Stage-B 的常规筛查交由 `critic_light` 复核；
  - `starved_p0` 在已存在可执行 `critic_directive` 时保持 L0 直接执行（若指令含 `[NEW_IDEA]` 仍唤醒 L2；四项文献调研 L2 保证完全保留）；
  - `role_context.MAX_AGE` 设为 `28 * 60` 秒（配合既有命中率轮换守卫避免过期全量重算），`planner.contract_key(spec)` 纳入 `stage_b_suites`、`stage_c_blind_suites` 与 `scheduling` 以消除无效缓存失效。
- **两阶段原子批量状态写入 CLI（`research_state.py`）**：
  - 新增 `add-nodes-batch --file -` 与 `record-review-batch --file -`，共用单节点校验逻辑并采用内存深拷贝两阶段提交：任一项违背孵化上限、批内指纹去重或 Pre-Kill Fidelity 门禁时整批零副作用回滚（不残留任何 `reviews/*.md`）；
  - 批末单次执行 `enforce_reserve_capacity`（避免同批提拔节点被误踢），混合 `REFRAME` 批次保留全部同批评审并统一置位 `REFRAME_ALERT`。
- **同步文档与回归测试**：更新 `SKILL.md`、`references/planning.md`、`references/gatekeeper-critic.md`，新增 `tests/test_token_efficiency_and_batch.py`（6 项单测）。

### `v1.1.2`
- **更新原因**：解决长期自主科研中「已发现高潜力候选但永远停留在 Stage-A、迟迟不跑论文主表/消融表/跨基准表」的结构性缺口，并防止候选池驱逐逻辑误踢跨域前沿节点。
- **毕业晋升门禁（`graduation_policy`）**：
  - 新增 `evaluate_graduation_candidates()`，默认 `graduation_min_signals=2`、`graduation_require_nonnegative_primary=true`、`max_stage_b_per_lineage=1`、`max_stage_b_candidates=4`；
  - 成熟且保真通过的领先谱系自动上浮为 `graduation_ready`，强制唤醒完整 `critic` 作出 `DEEPEN --approve-stage-b` 或 `--reject-graduation-reason` 裁决；
  - `check-stage-b` 在 `aggressive` 模式下新增 `stage_e_graduation_evidence` 合规晋升通道；`Stage-B` 套件完成后若配置了 `stage_c_blind_suites`，由 Critic 触发 `REFRAME` 暂停并发邮件请示人工确认后再执行一次性盲测。
- **任务书「论文验收套件」红/黄灯体检（`stage_b_suites` / `stage_c_blind_suites`）**：
  - 支持在 YAML frontmatter 声明只读 `stage_b_suites`（主表/消融/跨基准，禁回喂调参）与 `stage_c_blind_suites`（一次性盲测确认表）；
  - `validate-mission` 新增重叠/重复/本地路径/项目外路径与正文一刀切禁令矛盾（红灯），及漏配验收表或缺少盲测计划提醒（黄灯），并在 `spec.json` 持久化、在「启动参数确认表」中完整展示。
- **10 项全量审计修复**：
  - 修复 `_is_strictly_dominated()` 忽略 Stage-E 指标误驱逐跨域冠军的问题，且 `graduation_ready` 节点永不被驱逐；
  - 修复 `se_pareto` 前沿计算未排除被拒/剪枝节点、WIP 上限 `M` 误拦 `DEEPEN` 毕业、晋升 `parked`/`revisiting`/`evicted_from_reserve` 不恢复 `status`、`focus_for_wave` 遮蔽关键候选、`research_planner.py` 不支持 Stage `"B"` 卡片、`choose_critic_stage` 降级毕业评审、`validate_mission_text` 默认 `service_tier` 误设为 `priority`、`--final-review-only` 漏传 `max_gpus` 与 `advisory_prompt` 花括号/文案冲突；新增 `tests/test_graduation_and_suites.py` 单测套件。

### `v1.1.1`
- **双研究模式与分级规划治理（`policies/`, `scripts/research_policy.py`, `scripts/research_planner.py`, `scripts/role_context.py`, `scripts/usage_report.py`）**：
  - 正式支持 `conservative`（保守逐级晋升）与 `aggressive`（含 `Stage-E` 低成本开发域快筛、`EXPLORE`/`INCUBATE` 与一次性 `Stage-C` 独立确认域）；新增 L0/L1/L2 分级规划路由、`--role-context` 同角色有界会话复用与 `usage_report.py` 用量统计，推理档位扩展为 `economy / balanced / research-max / research-ultra`。
- **防饿死调度、WIP 上限与 Pareto 反早杀门禁**：
  - 新增在研攻坚谱系上限（`max_active_focus=3`）+ 老项目超额平滑 **WIP 过渡期**（只出不进不强拆）、获批节点等待老化 P0 抢占（`max_wait_waves=2`）；
  - 新增 `record-review` **Pareto 保护门禁**（主指标未崩且任一次指标/切片明确改善时拦截永久 `KILL`，带 `NaN/±Inf/bool` 数值校验与小切片方差/噪声覆盖提示 `--pareto-override-reason`）；
  - 候选方法池容量由 `5` 升至 `8`，溢出时优先淘汰严格被前沿支配的节点；
  - 多卡默认保留探索专卡（`explore_gpu_reserve=auto`，4+ 卡留 2 卡、2–3 卡留 1 卡）+ `new_family_cadence=4` 波保底，支持同波 `jobs.json` 原子批量填槽（P0 绝不因耗时不匹配延后）。
- **强制启动参数确认表（`SKILL.md`, `validate-mission`, `research_daemon.py`）**：
  - 任务书校验与守护进程启动日志均自动输出完整「启动参数确认表」（科研模式、数据域边界、算力预算、调度参数、看门狗与自提醒），并新增 `tests/test_{modes,planning,role_context,scheduling_governance}.py` 回归套件。

### `v1.1.0`
- **交互式方案树与 HITL 闭环科研工作台（`scripts/web_ui.py`, `ui/`）**：
  - 零外部依赖的 `ThreadingHTTPServer` 后端 + 浅色/深色静态前端，支持单项目与多项目根路径（`--projects-root`）切换、macOS SSH 单次批量读取与 `--token` 口令鉴权；
  - 交互式 SVG 方案树（左→右 / 上→下切换、拖拽缩放、筛选搜索、`Stage-A → Stage-B` 与回炉连线）、多维切片对比表与柱状图、纵向 `run_history` 曲线、`reviews/*.md` 与灵感卡阅读；
  - 页面最底部全宽 **候选方法池（Reserve Pool）** 停靠栏，支持一键 **「设为探索方向」** 提拔并写入 `.autoresearch/human_directives.json`，下一波 Critic / Strategy / Builder 自动最高优先级注入。
- **三层中文化与 `low` 档永久旁路缓存（`scripts/translate_zh.py`）**：
  - 新波次提示词直出简体中文；工作台静态词典中文化与「中文 / 原文」0-Token 即时切换；历史英文节点一键 `gpt-6.3-astra (low)` 批量翻译并缓存到 `.autoresearch/zh_cache.json`。
- **同波派发前恢复与邮件重试加固（`scripts/research_daemon.py`, `scripts/notify_email.py`, `scripts/convex_logistic.py`）**：
  - 新增 `CCF_NO_DISPATCH` 结构化无派发回执与同波有限次修复/备选切换；
  - QQ/SMTP 自提醒升级为 3 次自动重试（`3s` / `10s` 退避）+ `465 → 587 STARTTLS` 端口自动回退；新增 `test_predispatch.py`、`test_precision_repair.py` 与 `test_web_ui_hitl.py` 单测套件。

### `v1.0.1`
- **零 Token 邮件自提醒 (`scripts/notify_email.py`)**：新增零第三方依赖的 SMTP/QQ 邮箱自提醒（支持 SSL 465 / STARTTLS 587），接入 `research_daemon.py` 全部暂停、安全拦截、`REFRAME` 发现、异常中断、到达预算与正常收工出口，带 `event_id` 去重、密码脱敏与 `--check` / `--test` / `--watch` 模式。
- **可选 macOS 决策提醒 (`scripts/check_attention.py`, `scripts/attention_mac.py`, `references/attention.md`)**：支持零 Token 只读 SSH 状态检查与本地桌面弹窗补充，且与邮件日志完全隔离互不干扰。
- **分级 Stage-A 故障修复守卫**：收紧自动修复白名单，自动区分普通工程故障与 OOM/评测泄漏/Stage-B/卡死/发散等高风险故障，并跨替换 `run_id` 按节点累计修复上限；新增单元测试 `tests/test_decision_guards.py`。

---

## License

MIT License — see [LICENSE](LICENSE).
