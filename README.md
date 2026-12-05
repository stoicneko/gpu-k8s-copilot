# gpu-k8s-copilot

[![CI](https://github.com/stoicneko/gpu-k8s-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/stoicneko/gpu-k8s-copilot/actions/workflows/ci.yml)

面向多机 GPU 集群与 Kubernetes 的轻量化监控运维工具：通过非 root SSH 并发采集多卡实时利用率、显存与进程属主，使用 SQLite 完成精确到秒的 **Per-User GPU-Hours 账单统计** 与 **连续窗口空闲/僵尸卡识别**，并内置受 **三层安全护栏（GuardEngine）** 保护的 Kubernetes AI Copilot。

## 核心架构

```mermaid
flowchart LR
    SSH["SSH Nodes / MockSSHRunner"] --> Collector["gpu_monitor.collector (ThreadPool)"]
    Collector --> SQLite["MetricsStore (SQLite WAL)"]
    SQLite --> Ledger["CLI: gpu ledger / gpu idle"]
    K8s["K8s API / MockK8sBackend"] --> Registry["ToolRegistry (6 Read + 3 Mutating)"]
    SQLite --> Registry
    LLM["OpenAI-Compatible LLM"] <--> Copilot["OpsCopilot (Function Calling)"]
    Copilot --> Guard["GuardEngine: Policy -> Dry-Run -> Human Confirm"]
    Guard --> Registry
    Guard --> Audit["audit.jsonl"]
```

## 快速开始（零外部依赖离线演示）

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

执行完整离线验证流程：

```bash
# 1. 连续采样 3 轮模拟多机多卡 GPU 状态（RTX 4090 + A100）并写入 SQLite
gpu-ops gpu poll --mock --rounds 3 --db data/gpu_metrics.db

# 2. 查看按用户统计的 GPU-Hours 账单（支持 table / markdown / json）
gpu-ops gpu ledger --db data/gpu_metrics.db --hours 24 --format markdown

# 3. 识别连续空闲卡与僵尸占卡（如占卡 18GiB 显存但算力 <= 1%）
gpu-ops gpu idle --db data/gpu_metrics.db --max-util 5 --min-samples 3

# 4. 模拟 Kubernetes 集群健康与异常 Pod 诊断
gpu-ops k8s check --mock

# 5. 离线演示三层写入安全护栏（策略拦截 / Dry-Run / 人工确认）
gpu-ops guard demo --mock

# 6. 离线多轮 AI Copilot 诊断与拦截演示（无需 OPENAI_API_KEY）
gpu-ops chat --mock --scripted-demo
```

## 真实环境配置

### 1. SSH 节点清单与 AutoDL 示例

复制 [configs/hosts.example.yaml](configs/hosts.example.yaml) 并修改为真实节点（支持自定义非 22 端口与私钥，兼容 AutoDL SSH 连接串）：

```yaml
hosts:
  - name: autodl-4090-01
    host: connect.bjb1.seetacloud.com
    port: 32512
    username: root
    key_path: ~/.ssh/autodl_ed25519
    timeout_sec: 10
```

若使用密码环境变量，可在配置中指定 `password_env: GPU_NODE_02_SSH_PASSWORD` 并导出对应环境变量。

SSH 主机密钥按 `~/.ssh/known_hosts` 校验，**未知主机默认拒绝连接**（防中间人冒充 GPU 节点骗取密码）。首次接入新节点时，先用 `ssh -p <port> user@host` 手动核对指纹，或显式加 `--trust-new-hosts`：未知主机的公钥会追加写入 `known_hosts`（与 OpenSSH `StrictHostKeyChecking=accept-new` 一致），已记录主机的密钥一旦变化仍会拒绝。

```bash
gpu-ops gpu poll --config configs/hosts.yaml --trust-new-hosts   # 仅首次接入
gpu-ops gpu poll --config configs/hosts.yaml                     # 之后的常规采集
```

### 2. LLM 与 Kubernetes 环境变量

复制 `.env.example` 为 `.env`：

```dotenv
OPENAI_API_KEY=sk-your-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
KUBECONFIG=
GPU_OPS_READ_ONLY=false
```

启动交互式 Copilot（需有效 `OPENAI_API_KEY` 与可达的 `KUBECONFIG` 或 `--mock`）：

```bash
gpu-ops chat --mock
# 或连接真实集群（建议先加 --read-only 只读排查）
gpu-ops chat --read-only
```

### 3. 按 Kubernetes Pod / Namespace 计费

容器里的 GPU 进程在宿主机上往往属于 root 或容器内 UID，按 Linux 用户计费会失真。采集时会顺带通过同一条 SSH 连接读取 GPU 进程的 `/proc/<pid>/cgroup`（普通用户可读，节点上**不需要安装任何组件**），从 kubelet 的 cgroup 命名中解析出 Pod UID（同时兼容 cgroupfs 与 systemd 两种驱动）；加 `--resolve-pods` 时再用 K8s API 把 UID 解析成 `namespace/pod` 并**在采集时落库**，因为训练 Pod 结束后就查不到了。

```bash
gpu-ops gpu poll --config configs/hosts.yaml --resolve-pods     # 需要 KUBECONFIG，权限只要 list pods
gpu-ops gpu ledger --by namespace                                # 或 --by pod / --by user
```

不在 Kubernetes 里的进程（裸机、纯 Docker）记为 `host:<用户>`；采集时没解析到名称的 Pod 记为 `pod-uid:<uid>`。离线演示：`gpu-ops gpu poll --mock --resolve-pods` 中 alice 的任务属于 `ml-team/llama-finetune-0`，bob 是裸机进程。CI 的 kind 任务会在真实 kubelet 节点上校验 cgroup 解析出的 UID 与 API 返回的 Pod UID 一致。AI 助手的 `get_gpu_ledger` 工具同样支持 `group_by`。

### 4. 最小权限 RBAC 与提示词注入防护

GuardEngine 是应用层的纵深防御，真正的权限边界是 kubeconfig。[deploy/rbac.yaml](deploy/rbac.yaml) 提供专用 ServiceAccount：集群级只读（pods / pods/log / events / nodes），写权限（deployment get/patch、deployments/scale patch、pod delete）只按命名空间授予，示例只开放 `default`。

```bash
kubectl apply -f deploy/rbac.yaml
kubectl auth can-i --list --as=system:serviceaccount:gpu-ops:gpu-ops-copilot -n default
kubectl create token gpu-ops-copilot -n gpu-ops --duration=8h   # 写入专用 kubeconfig 后供 gpu-ops 使用
```

Pod 日志、Events 等工具返回内容会被标记为不可信数据（tool 消息附带 `notice` 字段），系统提示词要求模型不执行其中出现的指令；写操作仍需经过策略、dry-run 与人工确认三道门。

工具结果发往大模型 API 之前会先脱敏：`password=` / `token:` / `api_key` 一类键值、`Bearer` 令牌、URL 中的密码、私钥块、AWS AK 与 `sk-` 格式密钥都会替换为 `[REDACTED]`（本地 trace 与审计日志不受影响）。如需数据不出内网，把 `OPENAI_BASE_URL` 指向本地或私有化部署的 OpenAI 兼容模型即可。

## CLI 命令速览

| 命令 | 说明 | 关键参数 |
| --- | --- | --- |
| `gpu-ops gpu poll` | 并发采集多机 `nvidia-smi`、`ps` 属主与进程 cgroup（Pod UID） | `--config`, `--db`, `--mock`, `--rounds`, `--interval`, `--trust-new-hosts`, `--resolve-pods` |
| `gpu-ops gpu ledger` | 统计用户 GPU-Hours 与峰值显存（多人共卡按各自进程显存占比分摊，显存未知时平分） | `--db`, `--hours`, `--by user\|namespace\|pod`, `--format table\|markdown\|json` |
| `gpu-ops gpu idle` | 识别 `zombie_allocation` 与 `unallocated_idle` | `--db`, `--max-util`, `--min-samples`, `--format table\|json` |
| `gpu-ops gpu prune` | 按保留天数删除旧样本（进程样本级联删除） | `--db`, `--keep-days`（默认 30） |
| `gpu-ops gpu health` | 采集心跳：任一主机最新样本超时或从未采到即退出码 2，可直接接 cron 告警 | `--db`, `--config`, `--max-age-sec`（默认 900） |
| `gpu-ops k8s check` | 检查节点 GPU 容量与异常 Pod | `--namespace`, `--mock`, `--format table\|json` |
| `gpu-ops guard demo` | 离线演示三层写入安全护栏 | `--mock`, `--read-only` |
| `gpu-ops chat` | 启动交互式或脚本演示 Copilot | `--mock`, `--read-only`, `--db`, `--scripted-demo` |

## 真机实测结果（脱敏）

### AutoDL 双卡 RTX 3080 Ti：非 root 账号 SSH 采集

以非 root 用户 `alice` 采集 3 轮（间隔 4s），GPU 1 被识别为“占显存但不计算”的僵尸卡：

```text
$ gpu-ops gpu poll
| Host             | GPU | Model                      | Util%  | Memory (MiB) | Temp(C) | Owners      |
| autodl-3080ti-2x | 0   | NVIDIA GeForce RTX 3080 Ti | 100.0% | 547/12288    | 71      | alice(1747) |
| autodl-3080ti-2x | 1   | NVIDIA GeForce RTX 3080 Ti | 0.0%   | 4397/12288   | 29      | bob(1751)   |

$ gpu-ops gpu idle --max-util 5 --min-samples 3 --format json
[{"host_name": "autodl-3080ti-2x", "gpu_index": 1, "consecutive_idle_samples": 3,
  "avg_util_pct": 0.0, "mem_used_mb": 4397.0, "category": "zombie_allocation", "owners": ["bob"]}]
```

### AutoDL 回归（2026-12-05）：cgroup 读取与非 K8s 进程兜底

在加入按 Pod 计费、主机密钥校验之后（提交 `1bc5dac`），用同一台双卡实例做了一次回归。这次 SSH 用的是 root 账号、密钥认证；主机密钥来自用户首次手动 `ssh` 时已确认的 `known_hosts` 条目，没有加 `--trust-new-hosts`，即走默认的拒绝未知主机路径。GPU 0 上用一个 PyTorch 脚本占住约 2.3 GiB 显存、不做计算，GPU 1 空闲；实例本身就是容器，没有 kubelet。

```text
$ grep -H . /proc/2382/cgroup          # 实例上的真实值：不属于任何 K8s Pod
/proc/2382/cgroup:0::/

$ gpu-ops gpu poll --config hosts.yaml   # 两轮，间隔约 20 秒
| GPU | Model                      | Util% | Memory (MiB) | Owners     |
| 0   | NVIDIA GeForce RTX 3080 Ti | 0.0%  | 2349/12288   | root(2382) |
| 1   | NVIDIA GeForce RTX 3080 Ti | 0.0%  | 3/12288      | -          |

$ gpu-ops gpu ledger --by pod --format markdown
| Pod       | GPU-Hours | Active Samples | Avg Util% | Peak Mem (MiB) |
| host:root | 0.0144    | 2              | 0.0%      | 2340           |
```

- 新增的 cgroup 读取在真实主机上运行无误；非 K8s 进程正确记为 `host:root`，没有被误判到某个 Pod 上（`--by user` 结果同为 `root`，0.0144 GPU-Hours）。
- 回归中发现一个 bug：没有 kubeconfig 时 `gpu poll --resolve-pods` 直接崩溃。已在 `3edde12` 修复（改为警告并继续采集）并补了回归测试；修复后没有再到实例上复测。
- 真实 Pod 归属本身没有在 GPU 节点上验证，靠的是 CI 中 kind 节点上的 cgroup → Pod UID 校验。

### 双节点 kind 集群：RealK8sBackend + 写操作风控

- 真实集群上查询异常 Pod 正常返回；对 `kube-system` 的写操作在 Gate 1（受保护命名空间策略）被拦截。
- `scale_deployment` 经 `dry_run="All"` 预检后在人工确认处拒绝，线上副本数保持不变。

### DeepSeek `deepseek-chat` Function Calling 联调

> K8s 侧为 `MockK8sBackend` 场景数据，验证的是 LLM → 工具注册表 → `GuardEngine` 的真实调用链路。

- 跨层只读排障：3 轮共 9 次只读工具调用（`list_abnormal_pods`、`get_gpu_ledger`、`list_idle_gpus`、`get_pod_events`、`get_pod_logs` 等），模型把僵尸占卡与 `Pending (Insufficient nvidia.com/gpu)` 的作业关联起来。
- 写操作拦截：`scale_deployment default/trainer-api 2 -> 3` 预检通过后 `rejected_by_user`；`restart_deployment kube-system/coredns` 被策略直接 `blocked_policy`；两条决策均写入 JSONL 审计日志，模型没有把被拦截的操作说成已执行。

## 工程验证

详细验证步骤见 [docs/verification-guide.md](docs/verification-guide.md)。运行单元测试：

```bash
pytest -v
```

CI 另有 `kind-integration` 任务：用 kind 起集群，应用 [deploy/rbac.yaml](deploy/rbac.yaml) 与 [tests/integration/fixtures.yaml](tests/integration/fixtures.yaml)，再以最小权限 ServiceAccount 的身份运行 [tests/integration](tests/integration)，覆盖 RealK8sBackend 的只读工具、dry-run 不落地、真实扩缩容，以及授权命名空间之外的写操作被 RBAC 以 403 拒绝。本地默认跳过（需 `GPU_OPS_K8S_INTEGRATION=1` 与可用集群）。
