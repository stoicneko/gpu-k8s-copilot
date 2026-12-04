# gpu-k8s-copilot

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

## CLI 命令速览

| 命令 | 说明 | 关键参数 |
| --- | --- | --- |
| `gpu-ops gpu poll` | 并发采集多机 `nvidia-smi` 与 `ps` 属主 | `--config`, `--db`, `--mock`, `--rounds`, `--interval` |
| `gpu-ops gpu ledger` | 统计用户 GPU-Hours 与峰值显存 | `--db`, `--hours`, `--format table\|markdown\|json` |
| `gpu-ops gpu idle` | 识别 `zombie_allocation` 与 `unallocated_idle` | `--db`, `--max-util`, `--min-samples`, `--format table\|json` |
| `gpu-ops k8s check` | 检查节点 GPU 容量与异常 Pod | `--namespace`, `--mock`, `--format table\|json` |
| `gpu-ops guard demo` | 离线演示三层写入安全护栏 | `--mock`, `--read-only` |
| `gpu-ops chat` | 启动交互式或脚本演示 Copilot | `--mock`, `--read-only`, `--db`, `--scripted-demo` |

## 工程验证

详细验证步骤见 [docs/verification-guide.md](docs/verification-guide.md)。运行单元测试：

```bash
pytest -v
```
