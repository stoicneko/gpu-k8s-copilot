# 验证指南（Verification Guide）

本文档说明如何在 **离线 Mock 环境**、**本地 Kubernetes（Docker Desktop / kind / kubeadm）** 以及 **真实 GPU SSH 节点（含 AutoDL）** 上验证 `gpu-k8s-copilot` 的全部功能。

## 1. 单元测试验证

```bash
pytest -v
```

测试套件覆盖：
- `tests/test_gpu_monitor.py`：`nvidia-smi` 与 `ps` 解析（含 `[N/A]` 与异常行容错）、并发轮询单点失败隔离、SQLite 跨度封顶 GPU-Hours 核算、`zombie_allocation` vs `unallocated_idle` 检测。
- `tests/test_guard.py`：只读工具直通、`--read-only` 阻断、`kube-system` 命名空间保护、`max_replicas` 上限拦截、Dry-Run 失败中止、人工确认拒绝与放行、`audit.jsonl` 审计日志落盘。
- `tests/test_agent_and_cli.py`：多轮 Function Calling 闭环与 Click CLI 全命令冒烟测试。

## 2. 离线端到端 CLI 冒烟验证

```bash
gpu-ops gpu poll --mock --rounds 3 --db data/verify.db
gpu-ops gpu ledger --db data/verify.db --hours 24 --format table
gpu-ops gpu idle --db data/verify.db --max-util 5 --min-samples 3 --format table
gpu-ops k8s check --mock --format table
gpu-ops guard demo --mock
gpu-ops chat --mock --scripted-demo
```

预期结果：
- `gpu ledger` 中 `alice`（92% 利用率）与 `bob`（1% 利用率占卡）均计入 GPU-Hours。
- `gpu idle` 中 `gpu-node-02` 的 GPU 0 标记为 `zombie_allocation`（`owners=bob`、`mem_used_mb=18240`），其余空闲卡标记为 `unallocated_idle`。
- `guard demo` 展示 `kube-system` 与超上限扩容被 `blocked_policy` 拦截，合法变更先通过 Dry-Run 预览，拒绝时不修改集群状态，确认后状态更新并写入审计日志。

## 3. 本地 Kubernetes（Docker Desktop / kubeadm）验证

1. 确认 `kubectl get nodes` 正常返回，且 `KUBECONFIG` 已指向目标集群配置（默认 `~/.kube/config`）。
2. 执行只读健康检查：

   ```bash
   gpu-ops k8s check
   ```

3. 建议在只读模式下验证真实集群 AI 诊断（先配置 `.env` 中的 `OPENAI_API_KEY`）：

   ```bash
   gpu-ops chat --read-only
   ```

4. 若需验证真实 Server-Side Dry-Run 护栏，可去掉 `--read-only`，在测试命名空间（如 `default`）对非关键 Deployment 请求扩缩容，确认 Copilot 展示 `Dry-Run` 预览并在输入 `n` 后未产生真实变更。

## 4. 真实 GPU 主机 / AutoDL SSH 验证

1. 在 `configs/hosts.yaml` 中填入实际主机、端口、用户名与私钥路径（AutoDL 通常为非 22 端口与 `root` 用户）。
2. 先确保本机 `ssh -i <key_path> -p <port> <user>@<host> nvidia-smi` 可免密返回结果。
3. 执行真实轮询采集与账单查询：

   ```bash
   gpu-ops gpu poll --config configs/hosts.yaml --db data/prod_metrics.db
   gpu-ops gpu ledger --db data/prod_metrics.db --hours 24 --format markdown
   ```
