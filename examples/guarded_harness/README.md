# Guarded Harness 作业验收

演示使用 Ollama 的真实模型修复一个合成 Python 仓库。初始的加法函数错误地执行减法。模型读取源码，提出改动，等待审批，再用 pytest 验证当前版本。三个 CLI 命令各自启动一个 Python 进程，共用同一份磁盘检查点。

## 复现

在仓库根目录运行以下命令。先让本机 Ollama 提供指定的模型。

```bash
python -m pip install -e '.[openai]' pytest PyYAML
ollama pull qwen3:4b
result_dir="$(mktemp -d)/harness-demo"
python examples/guarded_harness/run_demo.py "$result_dir" start
python examples/guarded_harness/run_demo.py "$result_dir" approve
python examples/guarded_harness/run_demo.py "$result_dir" resume
```

`start` 会创建合成仓库并记录修复前的 pytest 结果。运行进入 `WAITING_APPROVAL` 后，可以查看输出中的目标文件和拟写入内容。`approve` 只批准这次演示预期的加法改动。`resume` 恢复原任务，让模型运行测试并提出完成请求。

`timeline.jsonl` 记录各阶段的进程号与结果。`state/<run_id>/` 保存检查点和审计日志。`repair.diff` 保存修复前后的文件差异。

## 留档

- [运行记录](records/timeline.jsonl)记录修复前测试失败、等待审批、写入和恢复后测试通过。起跑、审批、恢复的进程号各不相同。
- [审计日志](records/audit.jsonl)和[检查点](records/checkpoint.json)可通过 `run_id` 对照。留档的检查点省略模型过程文本，保留工具调用、测试输出和最终状态。
- [实际代码差异](records/repair.diff)显示加法函数的修复。
- [pytest 实跑结果](records/pytest-results.txt)记录全仓测试的 MLX 中止，以及排除两个 MLX 用例后的上游对照。同环境下新增的 36 项 Harness 测试全部通过，14 项失败均在上游基线复现。
