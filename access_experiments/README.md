# Access 首批对照：离线操作

本目录仅用于首批 **unit_zero × seed 42、123、3407**。不重复原来的 12 格因子实验，不启动后续 CNN 或上游 RadioUNet 实验；不下载、安装、投稿或上传任何内容。

## 最少操作

在资源管理器打开本目录，直接双击，无须手动输入 conda 命令：

| 文件 | 用途 |
| --- | --- |
| `00_smoke_only.cmd` | 只做烟测，成功后停止，供首次检查环境和输入 |
| `01_start_or_resume.cmd` | 自动烟测，成功后依次训练三个种子；已有进度则续跑；全部完成后汇总及按种子比较 |
| `02_pause_after_epoch.cmd` | 向正在运行的训练请求安全暂停 |
| `03_status.cmd` | 查看启动器是否仍在运行、暂停请求、每个种子的进度 |

**第一次建议先双击 00，确认出现 `SMOKE PASSED`，再双击 01。** 01 每次开始未完成训练前会重新做一次快速烟测，属正常现象。烟测失败不会继续正式训练。

启动器会自动激活本机已有的 `radio_env`。正式训练使用 CUDA，因此开始前先结束占用同一显卡的其他任务；确保磁盘有足够空间（建议至少预留 2 GB），插电，并避免系统休眠。不会自动修改系统电源设置。

## 暂停：先等退出，再运行别的任务

1. 保持训练窗口打开，另外双击 `02_pause_after_epoch.cmd`。
2. 暂停窗口出现 `PAUSE REQUESTED` 只代表请求已发出，**此时训练还可能正在占用显卡**。
3. 等待原训练窗口显示 `PAUSED after saved epoch ...` 和 `PAUSED SAFELY`。当前轮会先完成训练、验证，并写完 `last.pt`、必要的 `best.pt` 和 `history.csv`，然后训练进程退出释放资源。
4. 如果已经进入最终验证/测试，会先完成这些评估；不会为响应暂停丢弃已经计算的测试结果。等待时间取决于当前阶段，不保证立即停止。
5. 训练窗口最后出现 `Press any key to continue` 是批处理文件的结束提示；此时 Python 已退出，可以关窗口、运行其他任务或关机。

**暂停期间不要直接关闭训练窗口、反复按 Ctrl+C 或删除任何结果文件。** 安全暂停不丢当前已保存轮次；不支持保存“半个 epoch”的中间 batch。若在第一轮前就请求暂停，可能还没有检查点，属于正常情况。

## 继续：仍然双击 01

其他任务结束后，双击 `01_start_or_resume.cmd`。它会清除上一次的暂停请求，重新烟测，然后使用 **last.pt（最新轮）** 恢复模型、优化器、调度器及随机状态。

- 已完整完成的种子自动跳过，不从 seed 42 重跑。
- 例如保存了 epoch 33，会显示 `Resuming at epoch 34 ...`。
- 如果 epoch 50 已保存，但最终测试没做完，会补做验证/测试，而不是重新训练 50 轮。
- 关机或重启以后也用同一个入口。不需要保持 conda 窗口或电脑开着。
- 如误点启动第二份，第二个启动器会提示已有任务并退出。此保护仅覆盖本目录入口，不能阻止手动启动其他训练脚本。

紧急情况下可以在训练窗口按 **一次 Ctrl+C**。这不是安全暂停：最新完整检查点仍可续跑，未保存的当前轮要重做，正在进行的最终评估也可能要重做。等待 Python 进程确实退出再启动其他显卡任务；不要在 checkpoint 写盘时强制断电。优先使用 02。

## 固定设置与结果

首批设置为 legacy 地图划分、三通道同一混合骨干（第三通道全零）、纯 MSE、Adam 固定学习率 `1e-4`、无 weight decay、50 epoch、FP32、batch 15、验证/测试 batch 16。仅去掉显式距离输入，不改建筑和 Tx 的单位缩放；不代表纯 CNN 或去注意力模型。

2026-10-27 性能实测后的当前配置：**训练 workers=4，验证/测试 workers=2，prefetch_factor=1**。各池跨轮保留，每个worker预取1个batch。训练期间训练/验证两组可能共驻留6个worker，最终测试前会先关闭训练和验证池，不会三组同时保留。已实际验证4个训练worker驻留时再用2个验证worker完成8000张验证，但不代表在其他大型任务同时运行时保证内存足够；有其他任务仍先用02暂停。

完整验证实测由108.805秒降为52.330秒，预测字节哈希及全部指标完全相同。训练计算短测仍约4.57it/s，没有通过AMP、改batch或模型修改来追求表面速度；未采纳收益不明显的CPU线程数/日志改动。详细证据和估时边界见 [性能记录](PERFORMANCE_2026-10-27.md)。参数含义参见 [PyTorch DataLoader 官方文档](https://docs.pytorch.org/docs/stable/data.html)。

三个 seed、数据样本、地图划分、模型、损失及优化参数不变；但 worker 和 persistent iterator 会影响随机生成器消耗，中断后还会重新创建迭代器，因此**同 seed 不等于与旧 workers=0 实验逐batch顺序相同，也不保证逐位复现**。配对汇总仅按seed配对，未证明所有随机轨迹完全匹配；不要把极小差异直接解释为严格匹配随机轨迹下的单因素效应。后续论文方法须如实记录这一实现差异。

结果写入 `access_experiments/results/phase1_zero_distance/factorial/unit_zero/seed_*/`。每个完整种子应含 `manifest.json`、`history.csv`（50轮）、`last.pt`、`best.pt`、`metrics.json`（complete）和 `test_per_sample.csv`（7920条）。

全部完成后自动写入 `access_experiments/summary/phase1_zero_distance/`：

- `runs.csv`、`summary.csv`、`summary.json`：三个新增种子的汇总。
- `paired_distance_comparison.csv`、`.json`：只读原 `paper_experiments/results` 下的 `unit_buggy`、`unit_correct`，按相同 seed 比较 RMSE 和 MAE。
- `correct_minus_zero` 为“正确距离 − 零距离”；`zero_minus_buggy` 为“零距离 − 错误距离”，负数表示误差下降。
- 区间为三个 seed 的配对 t 区间，未做多重比较校正，不是地图层面的置信区间，也不能用来证明注意力模块的因果效果。

控制文件在 `access_experiments/control/phase1_zero_distance/`，包括冻结配置与源码哈希 `protocol.json`、`smoke.log`、最近子进程命令及退出码。不要手改或删除冻结文件绕过检查。`active.lock` 留在目录不表示任务还在运行；锁由操作系统管理，进程退出后自动释放。

检查点和旧结果不删除、不覆盖到其他实验目录。不要改 epochs、batch、seed、数据路径或源代码后冒充同一次续跑；入口检测到协议/源码变化会停止，届时先检查原因。不要使用旧 `run_offline.ps1 -Stage factorial` 启动本次对照。

## 烟测与状态的边界

烟测实际读取一个训练样本，在 GPU 上前向一次，检查输入/输出形状、数值有限性、单位缩放和零距离通道。正常应看到输入 `(1, 3, 256, 256)`、输出 `(1, 1, 256, 256)`、参数量 `9048001`、distance 的 min/max/std 均为 0。**烟测仍使用 workers=0；不是训练验证或4-worker加载验证，不含反向传播，也不能保证 batch 15 整轮显存或内存一定够用。** 正式 batch 不因烟测自动缩小。

`03_status.cmd` 读取轻量 JSON/CSV，不加载检查点、不使用 GPU。进度显示以 history 为辅助，实际恢复以 `last.pt` 为准；程序中断在写入不同文件之间时，两者可能暂时不同。三个种子都出现 `complete` 且主窗口显示 `ALL 3 SEEDS COMPLETE`，才表示训练和本次汇总都完成。

## 命令行备用

只在双击入口失败时使用。在项目根目录的 Anaconda Prompt 中：

```bat
conda activate radio_env
python access_experiments/offline_control.py smoke
python access_experiments/offline_control.py run
```

暂停、状态、只汇总分别是下列独立命令；暂停命令要在**另一个**已激活环境的窗口执行，不是在正在训练的窗口输入：

```bat
python access_experiments/offline_control.py pause
python access_experiments/offline_control.py status
python access_experiments/offline_control.py aggregate
```

无需运行训练的协议检查：`python access_experiments/offline_control.py check`。状态/协议检查仅使用 Python 标准库。聚合不全会停止，不会悄悄把两个种子当三个种子汇报。

## 本次交付验证

2026-10-27：已核对 conda 入口、原六份对照记录的训练配方/地图划分/模型数据代码哈希；并用临时目录和极小 CPU 合成模型测试暂停、保存、恢复及防重入。未运行真实数据烟测、GPU 前向、正式训练或新的论文评估，需作者离线执行上述入口。

同日 worker 更新：原先由作者执行的单样本 GPU 烟测日志显示通过；其后正式尝试只有初始化的manifest/run.log，没有保存epoch或检查点，修改时没有Python训练进程。旧协议、旧烟测和该次初始化记录已归档至 `control/phase1_zero_distance/archive/workers_change_20261027T020207164394Z/`，未删除。新设置已冻结并通过协议检查，回归检查增至15项；没有替作者重新执行GPU烟测、4-worker真实数据加载、正式训练或速度基准。重新双击01会按新配置烟测并开始；暂停仍用02，继续仍用01。

随后性能优化：作者已有seed42第1轮检查点，诊断时训练进程已退出。已执行独立GPU训练短测、验证式短测和完整8000张验证复核，正式文件哈希前后相同。仅将eval-workers从0升级到2，训练脚本/common.py没有改变。旧协议和第1轮metadata复制留档；`evaluation_loader_upgrade.json`只精确认可升级前manifest的哈希，其他来源/配置保护继续有效，不删除冻结文件绕过检查。18项回归检查及新版真实GPU烟测通过。当前仍为第1轮已保存，双击01从第2轮继续；未替作者启动后续正式epoch。
