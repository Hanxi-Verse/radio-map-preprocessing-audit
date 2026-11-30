# 准备与非干扰验证记录

## 授权和执行边界

用户要求：当前先继续三个unit_zero种子，后续CNN与原版RadioUNet准备为一键离线运行，支持暂停/续跑；现在不启动新实验，不影响当前训练。

本轮仅在 `access_experiments/baselines/` 新建代码、说明和8个CMD入口，追加项目handoff。未启动新模型训练或烟测，未占用GPU，未安装依赖/下载数据/预训练权重，未改论文或公开仓库。上游版本核对只读取官方源码和提交元数据，不是运行实验。

当前训练可能按作者操作正常更新结果；本轮没有读写运行中的checkpoint、history、metrics或暂停文件，也没有请求暂停/终止任何训练进程。不能把这些准备检查称为新模型GPU可运行性实测。

## 已通过的检查

1. CNN计划检查：6个seed级流程、6阶段，每阶段50轮；没有torch/GPU/数据图像加载。
2. RadioUNet计划检查：3个seed级流程、6阶段，每阶段50轮；没有torch/GPU/数据图像加载。
3. 新PowerShell源文件通过Parser.ParseFile语法检查，未执行该脚本或激活新实验。
4. `python -X utf8 -m unittest discover -s access_experiments/baselines/tests -v`：**22项通过**，约1.3秒。测试进程断言torch从未被导入。

22项测试覆盖：计划数/预算/种子/阶段隔离；check不冻结不建结果；配置与源码变动拒绝；完整配置SHA进入checkpoint spec；父控制器session；当前实验未完成时不进入GPU锁、不启动子进程；互斥锁失败不启动/暂停当前任务；各模型暂停文件独立；暂停退出不进入下一阶段；烟测失败不训练；完成阶段跳过；完整history/最佳轮/精确map-Tx覆盖；有限batch和错误optimizer拒绝；secondU对firstU best SHA绑定；阶段汇总n=3与固定主结果；新参数能在真实旧引擎parser解析；8个入口目标与语法；CNN继承原forward并删除整个瓶颈；原版模型AST、形状及detach方向。

测试使用临时文件与假指标。形状检查使用不含实际数值的Shape对象、解析卷积尺寸和参数公式；不是PyTorch实例、Tensor前向或真实梯度验证。运行中的大规模训练不参与测试。

## 原版结构来源核对

- 官方仓库提交：`36ab70663443af615c37051ce97da14d04925c7a`。
- 本地convrelu、convreluT、RadioWNet.__init__/forward的选定AST与该上游版本一致；选定AST SHA-256：`18fc94e0a37b16c2931b3ee172ecfc77d02e85df2cad3ede4d7ae018a84dc752`。
- 排除本地后来添加的无关类和未使用的torchvision import，保留原构造与forward，不手写另一套近似RadioWNet。
- 形状模拟：输入15×2×256×256，两个输出均15×1×256×256；firstU仅第一输出有梯度路径，secondU仅第二输出有路径。
- 层定义解析参数：总13,274,031；第一U 10,921,405，第二U 2,352,626。CNN预期5,895,617。真实模型创建时会再次检查，不把解析结果冒充实际PyTorch初始化验证。
- 原论文的50轮/每U与当前本文501/100/99等适配在README明确说明；不宣称完全复现原论文数值。

## 当前训练保护文件

以下SHA-256在准备前后相同：

| 文件，相对项目根 | SHA-256 |
| --- | --- |
| paper_experiments/train_controlled.py | 0016729deb91bb4a76721115cdeb149d8f991b9f63a78ec8c8608046aebed8cc |
| paper_experiments/common.py | c90aad03719ad857d1b94df2166e227142fbaf508f32895bf8b6a55fce058a14 |
| access_experiments/offline_control.py | d82109dd4729b58074276c04b170856a4dc6666b1bc75b09387c5203358c95a9 |
| access_experiments/offline.ps1 | f3a9c1ae19d489aec7a9cc2d62e1a1f9936314365b95200c741ab79ad9bca721 |
| access_experiments/control/phase1_zero_distance/protocol.json | fcbddaba71846857af08b6f953cd4fbdedb6c6cf5459291faed572ea680c844d |

未改当前4-worker训练、2-worker验证、prefetch1、FP32或其他协议。未重写原训练器；新阶段未来使用新子进程中的临时工厂适配，并在finally恢复该子进程的模块变量，不能影响已运行的进程。

## 待作者之后验证

等当前三个seed全完成，先运行相应模型00。它将实际探测batch15的一步前向/反向/Adam、真实梯度、显存和数据读取；如所有有效梯度为零或存在非有限数，会停止，不自动换seed/模型/精度。

本轮未验证：真实新网络的CUDA/CPU执行、真实checkpoint恢复、两阶段真实梯度冻结、完整训练稳定性、耗时、显存峰值及结果精度。暂停恢复逻辑复用未修改的现有引擎，控制路径已测；这不等于新适配器端到端训练已验证。

00通过后01才开始正式训练。暂停02并等PAUSED SAFELY，继续仍01。若正式配置/来源/库版本改变，保留原记录，另审新路径；不能删protocol掩盖冲突。没有设置自动排队、后台启动或自动接续当前实验的任务。
