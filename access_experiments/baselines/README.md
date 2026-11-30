# CNN 与原版 RadioUNet：后续一键离线对照

## 现在不运行

本目录是给当前 unit_zero 三个种子完成后使用的独立入口。**本次只准备代码与操作说明，没有运行新模型烟测、前向、反向或正式训练。** 当前 `paper_experiments/common.py`、`train_controlled.py`、`access_experiments/offline_control.py`、原一键入口和冻结配置均未修改。

运行入口会先检查当前三个种子的metrics均已complete；未完成时直接停止，不排队、不暂停当前训练。随后与原入口共用GPU互斥锁，禁止与当前入口或另一组对照并行启动。不自动接着当前训练启动新任务，需要作者之后主动双击。

## 完成当前三种子之后

推荐先CNN，再RadioUNet；两者在训练权重上没有互相依赖，不能同时运行。

| 文件夹 | 规模 | 阶段预算 |
| --- | --- | --- |
| `cnn/` | unit_zero、unit_correct各3seed，共6个流程 | 每流程50轮，共300轮 |
| `radiounet/` | 固定2通道原版RadioWNet，3seed | 每seed先firstU 50轮，再secondU 50轮，共300轮 |

两组共9个seed级流程、12个训练阶段、600轮；**不是把RadioUNet算成仅3次50轮**。只使用42、123、3407，不额外加种子，不启动CNN剩余9次增强因子实验，不重复现有24次实验。

每个文件夹都有相同四个入口，自动激活现有conda `radio_env`，无须联网或安装软件：

| 文件 | 作用 |
| --- | --- |
| `00_smoke_only.cmd` | 只烟测本模型的各输入配置/阶段，结束即停止 |
| `01_start_or_resume.cmd` | 先烟测，再依次训练；已有完整阶段跳过，未完成从last.pt续跑；全部完成后自动汇总 |
| `02_pause_after_epoch.cmd` | 仅请求暂停这个文件夹对应的实验，不动当前unit_zero或另一组实验的暂停文件 |
| `03_status.cmd` | 只看这个实验的阶段进度，不占显卡、不改检查点 |

**首次先00，成功后01；暂停02；继续仍01。** 两个文件夹的01是不同实验，不能混用。

## 暂停与继续

1. 保持训练窗口打开，双击同文件夹的02。
2. 看到PAUSE REQUESTED仅表示已发请求，显卡可能仍在使用。
3. 等原训练窗口显示PAUSED SAFELY后再运行其他GPU任务。当前轮会先完成训练、验证及last/best/history保存，然后子进程退出。
4. 已进入阶段最终验证/测试时，会先完成评估；请求会在下一阶段开始前生效。不会为响应暂停丢弃已保存结果。
5. 恢复双击同文件夹01，自动清除旧请求。比如firstU已完成、secondU已保存17轮，就跳过firstU，从secondU第18轮继续。

关机或重启后也是同一个01。紧急Ctrl+C只保证已有完整检查点可恢复，未保存的当前轮/评估要重做；不要在写检查点时强制断电。不同worker、persistent iterator和中断重建不保证逐batch或逐位复现，因此不宣称恢复轨迹与不中断完全一致。

## 烟测的范围

新入口的烟测比此前单样本前向更完整：在**一次性临时模型**上读取训练集batch15，执行一次FP32前向、MSE反向及Adam step，检查形状、有限数值、梯度去向、参数量和完整batch的基本可运行性。不会保存正式权重、history或metrics，不影响之后从种子重新初始化或已有检查点恢复。

- CNN检查unit_zero与unit_correct；保留3通道，输出15×1×256×256。
- RadioUNet检查firstU和secondU的2通道输入与阶段冻结；独立烟测secondU可用随机firstU，仅探测结构/梯度，不充当正式初始化。
- 正式secondU必须加载**同seed firstU的验证最佳权重**，不能用随机firstU或firstU的last替代。
- 烟测失败就停止，不自动降低batch、开启AMP、改种子或回退CPU。一次烟测不保证整夜负载和其他任务并行时内存足够。
- 如完整烟测的所有有效梯度都为零，也会停止，提示核对标签、原版最终ReLU与初始化；不能为凑三个好结果而自动换seed、删除ReLU或改初始化。

为不影响当前训练，本轮没有执行这些烟测。首次00才会检验真实PyTorch/CUDA前向、反向、显存、数据读取及适配器运行。

## 冻结的训练协议

两组均使用DPM、完整建筑图、无车辆/稀疏测量输入；legacy地图划分501/100/99，样本40080/8000/7920；建筑/Tx除255、目标阈值0.2、误差乘80dB；全像素、原始未裁剪预测指标。Adam固定lr1e-4、weight decay0、纯MSE、FP32、batch15/eval16、train-workers4/eval-workers2、prefetch1；按每阶段最小验证RMSE选best。

### CNN

基于当前相同encoder/decoder，把整个Transformer bottleneck替换为Identity，包含移除attention、两处LayerNorm和MLP，继承同一forward，不另加卷积。先调用原构造器再替换，保留共享卷积初始化的调用顺序。计划参数量为5,895,617，运行时会核对。

两条件仅比较单位缩放下“无显式距离”与“正确距离”。参数量比混合骨干减少，所以跨骨干结果不单独证明注意力机制的因果效应；这也不是CNN完整四格因子实验。

### 原版 RadioUNet

采用上游RadioWNet两U-Net结构，2通道仅建筑与Tx，无距离通道；保留原版最终ReLU。firstU训练第一U、冻结W开头的第二U参数；secondU加载firstU的val-best，冻结第一U，只训练第二U，重新建立Adam。最终主结果预先固定为secondU，不能看test之后在firstU/secondU中挑较好者。

现有训练引擎每个阶段结束都会计算该阶段的test结果：firstU这项是固定诊断，**不参与stage2初始化、训练、预算、停止或模型选择**，控制器会按既定计划继续secondU；最终汇总分开报告两阶段，主列仍secondU。

原论文给出每个U-Net 50轮、Adam、batch15及验证选优；本地演示notebook默认5轮并含StepLR示例，不直接作为论文预算。此处明确采用**原版结构在本文固定学习率与legacy数据协议下重训**，不是原论文数字的逐项复现：论文叙述为500/100/100，本项目保留501/100/99及统一FP32/评价口径，不能隐藏这些适配。[原论文](https://arxiv.org/html/1911.09002v3)、[官方代码](https://github.com/RonLevie/RadioUNet)。

已通过AST比对确认本地原版helpers、RadioWNet.__init__/forward与上游提交`36ab70663443af615c37051ce97da14d04925c7a`一致。运行时只编译这些经过核验的节点，不导入本地modules.py中的无关新增模型或未使用的torchvision。许可证见LICENSE.RadioUNet。

参数量由源码形状/层定义解析为总13,274,031；firstU可训练10,921,405，secondU可训练2,352,626。它们是解析核对值，运行时仍会用真实模型检查；本轮没有实例化真实新网络。

## 隔离、检查点与汇总

| 类型 | CNN | RadioUNet |
| --- | --- | --- |
| 结果 | `access_experiments/results/phase2_cnn/` | `access_experiments/results/phase3_radiounet_50x2/` |
| 控制 | `access_experiments/control/phase2_cnn/` | `access_experiments/control/phase3_radiounet_50x2/` |
| 汇总 | `access_experiments/summary/phase2_cnn/` | `access_experiments/summary/phase3_radiounet_50x2/` |

路径继续按factorial/骨干__输入__阶段/seed分开，不能把CNN/两阶段或原24次结果混在一个单元内。每阶段有baseline_manifest、engine manifest、model_info、history、last/best、metrics和7920条test_per_sample。

- 首次运行冻结源码、库版本、Python版本、完整配置和精确split。其SHA还进入checkpoint的run_spec，恢复前有双重检查。
- secondU另记录firstU best文件SHA，换来源权重、seed、阶段或源码会停止，不会偷偷续训。
- 完成跳过前核对50轮history、best_epoch、val/test覆盖、map/Tx集合、有限指标与模型/通道元数据；缺文件或不完整结果不计入完成。
- 本地适配只在新子进程临时替换旧引擎的模型/数据构造工厂，进程退出即结束；不修改共享源码或当前训练进程。
- CNN自动输出runs/summary和按seed的correct-minus-zero RMSE/MAE差值及名义t区间；n=3、未校正多重比较。
- RadioUNet按阶段输出runs/summary；firstU与secondU各自n=3，不能合成n=6，也不与CNN混算均值。
- 原引擎elapsed_seconds_this_invocation仅是一段续跑耗时，不能当作完整实验总耗时。不同骨干/两阶段预算和参数量必须单列；没有实测速率或完成时间保证。

不要删除protocol、修改配置后冒用原输出路径或手动从新train_stage.py绕过控制器。阶段子进程还校验父控制器session，原入口和源码受保护时不会退而直接运行GPU。

## 命令备用与交付验证

正常不用命令。已激活radio_env、处于项目根目录时，以下仅做计划检查，不运行模型：

```bat
python access_experiments/baselines/controller.py --study cnn --action check
python access_experiments/baselines/controller.py --study radiounet --action check
```

`--action smoke/run/pause/status/aggregate`与对应入口一致；当前三seed未完成时，smoke/run拒绝启动。无需联网、下载预训练权重或数据。

2026-10-27：22项标准库静态/控制流程检查通过，约1.3秒；测试确认未导入torch。原模型两个阶段以形状对象模拟了15×2×256×256输入、输出形状、skip连接、detach方向与参数计数，这不是实际Tensor/反向验证。未跑真实GPU/CPU模型训练、新模型烟测或真实断点恢复。详情见PREPARATION_2026-10-27.md及handoff第24节。
