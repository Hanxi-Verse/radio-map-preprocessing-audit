# Google Colab H100 零基础保姆级操作指南（黄金满配包）

本指南专为首次使用 Google Colab H100 的作者编写。全部 16 个实验（1 个跨硬件校准 + 3 个 2D PE 机制证实 + 3 个官方 RadioUNet 字节尺度对照 + 9 个 CNN 补齐四格）已打包为一键断点续跑方案，**预计在 H100 上总计约 14–21 小时**（可分 2–3 次挂机完成，断线绝不丢进度）。

---

## 准备工作：确认本地已生成的 3 个上传文件

在本地目录 `colab_runners/`（配合用 `pack_dataset_for_colab.py` 打包生成的 `radiomapseer_dpm.tar`）下，只需拿走以下 **3 个文件**：

1. `radiomapseer_dpm.tar`（约 744 MB，含完整 DPM 建筑/天线/标签 PNG，不含其他冗余文件）
2. `train_h100.py`（自包含 H100 训练引擎，内置 RAM 无损缓存、AST 哈希校验与断点续跑）
3. `Run_H100_Experiments.ipynb`（一键运行笔记本）

---

## 第一步：把 3 个文件上传到 Google Drive

1. 打开浏览器访问 [Google Drive](https://drive.google.com/)，登录你开通了 Google Colab Pro+ / AI Ultra（带 H100 配额）的谷歌账号。
2. 在 **“我的云端硬盘 (My Drive)”** 根目录下，新建一个文件夹，严格命名为：
   ```
   RadioUNet_H100
   ```
3. 把本地的这 **3 个文件**拖进 `RadioUNet_H100` 文件夹并等全部上传完毕（744 MB 一般 1–3 分钟传完）。

---

## 第二步：用 Google Colab 打开 Notebook 并切换 H100

1. 在 Google Drive 的 `RadioUNet_H100` 文件夹里，**右键点击 `Run_H100_Experiments.ipynb`** → 选择 **“打开方式” → “Google Colaboratory”**（或者先打开 [colab.research.google.com](https://colab.research.google.com/) → `文件` → `打开笔记本` → 选 Google 云端硬盘里的这个文件）。
2. **最关键一步：切换为 H100 GPU！**
   - 点击 Colab 顶部菜单栏：**`代码执行程序 (Runtime)` → `更改运行时类型 (Change runtime type)`**
   - 硬件加速器（Hardware accelerator）选择 **`H100 GPU`**（不要选 T4 或 L4！）
   - 点击 **`保存 (Save)`**。
3. 点击右上角的 **“连接 (Connect)”** 按钮，等待状态变为绿色对勾并显示已连接 H100。

---

## 第三步：依次点击播放按钮（仅点 4 下）

在 Notebook 中按顺序从上到下点击每个代码块左侧的 **▶ 播放按钮**：

1. **单元格 1（挂载 Drive & 检查 H100）**
   - 会弹出 Google 账号授权窗口，一路点 **“允许 (Allow)”** 挂载 Google Drive。
   - 输出出现 `✅ 当前 GPU: NVIDIA H100 80GB HBM3` 和 `✅ Google Drive 文件核验通过！` 即可继续。
2. **单元格 2（解压 744 MB 到 Colab 本地高速盘 `/content/`）**
   - 耗时约 15–30 秒。**千万不要跳过这一步**——直接从 Drive 读 12 万张小图会极其缓慢甚至断线。
3. **单元格 3（15 秒烟测 + 逐像素无损校验）**
   - 自动验证 RAM 缓存与磁盘 PNG/SciPy EDT 误差为 `0.000000`，验证上游 `RadioWNet` 源码 AST 哈希完全一致，并对全部 4 套模型跑 5 步真实前向反向。
   - 看到 `[SMOKE ALL PASSED] Ready for full H100 run!` 即可正式开跑！
4. **单元格 4（启动自动训练队列）**
   - 启动后会先花 ~15 秒把全套 DPM 预载入 RAM（占约 3.64 GB），随后按最重要顺序自动依次跑完全部 16 个 run：
     1. `calib`（1 run）：验证 H100 与本地 4070 误差一致（预期约 `1.63 dB`）
     2. `m1_pe`（3 runs）：`Hybrid + 2D 正弦位置编码`（`unit_zero`）
     3. `m3_radiounet_byte`（3 runs）：官方 `RadioWNet firstU`（`byte` 尺度）
     4. `m2_cnn`（9 runs）：`CNNOnly` 补齐 `unit_buggy / byte_correct / byte_buggy`
   - **每跑完 1 个 epoch** 都会打印耗时和验证集 RMSE，并实时保存到你的 Google Drive `MyDrive/RadioUNet_H100/results/` 中！

---

## 第四步：关于后台挂机、防断线与断点续跑

- **后台运行（Pro+ / AI Ultra 支持）**：若订阅支持后台执行（Background execution），关闭浏览器标签页后任务也会在云端继续跑；建议先看前 2 个 epoch 确认速度正常（单轮约 1–2 分钟）再切走。
- **单次会话时长上限**：Colab 单次最长连续运行约 **12–24 小时**，满时长会自动断开释放 GPU。
- **断线后如何续跑（超级省心）**：
  1. 重新打开同一个 Notebook，点右上角连接 H100。
  2. 重新点 **单元格 1 → 单元格 2 → 单元格 4**（不需要重传 Drive，单元格 2 只需 20 秒重新解压到本地盘）。
  3. 脚本会自动扫描 Google Drive 的 `results/`：**已完成的 run 直接 `[SKIP COMPLETE]` 跳过，跑了一半的 run 自动从 `last.pt` 的下一轮续跑！**
- **节省算力点小技巧**：全部 16 个 run 跑完并看到最后一行 `[SUMMARY] Updated ... (16/16 runs complete)` 后，记得点击顶部菜单 **`代码执行程序 (Runtime)` → `断开连接并删除运行时 (Disconnect and delete runtime)`**，避免空闲白扣 Compute Units。

---

## 第五步：把结果拉回本地交给 Gemini 写论文

1. 运行 **单元格 5** 查看完整汇总表，取消最后两行注释即可把除 `last.pt`（体积较大的优化器断点）外的全部 `best.pt`、`metrics.json`、`history.csv`、`test_per_sample.csv` 与 `summary/` 打成一个压缩包 `h100_results_for_local.zip`（约几百 MB）。
2. 从 Google Drive 下载 `h100_results_for_local.zip`，解压到本地项目目录：
   ```
   access_experiments/results/phase4_h100/
   ```
3. 回来告诉我一声“H100 跑完并放好了”，我立刻帮你做跨仿真器（IRT2 / carsDPM）冻结评测、把全部数据合入总表，并在 `paper_access/` 直接生成全套高精度矢量图与完整 IEEE Access LaTeX 论文 + PDF！
