# 原版 RadioUNet 对照入口

等当前unit_zero三个seed全部完成后，先双击00检查firstU/secondU烟测，再双击01运行/续跑；02请求本组保存后暂停，03查看两个阶段进度。

本组为原版两通道RadioWNet结构，3seed，每seed为firstU 50轮+secondU 50轮，共6阶段/300轮。secondU只从同seed的firstU验证最佳权重初始化，冻结第一U；恢复secondU不会重跑已完成firstU。最终主结果固定secondU，不按test挑阶段。

不能和CNN入口混用或并行。保留本文legacy split与固定Adam协议，属于原版结构的匹配协议重训，不宣称逐项复现原论文数字。细节与检查边界见上一层README.md。
