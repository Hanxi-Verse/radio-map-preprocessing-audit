# CNN 对照入口

等当前unit_zero三个seed全部完成后，先双击00检查完整batch的烟测，再双击01运行/续跑；02请求本组保存后暂停，03看进度。等待训练窗口PAUSED SAFELY后才切换其他GPU任务。

本组是无注意力CNN，unit_zero、unit_correct各3seed，每次50轮，共6次/300轮；不是原版RadioUNet，也不是完整CNN四格因子实验。已完成自动跳过，未完成从last.pt继续。

当前训练未完成时会拒绝启动，不会暂停或影响它。完整协议、结果路径和验证边界见上一层README.md。
