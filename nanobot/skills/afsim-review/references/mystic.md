# Mystic：AER 录制与回放

## 权威范围与运行时定位

本摘要依据 **AFSIM 2.9.0 Documentation**，相对手册根目录的来源：

- `user_manual/p1-3_primer_mystic.html`：Mystic / Quick Start / Launch Mystic；Closer Look。
- `event_pipe.html`：Overview；Commands / file、use_preset。
- `mystic_command_line.html`：Command Line - Mystic。

先通过 `scripts/discover_afsim.py` 定位当前安装的手册路径和手册版本，再 read 对应章节。
不要把本摘要的版本当作 exe 运行版本；版本不同或未找到页面时明确未确认。
不要照抄手册 demo、安装目录或装备指标。

## 录制

Mystic 读取 `event_pipe` 产生的二进制 AFSIM Event Recording（`.aer`）。
mission 或 Warlock 的授权仿真运行才会生成录制，单独打开 Mystic 不会替想定运行。
如当前源没有录制输出，由模型 patch 当前版本并重新校验。

手册块形状（这是占位说明，写源时必须替换文件名）：

```text
event_pipe
   file output/<recording>.aer
   use_preset default
end_event_pipe
```

按用户请求选择本次录制名，将 `<recording>` 替换成真实名称，不能写入字面尖括号。
在新的版本工作目录中使用相对输出路径；核对父目录允许写入且已准备好。
`file` 已存在会被覆盖，必须避免旧文件名。`use_preset` 支持 `default/low/high/full`；
按观察目标及当前版本文档选择，不假定 default 包含所有事件。
`.evt` 的断言与 `.aer` 的可视化应对应同一次运行；DIS 录制不等于 AER。

## 已确认的启动形态与选项

手册语法是 `mystic.exe <event_recording_file>.aer`。
实际使用定位后的 exe 与本次完整 AER 路径，argv 形态为 `[selected_mystic, fresh_aer]`。
经既有 exec/sandbox guard，只有用户明确要求/批准 GUI 时才启动；此处不是自动执行指令。
不用未经确认的 `--replay` 或 `--connect`。

AFSIM 2.9.0 列出 `-?/-h/-help`（显示选项并退出）、`-console`（控制台输出）、
`-cf`（使用配置且修改会保存到指定文件）、`-icf`（导入配置且不保存到该导入文件）。
不要自动调用 exe help 探版本，不用 `-cf` 自动改变设置，也不自动导入配置。

## 实际观察 / manual_only 人工核对点

1. 确认窗口加载的是本次 fresh `.aer`，无解析/依赖错误；核对路径、记录时段和平台集合。
2. **首次加载暂停**。在 Time Controller 点击 **Resume**（右箭头）后确认时钟推进和平台移动，
   不把启动进程或暂停画面当作回放通过。
3. 用 **Jump to Time**、**Time Slider** 定位请求时刻，观察轨迹、探测/交战表现；
   需要时用 **Reverse/Restart** 复查。记录观察时刻及实际可见事实，不由名称推断行为。
4. 将可视化结果与同次 `.evt` 断言对照；录制缺少相应事件时报告不可见，不替代断言。
5. 无 GUI 操作/观察工具时只交付这些人工步骤并标 `manual_only`；等待人工反馈，GUI 未验证。

任何源 patch 后都重新生成并核对新的录制，不回放旧 AER 来证明新版本。
