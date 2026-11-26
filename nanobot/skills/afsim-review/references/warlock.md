# Warlock：交互运行观察

## 权威范围与运行时定位

本摘要依据 **AFSIM 2.9.0 Documentation**，相对手册根目录的来源：

- `user_manual/p1-2_primer_warlock.html`：Warlock / Quick Start / Launch Warlock；Displays and Controls。
- `warlock_command_line.html`：Command Line - Warlock。
- `warlock_pref_network.html`：Network Preferences - Warlock。

通过 `scripts/discover_afsim.py` 动态定位 exe、手册根与版本，read 当前版本对应章节。
手册提及的 bin 布局不是机器安装事实，不能硬编码；手册版本不证明运行版本。

## 入口与边界

Warlock 是 Operator-in-the-Loop 实时仿真界面，手册语法是 `warlock.exe <file_name>.txt`，
加载后开始运行仿真。实际 argv 形态为 `[selected_warlock, current_scenario_txt]`，
使用当前版本路径及工作目录，经现有 exec/sandbox guard，仅在用户明确要求/批准 GUI 时启动。
无参数可显示启动选择窗口，但为可追溯观察应显式指定当前想定，避免加载旧项目。
不要将 `.aer` 当作 Warlock 的此入口；录制回放使用 Mystic。

## 选项不是授权捷径

AFSIM 2.9.0 确认：

- `-?/-h/-help` 显示选项并退出；`-console` 打开控制台。
- `-cf` 使用指定配置，修改会保存到该文件；`-icf` 导入配置，不保存到该导入文件。
- `-permission_file` 使用指定权限文件并禁止用户编辑权限。
- `-ups` 无显式场景时用上次场景；`-minimized` 最小化启动。
- Warlock 总是实时运行，明确 **不应使用 `-fs`**（frame-stepped）。

不自动运行 exe help，不自动用 `-cf/-icf` 改设置，不修改/替换权限文件，不用 `-ups`
复用陈旧场景，也不把最小化进程当作观察证据。若系统阻止启动，报告 `blocked`，不绕过。

## 网络不是通用连接开关

Network Preferences 的多播供 Warlock 插件共享 **不由 DIS/XIO 处理的信息**，
绝非通用远程连接开关。没有在这些来源中确认 `--connect` 或 `--replay`，不要发明参数。
代码生成后端的单文件、无 network/include 边界仍然有效；不要为了显示结果添加
DIS/XIO/多播配置、固定地址或外部网络连接。网络需求不在该审查流程的默认授权范围。

## 实际观察 / manual_only 人工核对点

1. 确认加载的是当前 `.txt` 版本，日志/界面没有解析、脚本或依赖错误。
2. 核对时间持续推进，平台阵营/数量/位置及请求行为真实出现；记录观察时刻。
   启动成功不是场景加载或仿真成功。
3. 按请求用 View 菜单和地图平台 Context 菜单核对状态；交互操作可能改变运行，
   仅做已授权操作，记录干预，不能与无干预 mission 证据混为同一次运行。
4. 对同次 fresh `.evt` 作独立断言；若要后续回放，由模型设置 `event_pipe`、复验，
   在这次授权运行生成新的 `.aer` 后交给 Mystic。
5. 无 GUI 工具时交付人工核对点并标 `manual_only`、GUI 未验证；不猜测已加载/已运行。

源文件改变后重新验证并从新版本开始观察，不沿用旧窗口/旧事件的通过结论。
