# RoboMaster 2026 雷达信息波收发程序

本目录实现 RoboMaster 2026 超级对抗赛中雷达解析信息波所需的两端：

1. `referee_tx.py`：模拟场地雷达基座上的官方发射源，生成并循环发射 2-GFSK 信息波（也支持干扰波）。
2. `info_rx.py`：使用 PlutoSDR 接收信息波，完成 GFSK 解调、Access Code 同步、帧重组和 0x0A01–0x0A05 字段解析。

另外附带离线回环测试 `tests/test_roundtrip.py` 和 PlutoSDR 数字回环自检
`tests/loopback_selftest.py`。

## 规则依据

参数取自规则手册“5.6.6 雷达特殊机制”和“附录 1 雷达信息波特性”：

| 项目 | 值 |
| --- | --- |
| 调制 | 2-GFSK，0 → -1，1 → +1 |
| 采样率 | 1 MS/s |
| 每符号采样数 SPS | 52 |
| 高斯滤波 BT | 0.35，截断 4 个符号周期 |
| 信息波中心频率 | 红方基座 433.2 MHz，蓝方基座 433.92 MHz |
| 信息波带宽 | 0.54 MHz |
| 信息波调频灵敏度 | 1.5756 rad/sample（对应瞬时频偏约 ±250.77 kHz） |
| 一级/二级/三级干扰波灵敏度 | 2.8323 / 2.5809 / 0.6646 rad/sample |
| 信息波 Access Code | `0x2F6F4C74B914492E`（64 bit，大端，空口按 MSB-first 发送） |
| 干扰波 Access Code | `0x16E8D377151C712D` |
| 空口包 | Access Code 8 B + Header 4 B（`0x000F000F`）+ Payload 15 B |
| 信息波数据率 | 每轮 135 B，约 10 轮/秒，对应 0x0A01–0x0A05 各 10 Hz |

规则手册说明：数据帧（含 SOF/CRC）按 15 字节切片，逐片加上 Access Code 和
Header 后发出；每个空口包共 216 bit，在 52 μs/bit 下约 11.23 ms。
本实现与规则一致，每个 135 字节轮次对应 9 个空口包。

信息帧内部字段（0x0A01 坐标、0x0A02 血量、0x0A03 余弹、0x0A04 经济/占领、
0x0A05 Buff/哨兵姿态、0x0A06 干扰密钥）沿用工作区现有
`program/data_analyze/RoboMaster-2026-Radar-Wireless` 项目中已经过官方录波
验证的协议定义。帧格式为：

```
SOF(0xA5) | data_length(u16 LE) | seq(u8) | CRC8 | cmd_id(u16 LE) | data | CRC16
```

CRC8 使用规则/现场录波对应的 reflected 变体；接收端同时兼容 legacy 变体。

## 环境

只需要 Python 3、`numpy` 和 `pyadi-iio`。本工作区已有的虚拟环境可直接复用：

```bash
cd /home/harry/RM/program/PlutoSDR/radar_wireless
/home/harry/RM/program/PlutoSDR/trial/.venv/bin/python -V
```

也可以自行创建环境并安装：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

PlutoSDR 默认通过 `ip:192.168.2.1` 访问；USB 方式的 URI 可用
`usb:1.8.5` 之类的形式，通过 `--uri` 指定。

如果创建新环境后导入 `adi` 时报错
`libiio version 1.x required, found version 0`，说明 pip 安装了
`pylibiio 1.x`，而本机系统库是 libiio 0.x。执行：

```bash
.venv/bin/pip install --force-reinstall "pylibiio==0.25"
```

本目录的 `requirements.txt` 已加入 `pylibiio>=0.25,<1`，用于避免该问题。

## 使用：发射端

模拟红方基座的信息波广播源（433.2 MHz，内容为蓝方信息）：

```bash
cd /home/harry/RM/program/PlutoSDR/radar_wireless
/home/harry/RM/program/PlutoSDR/trial/.venv/bin/python referee_tx.py \
  --side red --mode info --uri ip:192.168.2.1
```

模拟蓝方基座的三级干扰源（434.32 MHz）：

```bash
.../python referee_tx.py --side blue --mode jam --level 3 --key a1B2c3
```

常用选项：

```text
--rounds N          一个循环块包含的 135 B 轮次数，默认 8（约 0.8 s）
--state state.json  信息波模拟状态（坐标/血量/经济/Buff 等）
--tx-gain-db dB     AD9361 发射增益，信息波默认 -60 dB，干扰波默认 -10 dB
--save-waveform p  不发射，只把归一化 IQ 块保存为 .npy
--duration S        发射 S 秒后退出（0 为一直运行）
```

`sample_state.json` 给出了可修改的示例状态，发射程序默认读取它。默认情况下
信息内容保持不变；需要动态数据时可在自己的程序中修改状态并调用
`build_info_waveform()`。

注意：PlutoSDR 的 `--tx-gain-db` 是芯片增益，并不等于天线端绝对 dBm。
规则给出的信息波 -60 dBm、干扰波 -10 dBm 是场强指标；桌面联调时请用
衰减器/屏蔽连接，并根据实际测量调整增益，避免接收机饱和或干扰周边设备。
默认信息波 -60 dB 增益在桌面直连时信号可能很弱，近距离联调可适当提高。

## 使用：接收端

实时接收红方 433.2 MHz 信息波：

```bash
cd /home/harry/RM/program/PlutoSDR/radar_wireless
/home/harry/RM/program/PlutoSDR/trial/.venv/bin/python info_rx.py \
  --side red --mode info --uri ip:192.168.2.1 --rx-gain-db 35
```

实时接收蓝方 433.92 MHz 信息波：

```bash
.../python info_rx.py --side blue --mode info
```

接收干扰波并解析 6 位密钥：

```bash
.../python info_rx.py --side blue --mode jam --level 1
```

接收端默认每 0.5 s 输出一次最新状态，`--verbose` 可逐帧打印，`--json-out`
可追加 JSON Lines 记录。`--duration` 和 `--blocks` 可用于限时运行。

### 离线解码录波

`--iq-in` 可以直接读取 `.c64`（complex64）或 `.npy` 文件：

```bash
.../python info_rx.py \
  --iq-in /home/harry/RM/program/data_analyze/RoboMaster-2026-Radar-Wireless/recordings/data/20260530_175801/wireless/info_20260530_175930_loop000023.c64 \
  --sample-rate 2083333 --mode info --side blue --verbose
```

本目录的实现已用该条官方现场录波验证：能够解出 0x0A01–0x0A05 完整帧，
坐标、血量、余弹、经济、Buff、哨兵姿态均与现有项目离线解析结果一致。

## 解调流程

`info_rx.py` / `rm_wireless/modem.py` 的实现步骤：

1. 去直流并做信道低通滤波。信息波使用 260 kHz 截止频率，以抑制相距仅
   400 kHz 的三级干扰波；非 1 MS/s 的录波线性重采样到 1 MS/s。
2. 瞬时鉴频：`angle(x[n] * conj(x[n-1])) / sensitivity`。
3. 以 52 个可能采样相位分别抽取符号，搜索 64 bit Access Code；再用 8 种
   字节对齐方式做快速字节搜索，校验 Header 是否为 `0x000F000F`。
4. 取有效空口包最多的相位，按顺序拼接 15 B Payload，扫描 0xA5 帧头，
   校验 CRC8/CRC16，最后解析 0x0A01–0x0A05。
5. 自动尝试正常/取反位流，以兼容 I/Q 交换导致的极性反转。

## 自检

完整离线协议/调制解调测试（不需要 SDR）：

```bash
cd /home/harry/RM/program/PlutoSDR/radar_wireless
/home/harry/RM/program/PlutoSDR/trial/.venv/bin/python tests/test_roundtrip.py
```

PlutoSDR 数字回环自检（不发散到天线，退出时恢复 loopback=0）：

```bash
.../python tests/loopback_selftest.py --uri ip:192.168.2.1
```

## 已知限制

- 发射端使用循环缓冲。为避免循环边界产生相位跳变，程序会生成三个相同的
  数据周期、取中间稳态周期，并用通常小于 1 Hz 的微小频偏把一周期的相位
  增量补偿到 2π 的整数倍。循环块内的帧序号会周期重复，这是模拟发射源的
  预期行为。
- 信息波按连续 9 个空口包发送，受符号率限制实际约 9.89 轮/秒，而非严格的
  10.00 轮/秒（与规则中约 1350 B/s 的数据率描述一致）。
- Access Code 使用精确匹配，没有做 1–2 bit 容错；信息帧有 CRC 校验，
  丢包时依靠 10 Hz 重复帧恢复。
- 干扰波只解析 0x0A06 完整帧，没有实现多窗口投票/部分帧密钥恢复。
- 接收端实时链路的每个 RX 缓冲块独立处理，块与块之间可能有极短采集空隙。
