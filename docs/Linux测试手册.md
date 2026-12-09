# Linux 测试手册（自包含）

> 目标：在一台**干净的 Linux** 上完整验证「一键安装 → 启动 → 自检 → 推理验证」，并把结果带回。
> 不需要准备数据集——没有数据也能装、也能起前端，只是训练相关功能不可用。
>
> 仓库：<https://github.com/BeInBlackHole/energy-rune-yolo>
> 本文所有命令都可以直接复制粘贴，按编号顺序执行即可。

---

## 0. 前置条件

| 项 | 要求 | 检查命令 |
|---|---|---|
| 发行版 | Ubuntu 22.04/24.04、Debian 12，其他 apt/dnf/pacman 系也行 | `cat /etc/os-release \| head -2` |
| Python | ≥ 3.9，且带 venv 模块 | `python3 -V` |
| git | 远程安装需要 | `git --version` |
| 网络 | 能访问 github.com、raw.githubusercontent.com、pypi.org | 见步骤 2 |
| 磁盘 | 至少 3 GB 可用（torch 占大头） | `df -h ~` |

缺 `python3-venv` 会装不上：

```bash
sudo apt install python3-venv    # Debian / Ubuntu
sudo dnf install python3-devel   # Fedora
```

---

## 1. 步骤：环境快照

```bash
echo "== 发行版 =="   && cat /etc/os-release | head -2
echo "== 内核/架构 ==" && uname -sr && uname -m
echo "== Python =="    && python3 -V
echo "== Git =="       && git --version
echo "== 磁盘 =="      && df -h ~ | tail -1
echo "== GPU =="       && (nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "无 NVIDIA，将用 CPU")
```

**预期**：Python 版本 ≥ 3.9，磁盘可用 ≥ 3 GB。
**失败**：缺 Python 或 venv → 先按第 0 节装包。

---

## 2. 步骤：网络连通性

```bash
for u in https://github.com https://raw.githubusercontent.com https://pypi.org; do
  echo -n "$u -> "
  curl -s -o /dev/null -m 12 -w '%{http_code}\n' "$u" || echo 000
done
```

**预期**：三个都返回 `200` 或 `301/302`。
**失败**：返回 `000` 说明不通，需要配代理：

```bash
export https_proxy=http://<代理地址>:<端口>
export http_proxy=http://<代理地址>:<端口>
```

---

## 3. 步骤：安装

```bash
curl -fsSL https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/install.sh -o /tmp/er-install.sh
bash /tmp/er-install.sh
```

国内网络建议带镜像（PyPI 直连容易卡）：

```bash
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash /tmp/er-install.sh
```

**预期**：退出码 `0`，末尾打印：

```
安装完成。

  启动前端训练台：  /home/<你>/.local/bin/energy-rune --port 8765
  打开浏览器访问：  http://127.0.0.1:8765/
  环境自检：        /home/<你>/.local/bin/energy-rune-check
  卸载：            bash /home/<你>/.local/share/energy-rune/install.sh --uninstall
  ...
  待补齐的输入:
    - frames: /home/<你>/.local/share/energy-rune/frames2
    - ...
```

> ⚠️ **「待补齐的输入」是正常的**，数据本来就不在仓库里。安装本身是成功的。

**失败**：见附录 C 的「pip 卡住」「venv 失败」两条。

---

## 4. 步骤：核对已装版本

```bash
~/.local/share/energy-rune/.venv/bin/python -c "
import ultralytics, torch
print('ultralytics', ultralytics.__version__)
print('torch      ', torch.__version__, '| CUDA:', torch.cuda.is_available())
"
```

**预期**：两行版本号都能打印出来，不报 ImportError。
**记下这个 ultralytics 版本**——如果后续加载 `.pt` 权重失败，多半是它和训练时的版本不一致。

---

## 5. 步骤：启动服务并访问首页

```bash
~/.local/bin/energy-rune --port 8765 > /tmp/er-server.log 2>&1 &
sleep 8
curl -s -o /dev/null -w "首页状态码: %{http_code}\n" http://127.0.0.1:8765/
```

**预期**：`首页状态码: 200`

**失败**：看 `/tmp/er-server.log`。返回 `000` 表示服务没起来；返回 `404/500` 表示起来了但出错。

**服务只监听 `127.0.0.1`**。如果这是无头服务器，在你自己的电脑上开隧道：

```bash
ssh -L 8765:127.0.0.1:8765 <用户名>@<服务器地址>
```

再用本机浏览器打开 `http://127.0.0.1:8765/`。

用完停掉：

```bash
kill %1
```

---

## 6. 步骤：环境自检

```bash
~/.local/bin/energy-rune-check; echo "退出码: $?"
```

**预期输出**（大致）：

```
Python: /home/<你>/.local/share/energy-rune/.venv/bin/python 3.12.x
Configured interpreter: (未配置)
Torch: 2.x.x+cuXXX CUDA runtime: ... CUDA available: False
GPU: 无 CUDA 设备，将使用 CPU 推理；训练速度会明显变慢。
Ultralytics: 8.x.x OpenCV: 4.x.x NumPy: 2.x.x Pillow: 11.x
FFmpeg: .../imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-...
计算设备: cpu
frames: .../frames2 [缺失]
...
退出码: 1
```

> ⚠️ **退出码 `1` 是预期结果**：它表示「依赖都装好了，但缺数据集」。
> 如果返回 `0`，反而说明你机器上恰好有数据。

**失败**：返回其他退出码（如 `2`/`1` 以外的），或直接抛异常 → 把完整输出发回。

---

## 7. 步骤：验证推理（可选但推荐）

到这一步，安装和启动都已验证。想确认「模型权重真能推理」，**不需要任何数据**——仓库自带样例视频。

```bash
~/.local/bin/energy-rune-infer
```

不传参数时会自动跑 `samples/clip16.mp4`（102 帧，1280×720，30fps）。

**预期输出**：

```
权重  : /home/<你>/.local/share/energy-rune/models/v19_ring_calibrated_best.pt
设备  : cpu
输出  : /home/<你>/.local/share/energy-rune/runtime/infer/clip16
  30/102 帧
  60/102 帧
  90/102 帧

完成：102 帧，101 帧有检测
  视频: .../runtime/infer/clip16/clip16_annotated.mp4
  统计: .../runtime/infer/clip16/detections.csv
```

**检查产物**：

```bash
ls -lh ~/.local/share/energy-rune/runtime/infer/clip16/
wc -l  ~/.local/share/energy-rune/runtime/infer/clip16/detections.csv
```

| 文件 | 应有内容 |
|---|---|
| `clip16_annotated.mp4` | 约 1.6 MB，H.264 / 1280×720 / 30fps / 3.4 秒 |
| `detections.csv` | **103 行**（表头 + 102 帧），列 `frame,detections,class_0,class_1` |

**参考耗时**：GPU 约 10 秒；CPU 约 1–3 分钟。

**换成自己的素材**：

```bash
energy-rune-infer --source /path/to/your.mp4      # 任意视频
energy-rune-infer --source /path/to/frame.jpg     # 单张图片
energy-rune-infer --source /path/to/dir/          # 目录批量
energy-rune-infer --source your.mp4 --conf 0.4 --weights models/v19_original_best.pt
```

**失败排查**：

| 现象 | 处理 |
|---|---|
| 「无法打开视频」 | 确认 `samples/clip16.mp4` 存在 |
| 「权重不存在」 | 确认 `models/` 下三个 `.pt` 都在 |
| 进程被 OOM kill | 调小 `--batch 2 --imgsz 480` |
| `energy-rune-infer` 命令不存在 | 用完整路径调用：<br>`~/.local/share/energy-rune/.venv/bin/python ~/.local/share/energy-rune/src/infer.py --source ~/.local/share/energy-rune/samples/clip16.mp4` |

> 对照基准：Windows + RTX 5070 上实测为 102 帧 / 9.2 秒 / 101 帧有检测。

## 8. 步骤：收集并回传日志

目标机器通常只有 Linux、没有本地图形界面，所以**不一定需要文件传输**。三种方式，按易用度排序。

### 8.1 方式一：直接在终端汇总（最省事，推荐）

SSH 登录后整段粘贴：

```bash
{
  echo "===== 系统 ====="; cat /etc/os-release; uname -srm; date -Is
  echo "===== Python ====="; python3 -V
  echo "===== 依赖 ====="; ~/.local/share/energy-rune/.venv/bin/python -m pip list 2>/dev/null | head -40
  echo "===== 服务日志 ====="; tail -60 /tmp/er-server.log 2>/dev/null
  echo "===== 环境自检 ====="; ~/.local/bin/energy-rune-check 2>&1
  echo "===== 推理 ====="; ~/.local/bin/energy-rune-infer 2>&1 | tail -25
  echo "===== 产物 ====="; ls -lh ~/.local/share/energy-rune/runtime/infer/clip16/ 2>/dev/null
} 2>&1 | tee ~/er-report.txt
```

屏幕上打印出来的内容**全选复制**即可。`tee` 同时把一份存到 `~/er-report.txt` 备用。

### 8.2 方式二：打包后 scp 拉回本地

Linux 上打包：

```bash
D=~/er-report-$(date +%Y%m%d-%H%M%S); mkdir -p "$D"
cp ~/er-report.txt     "$D/" 2>/dev/null
cp /tmp/er-install.log "$D/" 2>/dev/null
cp /tmp/er-server.log  "$D/" 2>/dev/null
{ cat /etc/os-release; uname -srm; date -Is; python3 -V; git --version;
  nvidia-smi --query-gpu=name,driver_version --format=csv 2>/dev/null || echo "no gpu"; } > "$D/os.txt" 2>&1
~/.local/share/energy-rune/.venv/bin/python -m pip list > "$D/pip-list.txt" 2>&1
tar czf ~/er-report.tar.gz -C ~ "$(basename "$D")"
ls -lh ~/er-report.tar.gz
```

在**本地 Windows** 新开一个 PowerShell（不要进 ssh 会话）拉回来：

```powershell
scp 用户名@服务器地址:~/er-report.tar.gz "$env:USERPROFILE\Desktop\"
```

Windows 自带 OpenSSH 客户端（`C:\Windows\System32\OpenSSH\scp.exe`），无需另装。

### 8.3 方式三：临时文件服务（终端复制乱码时）

```bash
curl -F "file=@$HOME/er-report.txt" https://0x0.st
```

返回一个链接，把链接发回即可。

> ⚠️ 该链接是**公开**的，日志里含用户名和路径。用完及时删除，或优先用方式一。

### 8.4 回传内容清单

| 内容 | 用来判断什么 |
|---|---|
| `install.sh` 的报错 | 是脚本 bug 还是环境问题 |
| `server.log` 末尾 60 行 | 前端为什么没起来 |
| `energy-rune-check` 完整输出 | 依赖与数据状态 |
| `energy-rune-infer` 输出 | 权重能否真正加载 |
| `python3 -V` + 发行版 | 版本兼容性 |
| `pip list` | ultralytics / torch 实际版本 |

**不要**打包整个 `.venv`（几百 MB，全是第三方库，排查用不上）。

### 8.5 可选：配置 SSH 密钥（以后免密）

```bash
# 本地 Windows 上执行一次
ssh-keygen -t ed25519
# 把 C:\Users\<你>\.ssh\id_ed25519.pub 的内容追加到 Linux 的 ~/.ssh/authorized_keys
```

配好后可免密登录，反复取日志时更省事。

---

## 附录 A：一键脚本（自动完成步骤 1–6）

> 该脚本只覆盖环境快照、安装、启动、自检；**推理验证（步骤 7）需另外执行** `energy-rune-infer`。

```bash
curl -fsSL https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/scripts/linux-smoke-test.sh -o /tmp/smoke.sh
bash /tmp/smoke.sh
```

可带参数：`--prefix DIR` `--bin DIR` `--mirror URL` `--port PORT`。
脚本会自动做环境快照、网络探测、安装、版本记录、起服务、自检，并在 `~/energy-rune-test-<时间戳>/` 留完整日志。

### 脚本全文（若目标机访问不到 raw，可直接复制存为 `smoke.sh`）

```bash
#!/usr/bin/env bash
# Energy Rune YOLO —— Linux 冒烟测试
#
# 在干净的 Linux 上验证「一键安装 + 启动 + 自检」整条链路，
# 并把全过程写进一个日志目录，方便把结果发回来。
#
# 用法：
#   bash linux-smoke-test.sh
#   bash linux-smoke-test.sh --prefix /opt/energy-rune
#   bash linux-smoke-test.sh --mirror https://pypi.tuna.tsinghua.edu.cn/simple
#
# 说明：脚本不使用 set -e，出错会继续采集信息，最后统一报告。
set -uo pipefail

REPO_RAW="https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/install.sh"
PREFIX="${HOME}/.local/share/energy-rune"
BIN_DIR="${HOME}/.local/bin"
MIRROR=""
PORT=8765

usage() {
    cat <<'USAGE'
用法: bash linux-smoke-test.sh [选项]

  --prefix=DIR   安装目录（默认 ~/.local/share/energy-rune）
  --bin=DIR      命令目录（默认 ~/.local/bin）
  --mirror=URL   pip 镜像，例如 https://pypi.tuna.tsinghua.edu.cn/simple
  --port=PORT    测试端口（默认 8765）
  -h, --help     显示帮助
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix=*) PREFIX="${1#*=}"; shift ;;
        --prefix)   PREFIX="${2:?}"; shift 2 ;;
        --bin=*)    BIN_DIR="${1#*=}"; shift ;;
        --mirror=*) MIRROR="${1#*=}"; shift ;;
        --port=*)   PORT="${1#*=}"; shift ;;
        -h|--help)  usage; exit 0 ;;
        *)          echo "未知参数: $1"; usage; exit 2 ;;
    esac
done

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${HOME}/energy-rune-test-${STAMP}"
mkdir -p "$OUT" || { echo "无法创建日志目录 $OUT"; exit 1; }
LOG="${OUT}/transcript.log"

# 同时输出到屏幕和日志
if [ "${BASH_VERSINFO[0]:-0}" -ge 4 ]; then
    exec > >(tee -a "$LOG") 2>&1
else
    exec >>"$LOG" 2>&1
fi

PASS=0
FAIL=0
ok()  { PASS=$((PASS + 1)); printf '  [PASS] %s\n' "$*"; }
bad() { FAIL=$((FAIL + 1)); printf '  [FAIL] %s\n' "$*"; }
say() { printf '\n===== %s =====\n' "$*"; }

say "环境快照"
echo "时间   : $(date -Is 2>/dev/null || date)"
if [ -r /etc/os-release ]; then
    . /etc/os-release 2>/dev/null
    echo "发行版 : ${PRETTY_NAME:-未知}"
fi
echo "内核   : $(uname -sr)"
echo "架构   : $(uname -m)"
echo "Python : $(python3 -V 2>&1 || echo '未安装')"
echo "Git    : $(git --version 2>&1 || echo '未安装')"
echo "磁盘   : $(df -h "$HOME" 2>/dev/null | tail -n 1 | awk '{print $4" 可用 / "$2" 总"}')"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
else
    echo "GPU    : 无 NVIDIA（将使用 CPU）"
fi

say "网络连通性（各 12 秒超时）"
for url in https://github.com https://raw.githubusercontent.com https://pypi.org; do
    code="$(curl -s -o /dev/null -m 12 -w '%{http_code}' "$url" 2>/dev/null || echo 000)"
    echo "  ${url} -> ${code}"
    [ "$code" = "000" ] && bad "无法访问 ${url}"
done

say "下载 install.sh"
INSTALLER="${OUT}/install.sh"
if curl -fsSL -m 60 "$REPO_RAW" -o "$INSTALLER"; then
    ok "下载成功（$(wc -c <"$INSTALLER") 字节）"
else
    bad "下载失败，后续步骤无法进行"
    echo "日志目录: $OUT"
    exit 1
fi

say "执行安装（首次约 5-15 分钟，取决于网络）"
if [ -n "$MIRROR" ]; then
    export PIP_INDEX_URL="$MIRROR"
    echo "pip 镜像: $MIRROR"
fi
START=$(date +%s)
if bash "$INSTALLER" --prefix "$PREFIX" --bin "$BIN_DIR"; then
    ok "安装脚本退出码 0（耗时 $(( $(date +%s) - START )) 秒）"
else
    bad "安装脚本非 0 退出（耗时 $(( $(date +%s) - START )) 秒）"
fi

say "已安装的关键包版本"
VENV_PY="${PREFIX}/.venv/bin/python"
if [ -x "$VENV_PY" ]; then
    "$VENV_PY" - <<'PY'
try:
    import ultralytics, torch
    print(f"  ultralytics {ultralytics.__version__}")
    print(f"  torch       {torch.__version__}  CUDA={torch.cuda.is_available()}")
except Exception as exc:
    print(f"  导入失败: {exc}")
PY
else
    bad "虚拟环境不存在: $VENV_PY"
fi

say "启动训练台并访问首页"
RUN_BIN="${BIN_DIR}/energy-rune"
if [ -x "$RUN_BIN" ]; then
    "$RUN_BIN" --port "$PORT" > "${OUT}/server.log" 2>&1 &
    SRV=$!
    CODE=000
    for _ in $(seq 1 30); do
        CODE="$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:${PORT}/" 2>/dev/null || echo 000)"
        [ "$CODE" = "200" ] && break
        sleep 1
    done
    if [ "$CODE" = "200" ]; then
        ok "首页返回 200"
        curl -s -m 5 "http://127.0.0.1:${PORT}/api/state" -o "${OUT}/state.json" 2>/dev/null || true
    else
        bad "首页返回 ${CODE}（服务日志见 ${OUT}/server.log）"
    fi
    kill "$SRV" 2>/dev/null
    wait "$SRV" 2>/dev/null
else
    bad "启动器不存在: $RUN_BIN"
fi

say "环境自检"
CHECK_BIN="${BIN_DIR}/energy-rune-check"
if [ -x "$CHECK_BIN" ]; then
    "$CHECK_BIN" > "${OUT}/check.log" 2>&1
    RC=$?
    sed 's/^/  /' "${OUT}/check.log"
    case "$RC" in
        0) ok "自检退出码 0（数据齐全）" ;;
        1) ok "自检退出码 1（缺数据，这是预期结果，不代表安装失败）" ;;
        *) bad "自检异常退出码 ${RC}" ;;
    esac
else
    bad "自检命令不存在: $CHECK_BIN"
fi

say "结果"
echo "  PASS = ${PASS}"
echo "  FAIL = ${FAIL}"
echo "  日志目录: ${OUT}"
echo
echo "  把整个目录打包发回即可（体积很小，不含依赖）:"
echo "    tar czf ~/energy-rune-test-${STAMP}.tar.gz -C ${HOME} energy-rune-test-${STAMP}"

[ "$FAIL" -eq 0 ] && exit 0 || exit 1
```

---

## 附录 B：判定表

| 检查项 | 预期 | 不符意味着 |
|---|---|---|
| `install.sh` 退出码 | `0`，打印「安装完成」 | 安装脚本 bug，或网络/权限问题 |
| `~/.local/bin/energy-rune` | 存在且可执行 | 启动器写入失败 |
| 首页 `GET /` | `200` | 服务没起来，查 `server.log` |
| `energy-rune-check` 退出码 | **`1`** | ⚠️ 1 是正确的；`0` 说明碰巧有数据 |
| `energy-rune-infer` | 生成 `*_annotated.mp4` + `detections.csv` | 权重损坏或依赖缺失 |
| ultralytics import | 正常 | 版本与 `.pt` 权重不兼容会在这里暴露 |
| torch | CPU 版可用即可 | 有 GPU 时应显示 `CUDA: True` |

---

## 附录 C：故障排查

### C1. `python3 -m venv` 失败 / `ensurepip is not available`
```bash
sudo apt install python3-venv
```

### C2. pip 下载卡住 / 超时
```bash
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash /tmp/er-install.sh
```
若上次装了一半，先清干净：`rm -rf ~/.local/share/energy-rune`

### C3. 访问 raw.githubusercontent.com 失败
配代理：
```bash
export https_proxy=http://<代理地址>:<端口>
export http_proxy=http://<代理地址>:<端口>
```
或者在能上网的机器上把仓库整个拷过去，用本地模式安装：
```bash
bash install.sh          # 不需要 git，也不需要访问 GitHub
```

### C4. 首页 200 但浏览器打不开
服务只绑 `127.0.0.1`，用 SSH 隧道（见步骤 5）。

### C5. 权重加载报版本不兼容
```bash
~/.local/share/energy-rune/.venv/bin/python -m pip install -U ultralytics
```

### C6. 端口被占用
```bash
~/.local/bin/energy-rune --port 9000
```

---

## 附录 D：卸载与回滚

```bash
bash ~/.local/share/energy-rune/install.sh --uninstall
rm -rf ~/.local/share/energy-rune ~/.local/bin/energy-rune ~/.local/bin/energy-rune-check
```

---

## 附录 E：数据与配置项

装好之后不配数据也能启动前端，但训练/重建数据集需要数据：

```bash
export ENERGY_RUNE_HOME=/data/energy_rune
```

```
$ENERGY_RUNE_HOME/
├── frames2/                  # 2131 张原始帧（*.jpg）
├── raw/                      # 16 段原始视频（01_*.mp4 ... 16_*.mp4）
├── labels_original.zip       # 原始标注包
├── yolo_pose2_aligned/       # 双关键点数据集（含 data.yaml）
└── weights/yolo26n.pt        # 通用预训练权重
```

其他可覆盖项（优先级：环境变量 > `project.json` > 平台默认值）：

| 环境变量 | 含义 |
|---|---|
| `ENERGY_RUNE_HOME` | 数据根目录 |
| `ENERGY_RUNE_FRAMES` | 原始帧目录 |
| `ENERGY_RUNE_RAW_VIDEOS` | 原始视频目录 |
| `ENERGY_RUNE_LABELS_ZIP` | 标注压缩包 |
| `ENERGY_RUNE_LEGACY_POSE_DATASET` | 双关键点数据集 |
| `ENERGY_RUNE_AMP_CHECK_WEIGHTS` | 通用预训练权重 |
| `ENERGY_RUNE_DEVICE` | 计算设备，`0` 或 `cpu`，默认自动 |

> Linux 上 `project.json` 里的 Windows 盘符路径（`D:/...`）会被**自动忽略**，回退到上表默认值，所以 clone 下来即可运行。
