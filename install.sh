#!/usr/bin/env bash
# Energy Rune YOLO —— Linux 一键安装脚本
#
#   本地仓库运行：   bash install.sh
#   远程一行安装：   curl -fsSL https://raw.githubusercontent.com/<user>/energy-rune-yolo/main/install.sh | bash
#
# 环境变量：
#   ENERGY_RUNE_REPO     仓库地址（远程安装时用）
#   ENERGY_RUNE_BRANCH   分支，默认 main
#   ENERGY_RUNE_PREFIX   安装目录，默认 ~/.local/share/energy-rune
#   ENERGY_RUNE_BIN      可执行文件目录，默认 ~/.local/bin
#   PYTHON               解释器，默认 python3
set -euo pipefail

REPO_URL="${ENERGY_RUNE_REPO:-https://github.com/BeInBlackHole/energy-rune-yolo.git}"
BRANCH="${ENERGY_RUNE_BRANCH:-main}"
PREFIX="${ENERGY_RUNE_PREFIX:-$HOME/.local/share/energy-rune}"
BIN_DIR="${ENERGY_RUNE_BIN:-$HOME/.local/bin}"
PYTHON="${PYTHON:-python3}"
DO_UNINSTALL=0

usage() {
    cat <<'USAGE'
用法: bash install.sh [选项]

  --prefix=DIR   安装目录，默认 ~/.local/share/energy-rune
  --bin=DIR      可执行文件目录，默认 ~/.local/bin
  --uninstall    卸载（删除虚拟环境、安装目录与命令）
  -h, --help     显示本帮助

环境变量: ENERGY_RUNE_REPO / ENERGY_RUNE_BRANCH / ENERGY_RUNE_PREFIX
          ENERGY_RUNE_BIN / PYTHON
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix=*)   PREFIX="${1#*=}"; shift ;;
        --prefix)     PREFIX="${2:?--prefix 需要参数}"; shift 2 ;;
        --bin=*)      BIN_DIR="${1#*=}"; shift ;;
        --bin)        BIN_DIR="${2:?--bin 需要参数}"; shift 2 ;;
        --uninstall)  DO_UNINSTALL=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "未知参数: $1" >&2; usage; exit 2 ;;
    esac
done

die() { echo "错误: $*" >&2; exit 1; }

case "$PREFIX" in
    ""|"/"|"$HOME") die "拒绝使用可疑的安装目录: '$PREFIX'" ;;
esac

# --- 定位源码目录（卸载时也要用）---------------------------------------
SELF="${BASH_SOURCE[0]:-}"
SOURCE_DIR=""
if [[ -n "$SELF" && -f "$SELF" ]]; then
    SOURCE_DIR="$(cd "$(dirname "$SELF")" && pwd)"
fi
IS_LOCAL=0
if [[ -n "$SOURCE_DIR" && -f "$SOURCE_DIR/frontend/server.py" ]]; then
    IS_LOCAL=1
fi

# --- 是否需要用 sudo 装系统包 ------------------------------------------
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
    fi
fi

# --- 卸载 ---------------------------------------------------------------
if [[ "$DO_UNINSTALL" -eq 1 ]]; then
    rm -f "$BIN_DIR/energy-rune" "$BIN_DIR/energy-rune-check" "$BIN_DIR/energy-rune-infer"
    if [[ "$IS_LOCAL" -eq 1 && -d "$SOURCE_DIR/.venv" ]]; then
        rm -rf "$SOURCE_DIR/.venv"
        echo "已删除虚拟环境: $SOURCE_DIR/.venv"
    fi
    if [[ -d "$PREFIX" && "$PREFIX" != "$SOURCE_DIR" ]]; then
        rm -rf "$PREFIX"
        echo "已删除安装目录: $PREFIX"
    fi
    echo "卸载完成。"
    exit 0
fi

# --- 中文字体（视频标题渲染需要）---------------------------------------
install_cjk_fonts() {
    [ "$(uname -s)" = "Linux" ] || return 0
    command -v fc-list >/dev/null 2>&1 || return 0
    if fc-list :lang=zh 2>/dev/null | head -n 1 | grep -q .; then
        echo "==> 中文字体已存在，跳过"
        return 0
    fi
    echo "==> 安装中文字体 fonts-noto-cjk（缺失时视频标题会退化为方框）"
    # shellcheck disable=SC2086
    if command -v apt-get >/dev/null 2>&1; then
        $SUDO apt-get update -qq && $SUDO apt-get install -y fonts-noto-cjk
    elif command -v dnf >/dev/null 2>&1; then
        $SUDO dnf install -y google-noto-sans-cjk-fonts
    elif command -v pacman >/dev/null 2>&1; then
        $SUDO pacman -S --noconfirm noto-fonts-cjk
    else
        echo "    未识别的包管理器，请手动安装 Noto Sans CJK"
        return 0
    fi || echo "    字体安装失败（不影响推理），可稍后手动安装 fonts-noto-cjk"
}

# --- 准备源码 -----------------------------------------------------------
if [[ "$IS_LOCAL" -eq 1 ]]; then
    APP_DIR="$SOURCE_DIR"
    echo "==> 使用当前仓库: $APP_DIR"
else
    command -v git >/dev/null 2>&1 || die "远程安装需要 git，请先安装（apt install git）"
    APP_DIR="$PREFIX"
    echo "==> 克隆 $REPO_URL ($BRANCH) 到 $APP_DIR"
    rm -rf "$APP_DIR"
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

install_cjk_fonts

# --- Python ------------------------------------------------------------
command -v "$PYTHON" >/dev/null 2>&1 || die "未找到 $PYTHON，请先安装 Python 3.9+（apt install python3 python3-venv）"
"$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)' \
    || die "需要 Python 3.9 及以上，当前: $("$PYTHON" -V 2>&1)"

VENV="$APP_DIR/.venv"
if [[ -d "$VENV" ]]; then
    echo "==> 复用已有虚拟环境: $VENV"
else
    echo "==> 创建虚拟环境: $VENV"
    "$PYTHON" -m venv "$VENV" 2>/dev/null \
        || die "创建 venv 失败，可能缺少 python3-venv（apt install python3-venv）"
fi

echo "==> 安装依赖（首次会下载 PyTorch，约 1-2 GB，请耐心等待）"
"$VENV/bin/python" -m pip install --upgrade pip --quiet
"$VENV/bin/python" -m pip install -r "$APP_DIR/requirements.txt"

# --- 启动器 ------------------------------------------------------------
mkdir -p "$BIN_DIR"

cat > "$BIN_DIR/energy-rune" <<EOF
#!/usr/bin/env bash
exec "$VENV/bin/python" "$APP_DIR/frontend/server.py" "\$@"
EOF

cat > "$BIN_DIR/energy-rune-check" <<EOF
#!/usr/bin/env bash
exec "$VENV/bin/python" "$APP_DIR/src/check_environment.py" "\$@"
EOF

# 不带参数时，默认跑随仓库附带的样例视频，装完即可看到效果
cat > "$BIN_DIR/energy-rune-infer" <<EOF
#!/usr/bin/env bash
if [ \$# -eq 0 ]; then
    set -- --source "$APP_DIR/samples/clip16.mp4"
fi
exec "$VENV/bin/python" "$APP_DIR/src/infer.py" "\$@"
EOF

chmod +x "$BIN_DIR/energy-rune" "$BIN_DIR/energy-rune-check" "$BIN_DIR/energy-rune-infer"

# --- 自检 --------------------------------------------------------------
echo "==> 校验依赖"
"$VENV/bin/python" - <<PY
import sys
sys.path.insert(0, r"$APP_DIR/src")
import numpy, cv2, PIL, ultralytics, imageio_ffmpeg  # noqa: F401
import project
print("  依赖 OK")
print("  ultralytics", ultralytics.__version__, "| torch", __import__("torch").__version__)
print("  计算设备:", project.device())
print("  数据根目录:", project.dataset_root())
missing = project.missing_inputs()
if missing:
    print("  待补齐的输入:")
    for key, path in missing:
        print(f"    - {key}: {path}")
else:
    print("  数据输入齐全")
PY

cat <<EOF

安装完成。

  启动前端训练台：  $BIN_DIR/energy-rune --port 8765
  打开浏览器访问：  http://127.0.0.1:8765/
  跑样例视频推理：  $BIN_DIR/energy-rune-infer
  环境自检：        $BIN_DIR/energy-rune-check
  卸载：            bash $APP_DIR/install.sh --uninstall

若 $BIN_DIR 不在 PATH 中，把它加进去：
  echo 'export PATH="\$HOME/.local/bin:\$PATH"' >> ~/.bashrc && source ~/.bashrc

数据不在仓库内。准备数据后设置一次即可：
  export ENERGY_RUNE_HOME=/path/to/energy_rune
  # 目录结构：frames2/  raw/  labels_original.zip  yolo_pose2_aligned/  weights/yolo26n.pt
EOF
