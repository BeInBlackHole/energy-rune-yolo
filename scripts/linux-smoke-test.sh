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
