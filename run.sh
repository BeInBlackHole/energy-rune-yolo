#!/usr/bin/env bash
# 启动浏览器训练台（不写系统配置，不依赖 install.sh）
#
#   ./run.sh              # 默认端口 8765
#   ./run.sh --port 9000  # 指定端口
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -x "$DIR/.venv/bin/python" ]]; then
    PYTHON="$DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    echo "未找到可用的 Python，请先运行 bash install.sh" >&2
    exit 1
fi

exec "$PYTHON" "$DIR/frontend/server.py" "$@"
