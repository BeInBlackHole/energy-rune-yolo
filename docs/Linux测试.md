# 在 Linux 上测试本仓库

目标：在一台**干净的 Linux** 上验证「一键安装 → 启动 → 自检 → 推理」是否真的可用，并把结果带回来。

数据不需要准备——没有数据也能装、也能起前端，只是训练相关功能不可用。

---

## 一、最快版（四次粘贴）

```bash
# 1) 安装（首次 5-15 分钟，会下载 PyTorch）
curl -fsSL https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/install.sh | bash
```

```bash
# 2) 启动并访问首页（另开一个终端）
~/.local/bin/energy-rune --port 8765 &
sleep 8
curl -s -o /dev/null -w "首页状态码: %{http_code}\n" http://127.0.0.1:8765/
```

```bash
# 3) 环境自检
~/.local/bin/energy-rune-check; echo "退出码: $?"
```

```bash
# 4) 用样例视频验证推理（不需要数据集）
~/.local/bin/energy-rune-infer
ls -lh ~/.local/share/energy-rune/runtime/infer/clip16/
```

预期末尾出现：

```
完成：102 帧，101 帧有检测
  视频: .../clip16_annotated.mp4
  统计: .../detections.csv
```

跑完把这四条命令的**完整输出**发回来即可。

> 国内网络建议加镜像，否则 PyPI 可能很慢或超时：
> ```bash
> curl -fsSL https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/install.sh -o /tmp/er.sh
> PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash /tmp/er.sh
> ```

---

## 二、完整版（自动收集诊断信息）

仓库里的 `scripts/linux-smoke-test.sh` 会依次做：环境快照 → 网络探测 → 安装 → 版本记录 →
起服务并访问首页 → 自检 → 汇总，全过程写入 `~/energy-rune-test-<时间戳>/`。

```bash
curl -fsSL https://raw.githubusercontent.com/BeInBlackHole/energy-rune-yolo/main/scripts/linux-smoke-test.sh -o /tmp/smoke.sh
bash /tmp/smoke.sh
```

带参数：

```bash
bash /tmp/smoke.sh --prefix /opt/energy-rune --port 9000 \
                   --mirror https://pypi.tuna.tsinghua.edu.cn/simple
```

结束后会提示打包命令，把那个 `.tar.gz` 发回来即可（只有几十 KB，不含依赖）。

---

## 三、判定表

| 检查项 | 预期 | 不符合时说明什么 |
|---|---|---|
| `install.sh` 退出码 | `0`，末尾打印「安装完成」 | 安装脚本有 bug，或网络/权限问题 |
| `~/.local/bin/energy-rune` | 存在且可执行 | 启动器写入失败，`~/.local/bin` 权限问题 |
| 首页 GET `/` | `200` | 服务没起来，看 `server.log` |
| `energy-rune-check` 退出码 | **`1`** | **这是预期值**：没有数据 → 返回 1 并列出缺失项。<br>`0` 反而说明你机器上恰好有数据。 |
| ultralytics 版本 | 能正常 `import` | 版本与 `.pt` 权重不兼容会在这里暴露 |
| torch | CPU 版也能跑 | 有 GPU 时 `CUDA=True` |
| `energy-rune-infer` | 生成 `*_annotated.mp4` + 103 行 CSV | 权重损坏或依赖缺失 |

**重点：自检退出码 1 不是失败。** 它表示「依赖都装好了，但缺数据集」，这正是干净机器上的正确结果。

---

## 四、常见失败与对策

### 1. `python3 -m venv` 失败 / `ensurepip is not available`
缺 venv 模块：

```bash
sudo apt install python3-venv     # Debian/Ubuntu
sudo dnf install python3-devel    # Fedora
```

### 2. pip 下载卡住或超时
用镜像：

```bash
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash /tmp/er.sh
```

已有安装目录残留也可以先清掉再重试：`rm -rf ~/.local/share/energy-rune`。

### 3. `curl` 访问 raw.githubusercontent.com 失败
如果这台机器走代理：

```bash
export https_proxy=http://<代理地址>:<端口>
export http_proxy=http://<代理地址>:<端口>
```

或者先在能上网的机器上下载 `install.sh` 和整个仓库，再拷过去用 `bash install.sh`（本地模式，不需要 git clone）。

### 4. 首页 200 但浏览器打不开
服务只监听 `127.0.0.1`。无头服务器请开隧道：

```bash
ssh -L 8765:127.0.0.1:8765 用户名@服务器地址
# 然后本机浏览器访问 http://127.0.0.1:8765/
```

### 5. 权重加载报版本不兼容
`ultralytics` 版本漂移导致。升级后重试：

```bash
~/.local/share/energy-rune/.venv/bin/python -m pip install -U ultralytics
```

### 6. 想彻底回滚

```bash
bash ~/.local/share/energy-rune/install.sh --uninstall
rm -rf ~/.local/share/energy-rune ~/.local/bin/energy-rune ~/.local/bin/energy-rune-check
```

---

## 五、测试完想真正用起来

没有数据时能做的只有「启动前端界面」。要跑推理或训练，需要准备数据集并设置一次环境变量：

```bash
export ENERGY_RUNE_HOME=/data/energy_rune
```

目录结构见 README 的「准备数据」一节：

```
$ENERGY_RUNE_HOME/
├── frames2/                  # 2131 张原始帧
├── raw/                      # 16 段原始视频 01_*.mp4 ... 16_*.mp4
├── labels_original.zip       # 原始标注包
├── yolo_pose2_aligned/       # 双关键点数据集（含 data.yaml）
└── weights/yolo26n.pt        # 通用预训练权重
```
