# 在 WSL 里用 T3 Code 维护项目

## 首次迁移

在日常使用的 WSL 用户终端运行，不要用 root 运行项目。以下命令默认 Windows C 盘挂载在 `/mnt/c`。

```bash
python3 /mnt/c/Users/12458/Documents/Codex/2026-12-14/wo-x/outputs/MNN-Lookahead/scripts/wsl.py
```

默认项目目录为 `~/projects/MNN-Lookahead`。脚本克隆已提交的本地 Git bundle、校验复制模型、读取 Windows 上已下载的 MNN 固定版本源码，在 Linux 目录编译、执行策略单测和 token 长度回归。已有不同的仓库或修改过的目标不会被覆盖。可加 `--dest "$HOME/src/MNN-Lookahead"` 更改路径，加 `--no-build` 先只迁移。只需要 CPU，不需要 CUDA 或 Windows 编译器。资源紧张时用 `-j 2`。

如果缺工具，在 Ubuntu 或 Debian 的 WSL 里按需安装。建议 Python 3.10+，CMake 3.x 和 Ninja。

```bash
sudo apt update
sudo apt install -y git python3 build-essential cmake ninja-build
```

首次迁移命令可在主目录尚未改动时重跑。若已修改项目，请直接在 Linux 项目内使用下面的日常命令。Windows 副本只作为迁移来源，后续提交不会自动同步回 Windows。本项目没有默认远端。

## T3 Code

在 Windows 桌面版的设置中找 WSL backend，选择和上面相同的发行版。可选 Run both backends 保留两个环境。在 Add Project 里选 WSL 环境，用下面的 pwd 输出作为项目地址。Agent 所需的 CLI 和登录状态在这个 WSL 发行版中单独检查。

```bash
cd ~/projects/MNN-Lookahead
pwd
uname -s
git status -sb
command -v codex
```


## 日常命令

```bash
python3 scripts/wsl.py test
python3 scripts/wsl.py build -j 4
python3 scripts/wsl.py bench --profile normal --reps 1
python3 scripts/wsl.py bench --profile block --reps 3
```

test 只编译策略单测。build 与 bench 使用本 worktree 独立的源码和构建目录，第一次会从 Linux 主目录克隆 MNN 的本地 Git 历史，后续增量编译。bench 从主目录读取模型，将数据写入当前 worktree 下的新 runs 子目录。不同 Agent 可以同时编辑代码，测量时请串行运行并暂停其他编译。若基准返回 2 且显示 mismatches，请看原始输出，不要删除差异。Android 真机测量是另一个环节。

[T3 Code 安装与 WSL 支持](https://t3.codes/docs/install) · [线程和 worktree](https://t3.codes/docs/thread-sidebar)
