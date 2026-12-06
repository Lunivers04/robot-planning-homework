# 移动机器人课程作业 2

本项目用标准 A* 规划三维圆柱环境中的无碰撞路径，并生成通过全部路径点的五次 Bézier 轨迹。默认运行种子为 131 的 115 柱随机森林。

## 运行

在本目录使用 Python 3.10 或更高版本。

```sh
python -m pip install "numpy>=1.24" "scipy>=1.10" "matplotlib>=3.7"
python main.py
```

程序会同时打开三维路径与完整俯视图，以及 x、y、z 三轴轨迹图。无图形界面时可直接输出这两张图。

```sh
python main.py --no-show --save-dir figures
```

## 文件

- `main.py` 为仿真入口。`flight_environment.py`、`path_planner.py`、`trajectory_generator.py` 分别实现地图、路径搜索和轨迹生成。
- `benchmark.py` 用于复现报告中的单圆柱、随机地图和轨迹对照实验，可通过 `--output-dir` 指定实验输出位置。
- [实践报告](实践报告.pdf) 与 [结果图](figures/)。
