# i5H PPO 代码与原始日志

## 代码入口

| 工作 | 入口 |
| --- | --- |
| 标称模型、固定墙、随机墙与放大墙配对 | [固定墙环境](i5h_reach_wall.py) · [配对墙环境](i5h_random_wall.py) |
| PPO 训练和检查点回读 | [训练](train_i5h_ppo.py) · [统一评估](evaluate_i5h_ppo_study.py) |
| 两张正文图 | [结果对照图脚本](plot_i5h_avoidance_study.py) · [轨迹回放](record_i5h_wall_traces.py) · [固定墙诊断图脚本](plot_i5h_ppo_failure.py) |
| 实机静止关节只读采集与模型核验 | [ROS 2 采集](run_i5h_ros2.py) · [MuJoCo 模型核验](check_i5h_mujoco.py) |

## 原始证据

每组 PPO 运行目录包含 `eval.json`、`run.json`、监视器 CSV、策略权重和观测归一化参数。放大墙采用同批随机墙场景的配对几何，并使用随机墙权重直接评估。

| 正文内容 | 原始文件 |
| --- | --- |
| 固定墙 PPO · 种子 11 · 65,536 步 | [运行目录](logs/i5h-ppo-full-study-v1/fixed-seed11-65536/) · [逐回合结果](logs/i5h-ppo-full-study-v1/fixed-seed11-65536/eval.json) |
| 固定墙训练起点课程 · 种子 11 · 65,536 步 | [运行目录](logs/i5h-ppo-curriculum-v1/fixed-seed11-65536/) · [逐回合结果](logs/i5h-ppo-curriculum-v1/fixed-seed11-65536/eval.json) |
| 随机墙和配对放大墙 · 两个种子各 65,536 步 | [种子 11](logs/i5h-ppo-full-study-v1/random-seed11-65536/eval.json) · [种子 29](logs/i5h-ppo-full-study-v1/random-seed29-65536-recovered/eval.json) |
| 规划、已知路点和固定墙逐步回放 | [对照结果](logs/i5h-ppo-full-study-v1/classical-and-oracle-baselines.json) · [轨迹明细](logs/i5h-ppo-curriculum-v1/matched-directions-trace-seed1000/traces.jsonl) |
| i5H 真机静态关节、控制器 TCP 与运动学对照 | [ROS 2 原始记录](logs/2026-12-05-i5h-d435i-sync-01/robot/capture/rosbag/) · [逐行关节](logs/2026-12-05-i5h-d435i-sync-01/robot/capture/i5h.jsonl) · [回读核验](logs/2026-12-05-i5h-d435i-sync-01/robot/verification.json) · [静态模型对照](logs/2026-12-05-i5h-static-fk-comparison.md) |

## 用现有运行重建两张图

在项目目录使用 Python 3.10 或 3.11。图可以从现有日志重绘。复跑仿真另需用 [模型获取脚本](fetch_i5h_assets.py) 下载固定版本的官方 URDF 和碰撞网格。脚本会核对 SHA-256。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-ppo.txt
python -B fetch_i5h_assets.py --out models
```

命令将图写入新的目录。可通过 `I5H_PYTHON` 指定现有环境。

```bash
py="${I5H_PYTHON:-.venv/bin/python}"
run_root="logs/reproduce-$(date +%Y%m%d-%H%M%S)"
study="logs/i5h-ppo-full-study-v1"
trace="logs/i5h-ppo-curriculum-v1/matched-directions-trace-seed1000"
mkdir "$run_root"
"$py" -B plot_i5h_avoidance_study.py --ppo-study "$study" \
  --random-seed29 "$study/random-seed29-65536-recovered/eval.json" \
  --out "$run_root/figures"
"$py" -B plot_i5h_ppo_failure.py --trace "$trace" \
  --out "$run_root/figures/i5h-ppo-fixed-wall-diagnostics"
```

## 用相同设置复跑训练与评估

仿真入口使用仓库内的执行和评估实现，默认从 `models/` 读取厂商文件，也可用 `AUBO_MODELS_DIR` 指定校验通过的模型目录。官方 URDF 哈希、训练参数和评估种子见各运行的 `run.json`。以下是留存的复现配置。

```bash
"$py" -B train_i5h_ppo.py --task wall --timesteps 65536 --seed 11 \
  --eval-seed 1000 --eval-episodes 12 --out "$run_root/fixed-seed11-65536"
"$py" -B train_i5h_ppo.py --task wall --curriculum detour-start --timesteps 65536 --seed 11 \
  --eval-seed 1000 --eval-episodes 12 --out "$run_root/curriculum-seed11-65536"
for seed in 11 29; do
  "$py" -B train_i5h_ppo.py --task wall_rand --timesteps 65536 --seed "$seed" \
    --eval-seed 1000 --eval-episodes 12 --out "$run_root/random-seed${seed}-65536"
done
"$py" -B evaluate_i5h_ppo_study.py --classical --include-planner --seed 1000 --episodes 12 \
  --out "$run_root/classical-and-oracle-baselines.json"
```

## 实机与论文 PDF

阅读已保存的静止结果只需上面的日志。现场复采需要 ROS 2 Humble 和厂商 Python SDK，机械臂静止时可使用 `python3 -B run_i5h_ros2.py --no-view` 从指定控制器只读录包。

在 Windows 安装 Edge，在指定 WSL 发行版安装 Pandoc，然后运行 `./build_i5h_pdf.ps1 -Distro <发行版名称>`。 [论文源稿](i5h-paper-results-draft.md) · [打印样式](paper-layout.css)
