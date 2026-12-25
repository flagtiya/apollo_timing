# APOLLO-Timing 0.8.5

[English](README.md) | 中文 · [双星计时论文](https://doi.org/10.3847/2041-8213/aec9fb) · [引用格式](#引用)

两次观测相隔数月，怎样判断脉冲星在这段时间里转了多少圈？这就是脉冲星计时中的**相位连接**问题。APOLLO-Timing 读取初始计时模型（`.par`）和脉冲到达时间（TOA，存于 `.tim`），搜索能解释各次观测的整周数，再拟合自转、位置和轨道参数。若几种脉冲编号都能解释数据，程序会保留备选解。计时残差小，本身并不能证明整周数正确。

## 安装

APOLLO-Timing 0.8.5 需要 Python 3.11 或更高版本，支持 Linux 和 WSL。任选以下一种方式安装即可。

如果下载的是 `apollo_timing-main.zip`，请先解压，再进入包含 `pyproject.toml` 的 `apollo_timing-main` 目录。如果用 Git 克隆了仓库，请在仓库根目录运行安装命令。

### 用 pip 从源码安装

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
apollo-timing --version
```

`python -m pip install .` 末尾的 `.` 表示当前目录，不能省略。pip 会从该目录安装 APOLLO-Timing，安装依赖包时仍可能需要联网。

### Conda 安装

Conda 会创建 Python 3.11 环境，并调用 pip 从当前目录安装 APOLLO-Timing。

```bash
conda env create -f environment.yml
conda activate apollo-timing
apollo-timing --version
```

### Docker 安装

在源码仓库根目录构建并检查镜像：

```bash
docker build -t apollo-timing:0.8.5 .
docker run --rm apollo-timing:0.8.5 --version
```

运行本地数据时，将输入目录以只读方式挂载，并为结果指定可写目录。若使用本地星历或台站钟差文件，也需挂载相应目录，并在命令中加入 `--ephem-dir` 或 `--clock-dir`：

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/data:ro" \
  -v "$HOME/apollo-runs:/runs" \
  apollo-timing:0.8.5 \
  --par /data/source.par --tim /data/observations.tim --output /runs/source
```

### 开发安装

在源码仓库根目录运行：

```bash
python -m pip install -e '.[test]'
PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider
```

准备好太阳系星历和台站钟差文件后，给出自己的 PAR 和 TIM 文件即可开始搜索。每个新任务请使用单独的输出目录。

```bash
apollo-timing --par source.par --tim observations.tim \
  --output "$HOME/apollo-runs/source"
```

如果已知是孤立脉冲星或双星系统中的脉冲星，可分别指定 `single` 或 `binary`：

```bash
apollo-timing --source-type single \
  --par single.par --tim observations.tim \
  --output "$HOME/apollo-runs/single"

apollo-timing --source-type binary \
  --par binary.par --tim observations.tim \
  --output "$HOME/apollo-runs/binary"
```

## 怎样判断结果

先看 `run_summary.json` 的运行状态，再看 `certification.json` 中候选解是否通过检验。仅凭目录中有 `solution.par`，不能判断相位连接成功。

| 文件 | 读什么 |
| --- | --- |
| `solution.par`、`solution.tim` | 配套使用的计时模型和带脉冲编号的到达时间表 |
| `residuals.csv`、`residuals.png` | 到达时间观测值与模型预报值之差，以及残差随时间的变化 |
| `candidate_portfolio.json` | 除首选解外，还保留了哪些候选解 |
| `observation_plan/` | 若现有观测不能区分候选解，哪些时段值得补测 |

**复核已有解**时，使用 `evaluate`：保持模型参数和脉冲编号不变，只计算拟合统计量。**加入新观测**时，使用 `update`，分别提供原有和新增的到达时间表：

```bash
apollo-timing --task evaluate \
  --par solution.par --tim solution.tim \
  --output "$HOME/apollo-runs/evaluate"
```

```bash
apollo-timing --task update \
  --par previous.par --tim historical.tim --update-tim new.tim \
  --output "$HOME/apollo-runs/update"
```

**中断后续算**：输入文件、参数设置和所用资源均未改变时，在原命令后加 `--resume`。双星搜索从检查点格式第 18 版起保留两种可能不同的初值：观测时段内的参考脉冲编号，以及按搜索起点估计的编号。程序分别固定编号再拟合，不为各时段另加相位跳变，也不保证找全所有整周数。旧格式的检查点不能续算；升级时请换用新目录，原结果不受影响。

```bash
apollo-timing --par source.par --tim observations.tim \
  --output "$HOME/apollo-runs/source" --resume
```

**指定钟差和星历**：星历版本须与 PAR 文件中的 `EPHEM` 一致。可直接指定星历文件，也可用 `--ephem-dir` 指定目录。

```bash
apollo-timing --par source.par --tim observations.tim \
  --clock-dir /path/to/clocks --ephem-file /path/to/de421.bsp \
  --output "$HOME/apollo-runs/local-resources"
```

## 双星轨道和可选计时参数

支持的双星模型包括低偏心率模型 `ELL1`、`ELL1H`、`ELL1k`，以过近星点时刻为参考历元的 `BT`、`DD`、`DDS`、`DDGR`、`DDH`、`DDK`，以及分段轨道模型 `BT_piecewise`。

**轨道周期未知**时，可先限定周期范围。下例搜索 1 至 100 天的轨道：

```bash
apollo-timing --source-type binary \
  --par source.par --tim observations.tim \
  --discovery-period-min-days 1 --discovery-period-max-days 100 \
  --output "$HOME/apollo-runs/orbit-search"
```

**已有频率或位置估计**时，可以缩小搜索范围。下例限定自转频率 `F0`，并要求位置偏移不超过 1.5 角分。范围限制不会让原本固定的参数参与拟合。

```bash
apollo-timing --source-type binary \
  --par binary.par --tim observations.tim \
  --parameter-bound F0 99.999999 100.000001 --sky-radius-arcmin 1.5 \
  --output "$HOME/apollo-runs/bounded"
```

要检验数据是否支持轨道周期导数 `PBDOT`，或比较不同双星模型，可分别运行：

```bash
apollo-timing --source-type binary \
  --par binary.par --tim observations.tim \
  --explore-parameter PBDOT --exploration-bound PBDOT -1e-10 1e-10 \
  --output "$HOME/apollo-runs/pbdot"
```

```bash
apollo-timing --binary-model-selection --binary-models ELL1 DD ELL1H \
  --par binary.par --tim observations.tim \
  --output "$HOME/apollo-runs/model-comparison"
```

对于孤立脉冲星，还可以搜索一次**自转突变**（glitch），拟合永久性频率跃变，也可同时拟合频率导数的跃变。突变历元用质心动力学时（TDB）的修正儒略日（MJD）表示；请按实际观测跨度修改范围。

```bash
apollo-timing --source-type single --glitch-search \
  --par single.par --tim observations.tim \
  --glitch-epoch-range 58000 59000 --glitch-epoch-samples 32 \
  --output "$HOME/apollo-runs/glitch" --no-observation-plan
```

## 用示例核对结果

以下命令从仓库根目录运行。将星历目录改为本机路径；除另有说明外，示例采用 DE421。

```bash
export APOLLO_TIMING_EPHEM_DIR=/path/to/ephemerides
```

### 19C30：从检查输入到连接全部观测

PSR J1912−1215（19C30）示例含 96 个 TOA。以下三个命令分别检查输入文件、用给定脉冲编号复核参考解、从初始模型搜索相位连接。只有第三个命令需要重新确定整周数。

```bash
python examples/19c30/run.py --verify-only \
  --output "$HOME/apollo-runs/19c30-inputs"

python examples/19c30/run.py --workflow evaluate \
  --output "$HOME/apollo-runs/19c30-evaluate"

python examples/19c30/run.py --workflow solve \
  --output "$HOME/apollo-runs/19c30-solve"
```

还可以从参考解出发加入新观测，或让程序比较孤立脉冲星与双星两种解释：

```bash
python examples/19c30/run.py --workflow update \
  --output "$HOME/apollo-runs/19c30-update"

python examples/19c30/run.py --workflow auto-discovery \
  --output "$HOME/apollo-runs/19c30-auto"
```

[论文实验包](examples/19c30/paper/README.zh-CN.md)保留了逐次加入观测的结果（从前 12 次到全部 23 次观测）、15 组稳定性对照、用前 16 次观测的脉冲编号复核前 15 次观测的结果，以及将参考历元 `PEPOCH` 设为 MJD 60604 的独立实验。要核对已有记录，不必重跑搜索：

```bash
python examples/19c30/paper/run.py --task verify \
  --output "$HOME/apollo-runs/paper-verify"
```

需要复现实验时，分别运行以下命令。历史代码和结果与当前版本的输出分开保存。

```bash
python examples/19c30/paper/run.py --task prefixes \
  --ephem-file /path/to/de421.bsp --output "$HOME/apollo-runs/paper-prefixes"

python examples/19c30/paper/run.py --task controls --workers 1 \
  --ephem-file /path/to/de421.bsp --output "$HOME/apollo-runs/paper-controls"

python examples/19c30/paper/run.py --task transfer \
  --ephem-file /path/to/de421.bsp --output "$HOME/apollo-runs/paper-transfer"

python examples/19c30/paper/run.py --task epoch60604 \
  --ephem-file /path/to/de421.bsp --output "$HOME/apollo-runs/paper-epoch60604"
```

### J1928：从不完整的双星轨道出发

此例使用 DE440。第一条命令只估计 ELL1 轨道初值；第二条命令从同一组输入出发，继续搜索相位连接。

```bash
apollo-bootstrap-ell1 \
  --par examples/j1928_coarse_ell1/coarse.par \
  --tim examples/j1928_coarse_ell1/observations.tim \
  --output "$HOME/apollo-runs/j1928-bootstrap"

apollo-timing \
  --par examples/j1928_coarse_ell1/coarse.par \
  --tim examples/j1928_coarse_ell1/observations.tim \
  --output "$HOME/apollo-runs/j1928-solve"
```

### 47 Tuc AA：小残差是否意味着连对了相位？

这是模拟数据，有已知的参考脉冲编号。第一条命令求解，第二条检查保留的候选解是否恢复了参考编号。应比较不同观测之间的相对编号，而不仅是残差大小。

```bash
apollo-timing --source-type single \
  --par examples/isolated_47tucaa/initial.par \
  --tim examples/isolated_47tucaa/data.tim \
  --output "$HOME/apollo-runs/47tucaa" --no-observation-plan

python examples/isolated_47tucaa/run.py --retained-paths 32 \
  --output "$HOME/apollo-runs/47tucaa-path-check"
```

### J1744−1134：跨越 145 天的观测间隔

从 [NANOGrav 12.5 年数据集](https://nanograv.org/science/data/125-year-pulsar-timing-array-data-release)取该源的窄带 PAR 和 TIM 文件。按以下步骤构造两组数据；这是已知位置条件下的相位重连实验，不是盲搜。

1. 在整数 MJD 严格介于 56000 和 57500 之间的观测日中，选最早的 20 个观测日，保留这些日期的全部 TOA，作为 `natural.tim`。只保留其中最早和最晚各 5 个观测日，得到 `gap.tim`。
2. 用已发表的 DE436 计时解计算参考脉冲编号，另存以备核对。从两个输入 TIM 文件中去掉编号。
3. 制作 `seed.par`：保留已发表的位置和传播参数，只拟合自转频率 `F0` 和频率一阶导数 `F1`，并将两者的初值分别调高 2 × 10⁻⁸ Hz 和 1 × 10⁻¹⁶ Hz/s。黄道坐标和自行采用 `ELONG/ELAT` 和 `PMELONG/PMELAT`。

```bash
for sample in gap natural; do
  apollo-timing --source-type single --par seed.par --tim "$sample.tim" \
    --output "$HOME/apollo-runs/j1744-$sample"
done
```

按 TOA 标识、观测频率和历元与参考数据逐一配对。若连接正确，同一组内每个输出编号减去相应参考编号都应得到同一个整数：有缺口的一组应核对全部 528 个 TOA，自然采样的一组应核对全部 1060 个。共同的整数偏移只改变从哪一圈开始编号。

### 用模拟数据检验参数和模型

可列出全部 95 个参数示例，只运行 `F2` 的无信号与注入信号对照，或并行运行整组示例：

```bash
python examples/simulated_pulsars/run.py --list

python examples/simulated_pulsars/run.py --case single-f2 \
  --output "$HOME/apollo-runs/sim-f2"

python examples/simulated_pulsars/run.py --workers 4 \
  --output "$HOME/apollo-runs/sim-parameters"
```

下列四个示例依次检验孤立脉冲星的相位连接、偏心轨道模型、夏皮罗延迟（Shapiro delay）的不同模型，以及如何安排观测以区分候选解。参数和模型比较使用已知编号；相位连接示例不提供编号。

```bash
bash examples/simulated_pulsars/isolated-connection/run.sh \
  "$HOME/apollo-runs/sim-connection"

bash examples/simulated_pulsars/eccentric-model/run.sh \
  "$HOME/apollo-runs/sim-eccentric"

bash examples/simulated_pulsars/shapiro-model/run.sh \
  "$HOME/apollo-runs/sim-shapiro"

bash examples/simulated_pulsars/ambiguity-planning/run.sh \
  "$HOME/apollo-runs/sim-planning"
```

若要检验参数上下限、天球位置的最大角偏移或无噪声情形下的参数恢复，可运行：

```bash
bash examples/simulated_pulsars/parameter-ranges/run.sh \
  "$HOME/apollo-runs/sim-ranges" 4

bash examples/simulated_pulsars/sky-position/run.sh \
  "$HOME/apollo-runs/sim-sky"
```

```bash
python examples/parameter_exploration/run.py --case single-F2 \
  --output "$HOME/apollo-runs/parameter-check"
```

## 安排后续观测

若几个计时解都能解释已有数据，可用 `apollo-observe` 查找它们对脉冲到达时间的预报差异较大的时段。下例列出未来 180 天内优先级最高的 10 个候选时段。实际排班还需核对望远镜的可见天区和可用机时。

```bash
apollo-observe --run-output "$HOME/apollo-runs/source" \
  --output "$HOME/apollo-runs/observation-plan" --horizon-days 180 --top 10
```

## 用候选轨道参数折叠搜索数据

`apollo-foldbank` 根据粗略的 ELL1 模型、用于估计轨道的 TOA 和相应的搜索模式 PSRFITS 数据，生成一组候选参数文件和 PRESTO 折叠脚本。周期上下限与 TOA 来源须按实际数据填写。默认只生成脚本；如需执行折叠，先安装 PRESTO，再加 `--run-presto`。

```bash
apollo-foldbank --par coarse-ell1.par --tim training.tim \
  --search epoch1.fits --search epoch2.fits \
  --validation-search heldout.fits \
  --pb-min 6.25 --pb-max 6.37 --toa-origin external_discovery \
  --output "$HOME/apollo-runs/foldbank"
```

## Python 接口和命令帮助

```python
from pathlib import Path
from apollo_timing.pipeline import solve_apollo_timing

result = solve_apollo_timing(
    par_path=Path("binary.par"),
    tim_path=Path("observations.tim"),
    output_dir=Path.home() / "apollo-runs" / "python-api",
    source_type="binary",
)
print(result.accepted, result.solution_par)
```

```bash
apollo-timing --help
apollo-bootstrap-binary --help
apollo-bootstrap-ell1 --help
apollo-observe --help
apollo-foldbank --help
```

## 许可

软件采用 [MIT 许可证](LICENSE)。

## 引用

如果你的研究使用了 APOLLO-Timing，请引用这篇双星计时方法论文。

Wen, Y. R., et al. 2027, “APOLLO-Timing: Annealed Phase-orbit Lattice Linking across Observations for Binary Pulsar Timing,” *The Astrophysical Journal Letters*, **1014**, L18. [doi:10.3847/2041-8213/aec9fb](https://doi.org/10.3847/2041-8213/aec9fb)

2026 年 12 月 23 日在线发表。预印本见 [arXiv:2611.06640](https://arxiv.org/abs/2611.06640)。
