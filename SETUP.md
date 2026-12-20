# 配置清单（队友版）

按本文件从零配置：仓库 → 环境 → 数据 → 第三方依赖 → 缓存重建 → 验证。所有命令在仓库根目录执行。

## 1. 系统要求

- Linux（x86_64）
- Python 3.9（当前验证环境：Python 3.9.7）
- `git`，`unzip`，`unrar` 或 `7z`
- 可选 GPU：当前环境 torch 2.6.0 + CUDA 12.4；CPU 也可运行分析脚本

## 2. 拉取仓库与环境

```bash
git clone <repo-url> tauch_cali
cd tauch_cali
conda env create -f environment.yml
conda activate tauch_cali
```

`environment.yml` 固定了当前验证版本：Python 3.9.7，`numpy==2.0.2`、`scipy==1.13.1`、`pandas==2.3.3`、`scikit-learn==1.6.1`、`torch==2.6.0`、`torchvision==0.21.0`、`timm==0.9.16`、`wilds==2.0.0`、`Pillow==10.3.0`、`PyYAML==6.0.3`、`tqdm==4.70.1`。

注意：`conda env create` 在 Linux 上会下载 PyPI 的 CUDA 12.4 相关轮子（约 4–5 GB，环境约 5.8 GB，网络较慢时约 15 分钟以上）。仅 CPU 运行时可改用 CPU 轮子源安装 torch/torchvision。

GPU 机器如需指定 CUDA 12.4 轮子，可先在目标 conda 环境中执行：

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

再安装 `environment.yml` 中的其余 pip 依赖。说明：`DomainBed/domainbed/requirements.txt` 为上游 DomainBed 原始版本文件，不代表本项目的触觉管线环境。

## 3. 数据配置

所有数据位于 `data/`，均不随 git 提交。目标目录树：

```text
data/
  selfcollected/tactile_config/                 # 已随仓库提供（布局、标定、时间对齐配置）
  selfcollected/tactile_canonical_v31/          # 自采数据，需内部传输
  moveport/raw/*.zip -> moveport/extracted/     # MovePort，脚本下载
  underpressure/raw/*.rar -> underpressure/extracted/ -> processed_v1/
  step2motion/                                  # 可选，当前主线不使用
```

### 3.1 自采数据集（内部数据，不在 GitHub）

`data/selfcollected/tactile_canonical_v31/` 不能公开分发，向项目维护者获取压缩包后解压到：

```text
data/selfcollected/tactile_canonical_v31/<date>/<subject>/<session>/{left,right}.npz
```

要求：

- 6 个日期目录：`20260419 / 20260422 / 20260804 / 20260807 / 20260808 / 20260810`（前两个日期的 S1–S4 无有效 CSV，属于无效数据）。
- 有效会话 313 个，共 626 个 npz；每个 npz 含 `processed48`（形状 `(N,48)`，单位原始 ADC，非物理力）。
- 主分析双足有效口径：249 会话 / 9 名受试者（S9 左足全空排除；S8/S10 部分动作缺；空足不补 0）。

参考文档：`z_notes/数据统计说明.md`、`docs/selfcollected_action_labels.md`。

### 3.2 MovePort（公开下载）

- 数据页：https://doi.org/10.6084/m9.figshare.25202183.v1
- 代码：https://github.com/Open-EXG/MovePort
- 论文：IEEE TNSRE 2024, DOI 10.1109/TNSRE.2024.3429637

```bash
bash data/download_moveport.sh        # 下载 25 个 zip + readme 到 data/moveport/raw/
bash data/extract_moveport.sh         # 解压到 data/moveport/extracted/1..25/
```

- 国内/受限网络可设代理：`export HTTPS_PROXY=http://127.0.0.1:10809`（或 `HTTP_PROXY`）。
- 脚本按 `data/moveport/files.list` 逐文件校验字节数与 MD5。
- 需要的文件位于 `data/moveport/extracted/<subject>/<condition>/ips_*.csv`（682 通道 = 2 足 × 11×31，60 Hz，psi）。条件目录：`still / forward / back / halfsquat` 为主任务 4 类；其余 `treadmill_*`、`ground_gait` 为步态条件。

### 3.3 UnderPressure（公开下载）

- 数据：https://files.inria.fr/UnderPressure/
- 代码：https://github.com/InterDigitalInc/UnderPressure
- 数据许可：CC BY-NC-SA 4.0（各受试者目录内 `license.txt`）

```bash
bash data/download_underpressure.sh   # 下载 20 个 rar 到 data/underpressure/raw/
bash data/extract_underpressure.sh    # 解压到 data/underpressure/extracted/
python scripts/prepare_underpressure.py \
  --extracted data/underpressure/extracted \
  --out data/underpressure/processed_v1 --jobs 8
```

- 预期产物：`data/underpressure/processed_v1/index.csv` + `S1..S10/*.npz` 共 218 条序列（10 人：21–22 条/人）。
- 每条 npz 字段：`pressure[T,2,16]`（N/cm²）、`total_force`、`cop`、`joint_quat`、`joint_pos_global`、`root_traj`、`contact` 等；动作任务只使用 `pressure`。
- 受试者体重/鞋垫尺码来自 `config/underpressure/subjects.csv`（从官方 `dataset/subjects.csv` 复制），`prepare_underpressure.py` 不再依赖 `third_party/`。

### 3.4 Step2Motion（可选）

- 项目页：https://vcai.mpi-inf.mpg.de/projects/Step2Motion/
- 代码：https://github.com/JLPM22/Step2Motion
- 数据入口需要注册登录；当前 DomainBed 主分类管线不使用（动作类别与受试者完全混杂）。本地已有 `data/step2motion/` 时保留即可，不影响主流程。

### 3.5 确认数据

```bash
python scripts/verify_setup.py
```

检查 Python 依赖、必需配置文件、自采 626 个 npz、MovePort 25 个受试者目录、UnderPressure 218 条序列。

## 4. 第三方依赖

### 4.1 已随仓库提供（唯一已改造的依赖）

- **DomainBed**：基于 https://github.com/facebookresearch/DomainBed commit `b93c22a`。
- 改造范围：数据层（`tactile_datasets.py`、`tactile_sequence_data.py` 等）、Featurizer（`networks.py`）、划分（`lib/misc.py`、`lib/splits.py`）与入口脚本；`algorithms.py`、`hparams_registry.py`、`model_selection.py`、`sweep.py` 未改。
- 所有代码已在 `DomainBed/` 内，无需另拉上游。

### 4.2 未改造的参考代码（已 gitignore，不随仓库分发）

当前 DomainBed 管线不导入以下目录；仅在做原始论文复现或数据格式核对时按需获取：

| 目录 | 来源 | 用途 |
|---|---|---|
| `third_party/SFDA/` | https://github.com/AustinNgs/SFDA | 域适应基线参考（未适配） |
| `third_party/SICL/` | https://github.com/olivesgatech/SICL | 自监督对比学习基线参考（未适配） |
| `third_party/MSSDA/` | 本地参考材料（`DFN-DS.rar`、demo notebook、supplement） | 多源域适应参考（未适配） |
| `third_party/MovePort/` | https://github.com/Open-EXG/MovePort | MATLAB 原始代码（682 通道 reshape、分类特征定义） |
| `third_party/UnderPressure/` | https://github.com/InterDigitalInc/UnderPressure | 官方解析/同步代码参考（`scripts/prepare_underpressure.py` 已独立实现） |
| `third_party/Step2Motion/` | https://github.com/JLPM22/Step2Motion | 人体姿态扩散模型参考；不在当前分类适配范围 |

如需克隆：

```bash
mkdir -p third_party
git clone https://github.com/Open-EXG/MovePort.git third_party/MovePort
git clone https://github.com/InterDigitalInc/UnderPressure.git third_party/UnderPressure
git clone https://github.com/JLPM22/Step2Motion.git third_party/Step2Motion
```

## 5. 重建实验缓存（不随 git 提交）

以下缓存目录均可由脚本重建；命令在仓库根目录执行，`PYTHONPATH` 指向 `DomainBed`：

```bash
conda activate tauch_cali   # 或使用已安装上述依赖的 conda 环境
export PYTHONPATH=$PWD/DomainBed
PY=python
```

### 5.1 完整序列 HAR 缓存（当前主线）

```bash
cd DomainBed
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_sequence_cache \
  --datasets TactileSelfAction TactileUnderPressureAction TactileMovePortAction \
  --Ts 512 1024 2048
PYTHONPATH=. $PY -m domainbed.scripts.build_tactile_sequence_splits
```

产物：`data/domainbed_tactile_full_sequence/`（instances、T512/T1024/T2048）与 `experiments/full_sequence_har/splits/`。

### 5.2 45 物理成分缓存（第一／二阶段）

成分缓存读取 0.5 s 窗口缓存 `data/domainbed_tactile/`，需先生成窗口缓存：

```bash
cd DomainBed
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile \
  --datasets TactileSelfAction TactileUnderPressureAction TactileMovePortAction \
  --out_dir ../data/domainbed_tactile
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_components \
  --datasets TactileSelfAction TactileUnderPressureAction TactileMovePortAction \
  --source_dir ../data/domainbed_tactile \
  --out_dir ../data/domainbed_tactile_components_full
```

smoke（小样本、45 成分全覆盖；单元测试与 §5.3 预训练示例依赖此缓存）：

```bash
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_components \
  --datasets TactileSelfAction TactileUnderPressureAction TactileMovePortAction \
  --source_dir ../data/domainbed_tactile \
  --out_dir ../data/domainbed_tactile_components \
  --max_sessions 3 --max_windows 8
# 为自采 smoke 缓存生成共享划分（§5.3 预训练示例需要）
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_components \
  --datasets TactileSelfAction \
  --source_dir ../data/domainbed_tactile \
  --out_dir ../data/domainbed_tactile_components \
  --max_sessions 3 --max_windows 8 \
  --save_split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json
```

### 5.3 后续实验入口

```bash
cd DomainBed
# 逐折自重建预训练（必须显式 --fold，默认排除外层测试受试者）
PYTHONPATH=. $PY -m domainbed.scripts.pretrain_component_encoder \
  --components_dir ../data/domainbed_tactile_components/TactileSelfAction_components \
  --components load.total dist.cop time.first_contact mask.contact \
  --split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json \
  --fold 0 --epochs 1 --batch_size 32 --latent_dim 32 --device cpu
# 冻结编码分析
PYTHONPATH=. $PY -m domainbed.scripts.analyze_components ...   # 参数见 docs/tactile_components_framework.md
# 第一阶段参考对象／信息空间
PYTHONPATH=. $PY -m domainbed.scripts.analyze_reference_objects ...
PYTHONPATH=. $PY -m domainbed.scripts.analyze_information_structure ...
# 第二阶段处理比较
PYTHONPATH=. $PY -m domainbed.scripts.run_stage2_comparison ...
```

## 6. 单元测试

前置条件：完成 §3 数据配置（UnderPressure 需有 `processed_v1/index.csv`），并已执行 §5.2 的 smoke 成分缓存构建（测试读取 `data/domainbed_tactile_components/`）。

```bash
cd DomainBed
PYTHONPATH=. python -m unittest \
  domainbed.test.test_tactile_components \
  domainbed.test.test_stage2_treatments \
  domainbed.test.test_information_structure \
  domainbed.test.test_tactile_sequence -v
```

也可运行单个测试模块；完整参数与产物字段说明见 `docs/tactile_components_framework.md`。

## 7. git 跟踪范围

提交：`DomainBed/`、`config/`、`docs/`、`z_notes/`、`pipeline/` 代码与文档、`inventory/`、`scripts/`、`environment.yml`、`data/` 的 README／下载脚本／清单／`selfcollected/tactile_config`／`moveport/files.list`、`experiments/posture_benchmark/labels/`、`experiments/subject_specificity_pilot/session_manifest.csv`、`README.md`、`SETUP.md`、`.gitignore`。

忽略：`data/` 下所有数据集与派生缓存、`experiments/` 下运行产物、`pipeline/tactile_pipeline/{data,inputs,evidence}/`、`third_party/`（含 MovePort、UnderPressure、Step2Motion、SFDA、SICL、MSSDA）、`__pycache__`、`.agentworkforce/`。

## 8. 常见问题

- **下载脚本失败**：MovePort 为 figshare 源，部分网络直连会 403；使用代理环境变量重试即可。UnderPressure 从 `files.inria.fr` 下载较慢，脚本支持断点续传与字节数校验。
- **MovePort 通道含义**：原始 CSV 共 682 通道，按官方 MATLAB `reshape(ips,[11,size(ips,1)/11/2,2,size(ips,2)])` 对应 2 足 × 11×31 网格；31 列脚尖/脚跟朝向未文档化，分析中保留列索引分区。
- **旧 0.5 s 窗口结果**：已归档，不再作为 HAR 主线证据；主线任务输入是完整序列（`T=1024`）。
