# tauch_cali

足底触觉信号的使用者标定与信息结构研究：以触觉压力为对象，构造具有明确物理语义的派生量，分析其任务信息、受试者结构与相互关系，并在同一建模范式下验证分成分域处理。

## 当前主线

- **任务输入**：完整标注动作试次／动作实例，按真实时间重采样到固定长度 `T=1024`（敏感性 `T=512/1024/2048`）。0.5 s 窗口仅对应 HMR 的上下文设定，旧窗口 HAR 实验不再作为主线。
- **数据集与分类任务**
  - `TactileSelfAction`（自采）：每足 4×12 共 48 格，原始 ADC 幅值；有效双足口径 249 会话 / 9 名受试者（S5–S8、S10–S14）；11 类动作。
  - `TactileMovePortAction`（MovePort）：每足 11×31 共 341 格（双脚 682 列），60 Hz，psi；S1–S24 健康人，4 类动作（still / forward / back / halfsquat）；S25 病理受试者单列。
  - `TactileUnderPressureAction`（UnderPressure）：每足 16 格，100 Hz，N/cm²；S1–S10，压力与人体运动同步；4 类派生动作（Walk / Jog / Stairs / Jump）。
  - `Step2Motion`：鞋垫压力 + IMU + BVH 姿态；动作类别与受试者完全混杂，未纳入当前 DomainBed 分类协议。
- **实验层（`DomainBed/`）**：基于 `facebookresearch/DomainBed`（基线 commit `b93c22a`）；`algorithms.py`、`hparams_registry.py`、`model_selection.py`、`sweep.py` 保持上游不变。
  - 完整序列 HAR：任务卡、数据、长度适配、实例划分、审计与基线（`tactile_sequence_specs.py`、`tactile_sequence_data.py`、`tactile_sequence_splits.py`、`tactile_sequence_baseline.py`、`tactile_sequence_audit.py`）及对应 `scripts/*tactile_sequence*.py` 入口。
  - 成分×处理（共享核心，当前 Stage3/基线与旧 component-grid 共用）：代表性原生时间轴成分与处理由 `tactile_sequence_components.py`、`tactile_sequence_physics.py`、`tactile_sequence_treatments.py` 提供；配置位于 `configs/tactile_sequence_components.json`。旧第一/二阶段 component-grid 实验脚本与 `formal_components`/`component_smoke` 产物已归档移除。
  - 静态参考：`tactile_sequence_static_reference.py` 与 `configs/tactile_sequence_static_reference.json`。
  - 第一/二阶段沿轴提取与显式解耦：`tactile_axis_operators.py`、`tactile_stage1_axis_objects.py`、`tactile_stage2_decoupling.py`、`tactile_stage1_stage2_analysis.py`、`tactile_stage1_stage2_formal.py`，以及 `scripts/run_tactile_stage1_stage2_*.py`、`analyze_tactile_stage1_stage2_results.py`、`backfill_tactile_stage1_stage2_native_recovery.py`。
  - 第三阶段统一处理对照：`DomainBed/domainbed/scripts/run_tactile_sequence_stage3_controls.py`。
  - EMG 模态扩展（MovePort）：`emg_components.py`、`emg_treatments.py`、`emg_stage2.py` 及 `emg_*` 脚本；复用 `component_analysis.py`、`component_pretrain_utils.py`。
  - 旧 0.5 s 窗口触觉成分/静态参考/信息空间代码、缓存与结果已归档至 `旧实验归档/09_窗口HAR代码与产物清理_20261220/`（本地归档，已 gitignore，不随仓库分发），从 active 移除。
  - 旧第一/二阶段 component-grid 代码、smoke 与 `formal_components` 结果已归档至 `旧实验归档/10_一二阶段component_grid代码与产物清理_20261221/`（本地归档，不随仓库分发），从 active 移除；共享核心因 Stage3/基线与相对参考分析依赖保留。

## 仓库内容

| 路径 | 内容 | 是否提交 |
|---|---|---|
| `DomainBed/` | 已适配的触觉实验代码、配置、测试 | 提交 |
| `config/` | 传感器布局、标定、UnderPressure 模板与受试者元数据 | 提交 |
| `docs/`、`z_notes/` | 研究方案、算子定义、实现细则、数据审计、论文与说明 | 提交 |
| `pipeline/` | 自采触觉清洗／fixpipe／多模态处理代码与文档 | 提交（原始数据产物除外） |
| `inventory/` | 数据盘点清单（会话、条件、序列） | 提交 |
| `data/` | 数据集、下载脚本、清单；自采 `tactile_config` 与 MovePort `files.list` | 仅提交元数据与脚本，数据本体忽略 |
| `experiments/` | 运行产物与缓存 | 忽略；仅提交 `posture_benchmark/labels/` 与 `subject_specificity_pilot/session_manifest.csv` |
| `scripts/` | 数据准备、环境检查脚本 | 提交 |
| `results_display/scripts/` | 绘图脚本（`tactile_insole_view.py`、`d_test3_contact.py`）；预览图、GIF 与 session sheets 位于 `outputs/`（忽略） | 提交脚本与 README |
| `third_party/` | 未改造的外部参考代码（MovePort、UnderPressure、Step2Motion、SFDA、SICL、MSSDA） | 忽略，按 `SETUP.md` 自取 |
| `data/domainbed_tactile*`、`data/*` 数据本体 | 可重建缓存与数据 | 忽略 |

## 快速开始

完整步骤见 [SETUP.md](SETUP.md)。

```bash
git clone <repo-url> tauch_cali && cd tauch_cali
conda env create -f environment.yml
conda activate tauch_cali
# 按 SETUP.md 准备 data/selfcollected、data/moveport、data/underpressure
python scripts/verify_setup.py
```

主要文档：

- [SETUP.md](SETUP.md)：队友配置清单（环境、数据下载链接、第三方依赖、缓存重建、验证）。
- [z_notes/实验文档/01_研究方案与任务输入.md](z_notes/实验文档/01_研究方案与任务输入.md)、[02_触觉派生量与算子定义.md](z_notes/实验文档/02_触觉派生量与算子定义.md)、[03_信息空间分析与实验评价.md](z_notes/实验文档/03_信息空间分析与实验评价.md)：研究方案与数学定义。
- [z_notes/实验文档/第一阶段_足底触觉场沿轴提取_设计.md](z_notes/实验文档/第一阶段_足底触觉场沿轴提取_设计.md)、[第二阶段_沿轴统计量与剩余表示显式解耦_设计.md](z_notes/实验文档/第二阶段_沿轴统计量与剩余表示显式解耦_设计.md)：第一/二阶段对象与配对设计。
- [docs/papers/](docs/papers/)：论文与复现笔记（MovePort、站点差异组织学、MSSDA 参考文献）。
- `旧实验归档/09_窗口HAR代码与产物清理_20261220/归档说明.md`：旧窗口 HAR 代码/结果/缓存清理归档清单与依赖解除记录。
- [z_notes/数据统计说明.md](z_notes/数据统计说明.md)：数据集字段、单位、采样率与标签说明。
- [docs/selfcollected_action_labels.md](docs/selfcollected_action_labels.md)：自采动作标签表。

## 数据与许可

- **自采数据**为内部采集，不随仓库分发；目录结构见 `SETUP.md`，由项目方单独提供。
- **MovePort**：figshare `10.6084/m9.figshare.25202183.v1`；使用时引用对应 TNSRE 2024 论文；figshare 未标注明确 license 字段。
- **UnderPressure**：数据 `https://files.inria.fr/UnderPressure/`，数据许可 CC BY-NC-SA 4.0；官方代码为 InterDigital Limited Software Evaluation License（仅非商业研究评估）。
- **Step2Motion**：数据入口需注册，代码 `https://github.com/JLPM22/Step2Motion`；当前不作为主分类数据。

仓库不重分发任何第三方原始数据文件。
