> 注（2026-12-20）：本文件为早期盘点快照，部分路径沿用旧目录布局（如 `datasets/`、根级 `tactile_raw`）。当前配置与数据放置以仓库根 [SETUP.md](SETUP.md) 和 `z_notes/数据统计说明.md` 为准。

# tauch_cali 项目与数据盘点

- 盘点日期：2026-12-06
- 项目根：`/home/data/fangyuxuan/projects/tauch_cali`
- 方式：只读盘点。目录规模用 `du/find` 统计，文件内容做抽样或全量轻量校验（npz 读键与形状、CSV 表头/行数、mvnx XML 解析、zip 完整性），未解压大文件、未移动/删除任何数据。
- 机器可读清单：`inventory/`（见文末）。
- 规模为盘点时快照；`experiments/repro_*`、`UnderPressure/dataset/` 由并行 agent 写入，数字会继续变化。

> 重要前提：`README.md` 的“445 会话 / 890 npz”描述的是**移交时**的正典。2026-12-04 的预实验把 S1–S4 的 132 会话（264 npz）移入 `experiments/subject_specificity_pilot/quarantine_invalid_S1_S4/`；当前 `tactile_canonical_v31/` 是 **313 会话 / 626 npz**。`README.md` 未同步更新，阅读时以本文为准。

---

## 1. 顶层总表

| 目录/文件 | 内容 | 规模/数量 | 格式/单位 | 状态 | 备注 |
|---|---|---|---|---|---|
| `README.md` | 数据移交包说明 | 3.6 KB | Markdown | 部分可用 | 会话数与当前目录不一致（445/890 vs 313/626） |
| `1.md` | 与对端的项目讨论、预实验设计、论文迁移思路 | 61 KB | Markdown | 可用 | 非代码、非数据；建议归档到 `docs/` |
| `config/` | 6 个日期的相机标定、鞋垫 4×12 布局、offset 修正表、lag fleet | 42 文件，约 380 KB | JSON/CSV/PY | 可用 | 是**相机/时间/布局**标定，不是压力到物理力的标定 |
| `pipeline/tactile_pipeline/` | 触觉清洗管线 v3.1（权威脚本）与重放输入 | 2658 文件，约 125 MB；含 890 参考 npz、245 quality npz、890 raw CSV、313 meta | Python/npz/CSV/JSON | 可用（自包含） | `rebuild.py --verify-reference` 可对参考产物逐数组核对；参考输出仍含 S1–S4 |
| `pipeline/fixpipe/` | offset 修正、压力修复审计全档 | 61 文件，1.2 MB | Python/MD/CSV/JSON | 部分可用 | 脚本仍引用旧工作区 `/data/fangyuxuan/projects/gait` 的中间量 |
| `pipeline/Data_Process/` | lizhe 统一 RGB/MOCAP/压力处理入口（七步流水线） | 155 文件，1.8 MB | Python | 部分可用 | 默认读 `0_Calibration/`、`1_Data/`，依赖 `/data/lizhe/projects/Tactile` 环境与原始工作区；本拷贝不能直接全链运行 |
| `experiments/subject_specificity_pilot/` | 受试者特异性预实验：manifest、探针、指标、图、隔离物 | 279 文件，13 MB；313 行 manifest；264 个隔离 npz | Python/CSV/JSON/PNG | 可用（只读） | S1–S4 隔离物在此，勿再写；结论见其 `REPORT.md` |
| `experiments/subject_specificity_pilot/quarantine_invalid_S1_S4/` | S1–S4 隔离物 | 264 npz（132 会话×2 脚），13 MB | npz，全 NaN 时间 | 隔离 | 对应 April 4 人；不要移回正典，不要参与统计 |
| `experiments/underpressure_extract/` | UnderPressure 数据提取/对齐代码与报告 | `updata.py`、`load.py`、`check_against_official.py`、`logs/`、`REPORT.md` | Python/MD | 完成 | 产物在 `datasets/underpressure/processed_v1/`；218/218 序列通过，3 条仅 mocap 序列排除 |
| `experiments/repro_underpressure/` | UnderPressure 模型复现（已停止） | 约 1.26 GB（`.venv`、脚本、结果/日志） | venv/py/log | 停止/附录 | 用户确认模型用不到；保留 S1 官方预处理与 demo 说明，无模型指标 |
| `experiments/repro_moveport/` | MovePort 复现（姿态聚焦完成） | 代码 + 结果 + 2×827 MB 特征缓存 | Python/CSV/JSON/NPZ | 完成（LDA/linear） | 4 组 × intra/inter 已跑；CNN 由 posture_benchmark 补跑；报告 `REPORT.md`、结果 `results/focused_posture_*` |
| `experiments/posture_benchmark/` | 跨数据集姿态基准 + CNN + UnderPressure/自采 adapted | 代码、结果、图、venv 5.3 GB | Python/CSV/JSON/PNG | 完成 | MovePort 4 组 × intra/inter × LDA/linear/CNN；UnderPressure adapted IPS；自采双足 249 会话/9 人 adapted 动作识别（11 类 + 4 类子集）；报告 `REPORT.md` |
| `datasets/moveport/` | MovePort 外部数据集（25 受试者） | 20 GB（raw 4.43 GB + extracted 16.66 GB）；25 zip、1960 CSV、392 AVI | CSV/AVI/ZIP | 可用 | 25 个受试者；受试者 25 为痉挛性截瘫，动作协议不同 |
| `datasets/underpressure/` | UnderPressure 外部数据集（S1–S10） | 11 GB（raw 3.03 GB + extracted 8.65 GB）；20 rar、218 txt、218 sync CSV、221 mvnx | TXT/CSV/MVNX/RAR | 可用 | 10 人；insoles 与 mocap 配对 218 条序列 |
| `datasets/underpressure/processed_v1/` | UnderPressure 对齐数据层（2026-12-06 生成） | 218 npz、1,819,604 帧、约 1.7 GB；`index.csv`/`manifest.json` | npz，100 Hz；压力 N/cm²、姿态四元数/位置 | 可用 | raw aligned，非清理后运动；字段见 `datasets/README.md` §8 |
| `datasets/step2motion/` | Step2Motion 正式数据 | 0 | — | 空/阻塞 | 数据入口需登录，未下载；manifest 记为 blocked |
| `Step2Motion/` | Step2Motion 代码仓（2026-12-06 安装） | 828 MB；src/、configs/、skeletons/、Unity/、models 三套预训练（各 14 MB）、data/dancing 76 MB、data/UnderPressure 分卷 704 MB | Python/PTH/Unity | 代码可用；正式数据缺 | 不含 `data/step2motion/` 正式 clips；分卷 zip 两套同名大小写文件 md5 不同，未验证 |
| `tactile_raw/` | 原始压力 CSV + meta（采集侧原始行） | 445 个日期/受试者/会话目录；**仅 313 个有文件**；626 CSV + 313 JSON；约 37 MB | CSV/JSON；ADC 整数 | 部分可用 | April（S1–S4）只有空目录；`mocap_ori_*` 目录全空；视频未打包 |
| `tactile_canonical_v31/` | 我方触觉正典 v3.1（清洗后自包含 npz） | **313 会话 / 626 npz**；约 56 MB | npz；`processed48` 为 ADC | 可用 | S5–S14，10 人；S1–S4 已隔离；64 个会话左足为空 |
| `tactile_4dataset/` | lizhe 4_Dataset 正式触觉库 | **224 会话 / 329 npz**；约 15 MB | npz；ADC | 可用 | 119 场 40 Hz 对齐版 + 105 场原生异步版，两子集互斥 |
| `tactile_4dataset_config/` | 4_Dataset 配套时间/布局/标定配置 | 238 文件，约 1.1 MB | JSON/CSV | 可用 | 含 119 场 pressure_time 索引、224 场 time_alignment |
| `smpl_canonical/` | SMPL 原始拟合正典（完整键） | **305 会话 / 376,646 帧**；2.6 GB | npz + 4 JSON/会话；120 Hz | 可用 | 0804/0807/0808/0810 四日期；键 57 个，含 marker/fit 诊断 |
| `smpl_4dataset/` | 4_Dataset 正式 SMPL（精简 27 键）+ BVH | **224 会话 / 273,733 帧**；555 MB | npz + bvh；120 Hz | 可用 | 与 `tactile_4dataset` 224 会话一一对应 |
| `z_notes/` | 空目录 | 0 | — | 空 | 可删除或改为归档入口 |
| `MovePort/` | MovePort 官方 MATLAB 工具箱（git clone） | 108 文件，约 800 KB | MATLAB | 只读代码 | 动作/步态/姿态识别 demo 与函数库 |
| `UnderPressure/` | UnderPressure 官方 Python 实现 + 预训练模型 | 代码本体约 23 MB；`dataset/` 约 1.2 GB（复现 agent 已填充） | Python/PTH | 只读代码 | 含 `pretrained.tar`、`footskate_samples/`；`dataset/S1..S10` 为复现准备的数据 |
| `The impact of ... .pdf` | 参考论文（site-specific histology signatures） | 3.1 MB | PDF | 可用 | 预实验方法论参考 |
| `.agentworkforce/` | agent 运行态 | 12 KB | — | 工具目录 | 不参与数据链 |

---

## 2. 数据谱系：raw → canonical_v31 → 4dataset

### 2.1 分层与口径

| 层 | 路径 | 会话/场次 | 采样与时基 | 单位 | 核心字段 |
|---|---|---|---|---|---|
| 原始压力 | `tactile_raw/<date>/<S>/rec.../pressure_{left,right}.csv` | 名义 445；有文件 313 | 原生异步，中位 dt≈0.031 s（约 31 Hz），p5–p95≈0.015–0.063 s；`t_us` 相对录制起点 | ADC 计数整数 | `frame_idx,t_us,1..48`；`meta.json` 记录 `frame_count`、相机信息 |
| 正典 v3.1 | `tactile_canonical_v31/<date>/<S>/<session>/{left,right}.npz` | 313 | 与 raw 同一异步行；`native_receive_time_s` 相对秒，`wall_time_day_s` = 相对秒 + 录制开始当日秒 | ADC | 8 个处理阶段数组（含 `processed48`）；行级质量包 `cell_valid/row_quality_flags/...`；`{side}_t_us/_valid/_fake` |
| 4dataset 对齐版 | `tactile_4dataset/<date>/<S>/<session>/pressure_48.npz` | 119 | **40 Hz 等间隔网格**，`frame_id=0..N-1`；无墙钟列 | ADC（`unit=source_sensor_units`） | `left48/right48/valid/fake/frame_id/value_min/value_max/alignment_method` |
| 4dataset 原生版 | `tactile_4dataset/native/<date>/<S>/<session>/{left,right}.npz` | 105 | 原生异步（约 30 Hz）；npz 内自带 `wall_time_day_s` | ADC | `processed48` + 13 个会话/质量元数据字段；与正典同名数组逐值一致（抽样 S5021 已验证） |
| SMPL 正典 | `smpl_canonical/<MMDD>/<MMDD>smpl/mocap_ori_c3d/<session>/motion_neutral_smpl.npz` | 305 | 120 Hz；1620 帧约 13.5 s（示例） | 米/弧度（SMPL） | 57 键：poses/trans/betas/joints + 53 marker 的观测/拟合/有效性 + fit 诊断 |
| SMPL 4dataset | `smpl_4dataset/<date>/<session>/motion_neutral_smpl.npz` + `.bvh` | 224 | 120 Hz；273,733 帧 | 米/弧度 | 27 键精简版：poses/trans/betas/joints + 源帧映射 + 模型 hash |

### 2.2 会话集合关系（已逐会话核对）

- 原始：445 个会话目录（6 日期、S1–S14、每人 3 rep/动作）；**只有 313 个 August 会话有 CSV/meta**。April 的 132 个目录（S1 33 + S2/S3/S4 各 33）为空壳。
- 正典：313 会话（S5–S14，10 人）。`tactile_raw` 的 313 个有文件会话与正典 313 一一对应。
- 4dataset：224 会话，**全部是正典子集**；`canonical − 4dataset = 89`，`4dataset − canonical = 0`。
  - 对齐版 119 与原生版 105 **交集为 0**，并集 224。
  - 4dataset 按受试者缺失：S5 1、S6 0、S7 0、S8 13、S9 33、S10 20、S11 8、S12 2、S13 7、S14 5。
- SMPL 正典 305 会话：与正典触觉交集 304；9 个触觉会话无 SMPL（`S10032,S10052,S10061,S9043,S9052,S9053,S9093,S9102,S9111`）；1 个 SMPL 会话不在触觉正典（`S7052`）。
- SMPL 4dataset 224 会话与 `tactile_4dataset` 224 **完全一致**（含 BVH 224 个）。
- 正典触觉 313、SMPL 305、4dataset 224 三者不是同一集合；任何“全量对齐”必须先取交集（当前最大三模态交集 = 224）。

### 2.3 字段与语义差异

1. **处理阶段**：正典保留 `original48 → fault_repaired48 → impulse_only48(denoised48) → constant_corrected48 → processed48` 全链；4dataset 只保留最终 `processed48`（native）或重采样后的 `left48/right48`（aligned）。
2. **质量包**：正典每行带 `cell_valid`（行×48）、`cell_review_flags`、`row_quality_flags`、`row_alignment_eligible`、`row_temporal_eligible`、`temporal_segment_id`，并烤入 `{side}_t_us/_raw_t_us/_valid/_fake`；4dataset 只有 `valid/fake` 两个行级向量。
3. **左右足组织**：正典每脚一个 npz；4dataset aligned 把左右脚合并到同一 `left48/right48` 网格；native 仍分左右脚。
4. **SMPL 键**：正典 57 键（marker 观测/拟合、`fit_marker_3d_rmse_mm`、`root_branch_*` 等）；4dataset 27 键（poses/trans/betas/joints + 源帧映射 + hash），另附 SMPL-24 BVH。
5. **时间列**：raw 只有相对 `t_us`；正典有相对秒 + 当日墙钟秒；aligned **没有任何时间列**，`frame_id` 只是 0..N-1 的网格下标；native 有墙钟；SMPL 有 `source_frame_times_s` 与 `mocap_time_length`。

### 2.4 “勿混用”清单

- **不要把 313 当作 445**：`pipeline/tactile_pipeline/data/dataset/` 仍保留 890 npz（445 会话，含 S1–S4）作为重放参考；当前消费目录 `tactile_canonical_v31/` 只有 626 npz（313 会话）。
- **不要把 4dataset 当全量**：它只有 224/313，且按三模态质量筛过；缺失不是随机缺失（S9 全缺、S8 动作 8–11 全缺、S10 动作 1–7 全缺）。**用户 2026-12-06 确认：这些缺口是部分受试者触觉记录异常后被有意清理掉的，不是待恢复的遗漏。**
- **不要把 aligned 的 `frame_id` 当时间**：它是 40 Hz 网格下标。必须按 `tactile_4dataset_config/pressure_time/pressure_time_index.json` 的 `target_wall_time_s[i] = first_frame_wall_s + frame_id[i] / fps` 重建；119 场 `selected_camera` 分布为 cam1 21 / cam2 12 / cam3 78 / cam4 8。
- **不要把 aligned 与 native 行号对齐**：aligned 是重采样网格（示例 S5011：512 行/12.8 s），native/正典是原始异步行（411 行/13.8 s），行数与时基都不同。
- **不要把 ADC 当牛顿**：正典与 4dataset 均为 `source_sensor_units`，没有 N/cm² 或 N 的换算；`value_max` 可达 23072（远大于 4095）。未标定前不要计算绝对受力、CoP 或跨设备力比较。
- **不要把 S1–S4 重新并入**：132 会话的 `wall_time_day_s/native_receive_time_s` 全为 NaN；April 原始 CSV 不存在；隔离清单见 `experiments/subject_specificity_pilot/quarantine_invalid_S1_S4/quarantine_manifest.csv`。
- **不要把两套 SMPL 混用**：`smpl_canonical` 是完整拟合产物，`smpl_4dataset` 是精简训练版；帧数与姿势数组对应，但字段语义和文件集合不同。
- **不要把 `tactile_4dataset_config/calibration` 当压力标定**：它和 `config/calibration` 都是相机/时间标定；压力只有传感器布局与时间索引，没有力标定。

---

## 3. 覆盖表

### 3.1 自采触觉（正典 v3.1）

理想覆盖为 10 人 × 11 动作 × 3 rep = 330 会话；实际 313。

| 受试者 | 日期 | 会话数 | 覆盖问题 | 左足空行会话 |
|---|---|---:|---|---:|
| S5 | 20260804 | 33 | 满 | 0 |
| S6 | 20260804 | 33 | 满 | 0 |
| S7 | 20260804 | 17 | 动作 07–11 缺；动作 05 只有 2 rep | 0 |
| S8 | 20260807 | 33 | 动作 08–11 左足全空（12 会话） | 12 |
| S9 | 20260808 | 33 | 左足全空 | 33 |
| S10 | 20260808 | 33 | 动作 01–07 左足空 | 19 |
| S11 | 20260808 | 33 | 满 | 0 |
| S12 | 20260808 | 32 | 动作 05 只有 2 rep | 0 |
| S13 | 20260810 | 33 | 满 | 0 |
| S14 | 20260810 | 33 | 满 | 0 |

- 受试者×动作单元：105 个（S7 缺 5 个动作）；其中 103 个满 3 rep，2 个只有 2 rep（S7 动作 05、S12 动作 05）。
- **左足空行共 64 个会话**：S9 全部 33、S10 动作 01–07 共 19、S8 动作 08–11 共 12。这 64 个会话的 `wall_time_day_s` 也全为 NaN；右足全部非空（右足行数范围 98–587）。**用户 2026-12-06 确认：左足空行同样源于记录异常后的清理，不应插补或用 0 填充。**
- 预实验 `REPORT.md` 只写了“S9、S10 在动作 03/04 左足为空”，低估了左足缺口；本次逐文件核对后的数字以上表为准。

### 3.2 MovePort（25 受试者）

图例：数字 = 试次数（每个试次 1 个 AVI + 5 个 CSV：mocap/cop/emg/imu/ips）；**[缺]** = 目录存在但 0 文件或目录不存在。总计 392 试次、1960 CSV、392 AVI。

| 受试者 | still | forward | back | halfsquat | T-normal | T-leghigh | T-drag | ground_gait | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | 1 | 6 | 2 | 3 | [缺] | 15 |
| 2 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 3 | 2 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 15 |
| 4 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 5 | 1 | 1 | 1 | 1 | 8 | 2 | 2 | [缺] | 16 |
| 6 | 1 | 1 | 1 | 1 | 7 | 2 | 2 | [缺] | 15 |
| 7 | 1 | 1 | 1 | 1 | 8 | 2 | 6 | [缺] | 20 |
| 8 | 1 | 2 | 1 | 1 | 6 | 2 | 2 | [缺] | 15 |
| 9 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 10 | 1 | 1 | 1 | 1 | 6 | 2 | 3 | [缺] | 15 |
| 11 | 1 | 1 | 1 | 1 | 6 | 4 | 2 | [缺] | 16 |
| 12 | 1 | 1 | 1 | 1 | 7 | 2 | 2 | [缺] | 15 |
| 13 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 14 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 15 | 1 | 1 | 2 | 1 | 8 | 5 | 2 | [缺] | 20 |
| 16 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 17 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | [缺] | 14 |
| 18 | 1 | **[缺]** | 1 | 1 | 6 | 2 | 2 | [缺] | 13 |
| 19 | 1 | **[缺]** | 1 | 1 | 6 | 2 | 2 | [缺] | 13 |
| 20 | 2 | **[缺]** | 1 | 1 | 7 | 2 | 2 | [缺] | 15 |
| 21 | 1 | **[缺]** | 1 | 1 | 3 | 4 | 2 | [缺] | 12 |
| 22 | 1 | 1 | **[缺]** | 1 | 10 | 2 | 5 | [缺] | 20 |
| 23 | 1 | **[缺]** | 1 | **[缺]** | 14 | 3 | 1 | [缺] | 20 |
| 24 | 1 | 1 | 1 | **[缺]** | 7 | 2 | 5 | [缺] | 17 |
| 25 | 3 | 2 | 3 | 1 | **[缺]** | **[缺]** | **[缺]** | 13 | 22 |
| **合计** | **29** | **22** | **27** | **23** | **163** | **56** | **59** | **13** | **392** |

- 缺条件受试者：back 缺 S22；forward 缺 S18/S19/S20/S21/S23；halfsquat 缺 S23/S24；treadmill 三项缺 S25。
- S25 是唯一痉挛性截瘫受试者，只有 `ground_gait`，没有 treadmill 三项；不能与 S1–S24 的健康受试者直接做同条件比较。
- CSV 为“通道×帧”转置格式：首列是通道名（如 `IJ_x`、`L_force`、`R_Vlat`），首行是帧号；没有时间列。各模态通道数不同（抽样：mocap 78、cop 10、emg 16、imu 54、ips 682），帧数也不同（同一试次 mocap/imu 6391、cop/ips 3834、emg 127820），说明各模态采样率不同、未预对齐。

### 3.3 UnderPressure（S1–S10）

| 受试者 | insoles 序列 | sync.csv 序列 | mocap (.mvnx) 序列 | 配对序列 | 仅 mocap 多出 |
|---|---:|---:|---:|---:|---|
| S1 | 21 | 21 | 21 | 21 | 0 |
| S2 | 22 | 22 | 22 | 22 | 0 |
| S3 | 22 | 22 | 22 | 22 | 0 |
| S4 | 21 | 21 | 23 | 21 | 2（`HoppingRightFoot`、`JogForwards`） |
| S5 | 22 | 22 | 22 | 22 | 0 |
| S6 | 22 | 22 | 22 | 22 | 0 |
| S7 | 22 | 22 | 22 | 22 | 0 |
| S8 | 22 | 22 | 22 | 22 | 0 |
| S9 | 22 | 22 | 23 | 22 | 1（`WalkRandomNormal`） |
| S10 | 22 | 22 | 22 | 22 | 0 |
| **合计** | **218** | **218** | **221** | **218** | **3** |

- 每人 `moticon.txt/`、`sync.csv/`、`xsens.mvnx/` 是**目录名**，其下才是序列文件。
- 每人 insoles 与 mocap 的序列交集 = 21 或 22，合计 218；没有“仅 insoles”的序列。
- `subjects.csv` 提供性别、年龄、身高、鞋长、臂长、体重、鞋垫尺码，可用于静态属性分析。
- 格式：Moticon TXT 为 100 Hz（示例 `0.00,0.01,0.02...`），每脚 16 个压力格（N/cm²）+ 3 轴加速度 + 3 轴角速度 + 总力 N + CoP；`sync.csv` 为 `obj,start,stop`；`.mvnx` 是 Xsens MVN 的 XML（示例 `frameRate="240"`），不是 zip。

---

## 4. 已知硬约束

1. **subject 与 date 完全混杂**：每个有效受试者只有一个日期（S5/S6/S7=0804，S8=0807，S9–S12=0808，S13/S14=0810）。同人只有同 visit 内的 3 个 rep，**没有跨 visit、没有重复穿戴、没有跨日重复**。任何“跨人”结论都无法与“跨日/设备状态”分离。
2. **S1–S4 无效**：132 会话 / 264 npz 已隔离；`wall_time_day_s` 与 `native_receive_time_s` 全 NaN；April 原始目录只有空壳，无 pressure CSV/meta。`raw_manifest.csv` 仍有 264 行 S1–S4 记录（管线输入，未改）。
3. **ADC 不是物理力**：48 格读数为传感器原始计数，未标定到 N/cm² 或 N；`value_max` 可超过 4095。不要构造绝对受力、CoP、跨设备力比较；只能做相对压力图/形状/时序分析。
4. **无跨 visit 重复**：这是当前数据最根本的限制；预实验只能证明 within-visit 可分性，不能证明跨穿戴稳定。
5. **左足不完整**：64/313 会话左足 `processed48` 为空（S9 全部、S10 动作 01–07、S8 动作 08–11），这些会话的墙钟也为 NaN；右足完整。双侧分析只有 **249 个会话 / 9 名受试者**（S9 被排除；S8/S10 部分动作缺）。**用户 2026-12-07 确认：没有有效双足信息的会话直接移除，不是有效样本；本次实验只跑双足，不做右足/左足单独的敏感性实验；禁止补 0/插值。**
6. **4dataset 是子集**：224/313，缺失按受试者/动作成块，不是随机缺失；不要把 4dataset 的 224 当作正典全量。
7. **时基不可互换**：raw 相对 `t_us`；正典当日墙钟秒；aligned 40 Hz 网格无墙钟（需索引重建）；native 自带墙钟；SMPL 120 Hz。跨模态对齐必须显式换算，不能按行号。
8. **原始 mocap 不在 `tactile_raw`**：`mocap_ori_c3d/bvh/cmr/trc` 与 `mocap_csv` 目录全部 0 文件；可用的运动真值只有 SMPL 正典 npz / 4dataset npz+BVH。
9. **无 RGB/视频**：`tactile_raw` 只有压力 CSV 与 meta；meta 中的相机信息对应未打包的 mp4。
10. **S7/S12 覆盖缺口**：S7 缺动作 07–11、动作 05 仅 2 rep；S12 动作 05 仅 2 rep；105 个 subject×action 单元中 103 个满 3 rep。
11. **MovePort 受试者 25 特殊**：痉挛性截瘫、只有 ground_gait；且多名受试者缺 forward/back/halfsquat/treadmill 条件，跨人条件矩阵不平衡。
12. **UnderPressure 与自采设备不同**：Moticon 16 格/脚、物理单位、100 Hz；自采 48 格、ADC、约 31 Hz。只能作为方法/标定参考，不能直接合并训练。

---

## 5. 代码资产、预实验结论与当前配置

### 5.1 代码资产入口与 README 要点

| 资产 | 入口 | 要点 |
|---|---|---|
| `pipeline/tactile_pipeline/` | `python rebuild.py --package-root <pkg> --output <new_dir> [--verify-reference] [--scan]` | 从 `inputs/raw_manifest.csv`、`inputs/raw_csv/`、`inputs/metadata/` 重放；顺序为故障格修复→脉冲→机载基线→支撑步→质量包烤入；模块 `quality_rules/noise_model/baseline_core/fault_cell/detector/align/quality_rows`；输出 `dataset/<date>/<subject>/<session>/{left,right}.npz`。`reports/full_rebuild_validation.json` 记录 PASS：890 脚、445 录制、9,888,960 个压力值、相对 raw 共改 50,841 值 |
| `pipeline/fixpipe/` | `data_offset_fixpipe/build_offset_table.py`、`corrected_time.py` | offset 修正表：A 类 38 不修、B 类 50 平移、C 类 4 修不动、D 类 48 证据不足；`dt=0.025 s`；表 140 行。README 明确脚本仍指向旧 `/data/fangyuxuan/projects/gait` 中间量；`corrected_time.py` 只读应用 |
| `pipeline/Data_Process/` | `run_pipeline.py <target> {inspect,prepare,alignment,process,validate,preflight,publish}` | 统一 RGB/MOCAP/BVH23/压力；两个输出根（artifacts + dataset）；压力 native 与 aligned 都要质量包与墙钟，缺证据只能受限 native，不能 aligned/publish；不新增质量包/锚点推断；依赖 lizhe 的 `0_Calibration/1_Data` 与 Tactile conda 环境 |
| `config/` | `calibration/<date>.json`、`calibration/*native_to_mocap.json`、`offset_correction.csv`、`lag_fleet*`、`foot_sensor_layout/` | 6 日期相机内参/畸变/外参、棋盘格参数；多种方法的 native→mocap 变换；offset 冻结表与血缘；48 点布局 |
| `tactile_4dataset_config/` | `pressure_time/`、`time_alignment/`、`recording_clocks/`、`foot_sensor_layout/`、`calibration/` | 119 场压力网格时间索引、224 场视觉↔动捕对齐 CSV、各相机原始零点、48 点布局、6 日期相机标定 |

### 5.2 预实验结论（概括，未重跑）

- 产物：`session_manifest.csv`（313 行）、`metadata_audit.json`、`metrics.csv`（20 行）、`results.json`（含每人 recall）、`confusion_matrices.json`、3 张 PNG、4 个可重放脚本。
- 协议：动作 03（慢折返走）/04（快折返走）；按整段录制分组；非重叠 3 s 窗口；特征 S=窗口逐格均值压力图（48 格），D=逐格去均值后一阶差分 RMS + 滞后 1 自相关，D_scaled=按窗口 RMS 缩幅；StandardScaler+PCA 仅在训练折拟合，LogisticRegression；留一录制（leave-one-recording-out）分类。
- 关键结果（chance=0.1，10 人/30 录制）：03 右脚 S 0.933、D 0.967、S+D 1.000；04 右脚 S+D 0.933；双足 S+D+左右相关（8 人）1.000；同日对照（0804/0808/0810）均为 1.000；跨动作 03→04 0.900、04→03 0.967；同人/异人录制质心距离比 0.48（03）、0.53（04）。
- 能建立：within-visit、同动作/跨动作下，10 名有效受试者可被右脚或双足特征高精度区分；同日多主体也可区分，日期不是唯一解释。
- 不能建立：跨 visit/穿戴/日期稳定性（每主体仅一个日期，subject 与 date 完全混杂）；静态“人体属性”（S 只是窗口均值）；纯步态分离（D 未与穿戴/幅值完全解耦）；物理受力/CoP（ADC 未标定）；样本小且测试 rep 与训练 rep 同 visit 相邻。
- 本次修正：`REPORT.md` 只提到 S9/S10 动作 03/04 左足为空；逐文件核对后实际是 **64 个会话左足为空**（S9 全部 33、S10 动作 01–07 共 19、S8 动作 08–11 共 12）。

### 5.3 就绪度表

| 能力/环节 | 状态 | 依据与缺口 |
|---|---|---|
| 触觉正典 v3.1（单 visit） | **就绪** | 313 会话、626 npz，自包含质量包；清洗链路与参考产物在 `pipeline/tactile_pipeline/` |
| 4dataset 三模态（119 aligned + 105 native） | **就绪** | 224 会话；aligned 40 Hz 需按 `pressure_time_index.json` 重建墙钟 |
| SMPL 运动真值 | **就绪** | 正典 305 会话（完整键）；4dataset 224 会话（27 键 + BVH） |
| 相机/时间/鞋垫布局标定 | **就绪** | `config/` 6 日期标定 + `tactile_4dataset_config/` 时间索引/对齐/布局 |
| 48 格物理布局 | **就绪** | `foot_sensor_layout` 的 dots/curve，已验证 dot_index=通道+1、row-major 4×12 |
| within-visit 受试者可分性预实验 | **就绪** | 10 人 03/04 动作，balanced acc 0.90–1.00；但仅 within-visit |
| 跨 visit / 重复穿戴稳定性 | **未就绪** | 数据不存在；需要补采同一人多日/多次穿戴 |
| 压力到物理力的标定 | **未就绪** | 只有 ADC 与传感器布局，没有 N/cm² 标定文件或砝码/测力台数据 |
| 原始 mocap（c3d/trc/bvh）与 RGB | **未就绪** | `tactile_raw` 的 mocap 目录为空，视频未打包；只有 SMPL 拟合结果 |
| `pipeline/Data_Process` 全链 | **部分** | 代码在，但依赖 `/data/lizhe/projects/Tactile` 的 `0_Calibration/1_Data` 与 GPU 环境；本拷贝不能直接跑七步 |
| `pipeline/fixpipe` | **部分** | 审计文档与表齐全；`build_offset_table.py` 仍指向旧 `gait` 工作区中间量 |
| MovePort 复现/适配 | **完成（姿态聚焦）** | 数据完整（25 人/392 试次）；`experiments/repro_moveport/` 已产出 4 组 × intra/inter × LDA/linear；`experiments/posture_benchmark/` 补跑 CNN 并做跨数据集汇总 |
| UnderPressure 复现/适配 | **完成（数据层 + adapted 基准）** | 数据完整（10 人/218 配对序列）；`datasets/underpressure/processed_v1/` 对齐层就绪；`experiments/posture_benchmark/` 做了 adapted IPS 四类移动模式任务；官方模型未复现（用户不需要） |
| Step2Motion | **阻塞** | 目录为空；数据入口需登录，未下载 |
| 统一数据根/环境变量 | **未就绪** | 多个脚本硬编码绝对路径；无 `DATA_ROOT` 配置 |

**一句话判断**：单 visit 的“触觉正典 + SMPL + 4dataset 三模态”已经可训练/可复现；跨 visit、重复穿戴、物理力标定、原始 mocap/RGB 四块仍缺数据或标定。当前最该补的是**同一受试者多日/多次重新穿戴**，否则“测量差异 vs 步态差异”无法拆开。

---

## 6. 目录整理建议（只建议，不执行）

### 6.1 建议目标结构

```text
tauch_cali/
  README.md
  PROJECT_INVENTORY.md
  datasets/README.md
  docs/                     # 1.md、参考 PDF、盘点/决策文档
  data/                     # 可选：只放稳定路径约定或软链，不物理搬大文件
  third_party/              # MovePort/、UnderPressure/ 代码仓
  pipeline/                 # tactile_pipeline、fixpipe、Data_Process
  experiments/              # subject_specificity_pilot、repro_*
  inventory/                # 机器可读清单
  archive/                  # 历史审计、空 z_notes、过期说明
```

### 6.2 具体建议与风险

| 建议 | 做法 | 风险/前置条件 |
|---|---|---|
| `third_party/` | 把 `MovePort/`、`UnderPressure/` 代码仓移到 `third_party/`，与数据分离 | MATLAB 工具箱默认从当前目录找 `data/`；UnderPressure 默认 `./dataset`；移动会让现有复现脚本失效。建议复现完成后再动 |
| `docs/` | 把 `1.md`、参考 PDF、历史盘点放入 `docs/`；`README.md` 保留在根 | `1.md` 被对端当讨论记录引用，移动前确认引用路径 |
| `data/` | **不要**物理搬 `tactile_*`、`smpl_*`、`datasets/*`；用 `TAUC_DATA_ROOT` 或根级软链接统一入口 | 预实验 `probe.py/inventory.py` 硬编码 `ROOT=/home/data/fangyuxuan/projects/tauch_cali`；直接搬会断 |
| `experiments/repro_*/` | 统一结构：`README.md`、`src/`、`results/`、`logs/`、`figs/`、`.gitignore` 排除 `.venv` | 当前 `repro_underpressure/.venv` 已超过 1 GB；不要提交或复制 |
| `pipeline/legacy/` | 把 `fixpipe/`、`Data_Process/` 标注为“历史/外部依赖”，或在 README 顶部写明不可独立运行 | 两者含审计证据，移动会影响文档中的相对引用；不建议现在合并 |
| `pipeline/data/dataset/` 890 npz | 保留为**冻结参考**；如空间紧张，改为按 hash 校验的外部参考 | `rebuild.py --verify-reference` 依赖它；删除后无法逐数组回归 |
| S1–S4 隔离物 | 保持在 `experiments/subject_specificity_pilot/quarantine_invalid_S1_S4/`，并在 `datasets/README.md` 说明 | 不要移回 `tactile_canonical_v31/`；否则 313 变 445、下游统计失真 |
| `datasets/*/raw` | 保留 zip/rar 作为可复现源；空间紧张时先校验 md5 再转冷存储 | MovePort raw 4.43 GB、UnderPressure raw 3.03 GB；删除后需重新走代理下载 |
| `z_notes/` | 空目录，建议删除或改为 `archive/notes/` | 当前无内容，无风险 |
| `inventory/` | 保留并纳入版本管理；每次数据变更后重生成 | `inventory/build_inventory.py` 已固化，可直接重跑 |
| `datasets/README.md` | 已生成；后续数据集变更同步更新 | 来源/许可信息目前以查到的为准，未核实项已标注 |

### 6.3 迁移风险排序

1. **高**：`tactile_canonical_v31`、`tactile_4dataset`、`smpl_*` 的目录层级被 pilot、pipeline、4dataset 配置同时假定；搬动会同时破坏多处。
2. **高**：`experiments/subject_specificity_pilot` 的脚本硬编码项目根；搬项目根直接失败。
3. **中**：`pipeline/Data_Process` 与 `fixpipe` 的绝对路径指向外部工作区；即使不搬也不能独立运行。
4. **中**：MovePort/UnderPressure 的官方代码按“当前目录 + data/dataset”组织；改目录需要适配层。
5. **低**：`config/`、`tactile_4dataset_config/`、`inventory/` 是小型配置/清单，可安全整理。

---

## 7. 校验记录（本次）

- npz：正典 626 个全部可 `np.load`（含 64 个 0 行左足）；4dataset 119 aligned + 105 native 全部可读；SMPL 305 + 224 全部可读；抽样核对键、dtype、形状。
- CSV：raw 626 个全部校验表头 `frame_idx,t_us,1..48`、50 列、行数与 `meta.json` 的 `frame_count` 一致（0 例外）；MovePort 抽样 5 模态，转置矩阵格式确认。
- mvnx：221 个均为 XML（`<?xml ...?>`），抽样 `ElementTree.parse` 成功；不是 zip。
- zip：`datasets/moveport/raw/25.zip` 做 `unzip -t`，无错误。
- rar：20 个文件存在且大小与下载脚本预期一致；未解压。
- BVH：224 个文件均存在，首行 `HIERARCHY`；未逐帧解析。
- 未做：全量 MovePort CSV 逐行读取（16 GB，避免卡死）；全量 mvnx XML 解析（约 7.5 GB）；rar 解压校验。

---

## 8. 产物索引

- 本文：`/home/data/fangyuxuan/projects/tauch_cali/PROJECT_INVENTORY.md`
- 数据集说明：`/home/data/fangyuxuan/projects/tauch_cali/datasets/README.md`
- 机器可读清单：
  - `inventory/dataset_roots.csv` — 顶层目录字节数/文件数/状态
  - `inventory/canonical_sessions.csv` — 313 会话逐条：日期/受试者/动作/rep/左右行数/空足/墙钟/是否在 4dataset/SMPL
  - `inventory/moveport_conditions.csv` — 25 受试者×8 条件的试次/CSV/AVI/字节
  - `inventory/underpressure_sequences.csv` — 10 受试者的 insoles/mocap/sync/配对/差集
  - `inventory/sample_validation.csv` — 抽样文件的可读性与格式证据
  - `inventory/build_inventory.py` — 上述 CSV 的重生成脚本（只读数据）
