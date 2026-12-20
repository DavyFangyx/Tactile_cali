> 注（2026-12-20）：本文件为早期盘点快照，部分路径沿用旧目录布局（如 `datasets/`、根级 `tactile_raw`）。当前配置与数据放置以仓库根 [SETUP.md](SETUP.md) 和 `z_notes/数据统计说明.md` 为准。

# 数据集清单（datasets / 数据根说明）

- 项目根：`/home/data/fangyuxuan/projects/tauch_cali`
- 盘点日期：2026-12-06
- 说明：本文件记录每个数据集的**绝对路径、来源、版本、大小、许可、结构、消费方式与校验结果**。未核实项明确标注“未核实”，不做推测。
- 总盘点：见 `../PROJECT_INVENTORY.md`；机器可读清单见 `../inventory/`。
- 规模为盘点时快照；复现目录（`experiments/repro_*`、`UnderPressure/dataset/`）由并行 agent 写入，数字会继续变化。

## 0. 总览

| 数据集 | 绝对路径 | 来源/版本 | 压缩包大小 | 解压后大小 | 许可 | 状态 |
|---|---|---|---|---:|---:|---|---|
| 自采触觉原始 | `/home/data/fangyuxuan/projects/tauch_cali/tactile_raw` | 自采 AnySole；2026-04/2026-08 六日期 | 无 | 约 37 MB（939 文件） | 未核实（内部采集） | 部分：313 会话有 CSV；April 空 |
| 触觉正典 v3.1 | `/home/data/fangyuxuan/projects/tauch_cali/tactile_canonical_v31` | 我方清洗管线 v3.1，2026-10-24 定妆 | 无 | 约 56 MB（626 npz） | 未核实（内部数据） | 可用：313 会话 |
| 4dataset 触觉 | `/home/data/fangyuxuan/projects/tauch_cali/tactile_4dataset` | lizhe 4_Dataset，2026-12-03 更新 | 无 | 约 15 MB（329 npz） | 未核实（内部数据） | 可用：224 会话 |
| 4dataset 配置 | `/home/data/fangyuxuan/projects/tauch_cali/tactile_4dataset_config` | 4_Dataset 配套，2026-12 | 无 | 约 1.1 MB（238 文件） | 未核实（内部数据） | 可用 |
| SMPL 正典 | `/home/data/fangyuxuan/projects/tauch_cali/smpl_canonical` | 自采 mocap 的 SMPL 拟合；四日期 0804/0807/0808/0810 | 无 | 2.6 GB（1525 文件，305 npz） | 未核实（内部数据） | 可用：305 会话 |
| SMPL 4dataset | `/home/data/fangyuxuan/projects/tauch_cali/smpl_4dataset` | 4_Dataset 正式 SMPL 27 键 + BVH | 无 | 555 MB（448 文件，224 npz + 224 bvh） | 未核实（内部数据） | 可用：224 会话 |
| MovePort | `/home/data/fangyuxuan/projects/tauch_cali/datasets/moveport` | figshare DOI `10.6084/m9.figshare.25202183.v1`，v1，2024-07-15 | 4.43 GB（25 zip 合计 4,426,616,641 B；含 readme 等共 4,426,623,307 B） | 16.66 GB（16,663,547,905 B） | **未核实**：figshare `license` 字段为空；README 仅要求引用论文 | 可用：25 受试者 / 392 试次 |
| UnderPressure | `/home/data/fangyuxuan/projects/tauch_cali/datasets/underpressure` | `https://files.inria.fr/UnderPressure/`；SCA 2022 / CGF 41.8 | 3.03 GB（3,026,403,968 B，20 rar） | 8.65 GB（8,651,670,140 B） | 数据：**CC BY-NC-SA 4.0**（每人 `license.txt`）；代码：InterDigital Limited Software Evaluation License（仅限非商业研究） | 可用：10 受试者 / 218 配对序列 |
| Step2Motion | `/home/data/fangyuxuan/projects/tauch_cali/datasets/step2motion`（数据为空）；代码 `Step2Motion/` 828 MB | 项目页 `https://vcai.mpi-inf.mpg.de/projects/Step2Motion/`；arXiv:2510.22712 | 0（数据）；828 MB（代码仓，含 dancing/UnderPressure 示例与预训练） | 0 | 未核实（数据未下载） | 数据入口需登录；代码仓已就位，不是正式数据集 |

> `du` 与字节数会有差异（块开销、稀疏文件）。本表“大小”优先用实际字节数；顶层汇总用 `du -sh` 的近似值。

---

## 1. 自采触觉原始 `tactile_raw`

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/tactile_raw`
- 来源：我方 AnySole 采集；六个日期 `20260419 / 20260422 / 20260804 / 20260807 / 20260808 / 20260810`
- 版本：采集侧原始 CSV（未清洗）
- 大小：约 37 MB（`du`）；24.3 MB（文件字节和）；939 文件 = 626 CSV + 313 JSON
- 许可：未核实（内部采集数据）

### 目录结构

```text
tactile_raw/
  20260419/  S1/  rec20260419_..._S1xx_x/{pressure_left.csv,pressure_right.csv,meta.json}
             mocap_ori_c3d/ mocap_ori_bvh/ mocap_ori_cmr/ mocap_ori_trc/ mocap_csv/   # 全部为空
  20260422/  S2/ S3/ S4/  ...（同上）
  20260804/  S5/ S6/ S7/  ...
  20260807/  S8/  ... + rec20260807_165200_calibration_1/（空）
  20260808/  S9/ S10/ S11/ S12/  ...
  20260810/  S13/ S14/  ...
```

- 会话命名：`rec<日期>_<时刻>_<姓名>_S<主体><动作>_<rep>`；S3/S4 为 `姓名S<主体><动作>_<rep>`（无下划线，命名不一致）。
- CSV 表头：`frame_idx,t_us,1,...,48`；`t_us` 为相对录制起点的微秒；48 列为 ADC 整数。
- `meta.json`：`started_at_iso`、`epoch_wall_utc_iso`、`subject`、`pressure[{sensor_id,file,frame_count}]`、四路相机信息（mp4 未打包）。

### 覆盖与缺口

- 445 个会话目录；**313 个有 CSV/meta**（August）；April 的 132 个目录（S1 33、S2/S3/S4 各 33）为空。
- 313 个有文件会话全部同时具备 `pressure_left.csv`、`pressure_right.csv`、`meta.json`（0 缺失）。
- `mocap_ori_c3d/bvh/cmr/trc` 与 `mocap_csv` 目录全部 0 文件；视频（mp4/jpg）未打包。

### 如何被消费

- `pipeline/tactile_pipeline/rebuild.py` 的输入副本在 `pipeline/tactile_pipeline/inputs/raw_csv/` 与 `inputs/metadata/`（890 脚 = 445 会话 × 2 侧），不直接读本目录；本目录用于回源核对。
- S1–S4 的 April 目录已不可用；对应 264 行仍在 `pipeline/tactile_pipeline/inputs/raw_manifest.csv`。

### 校验

- 626 个 CSV 全部读取表头与行数：表头 50 列、`frame_idx,t_us,1..48`；行数与 `meta.json` 的 `frame_count` 全部一致（0 例外）。
- 抽样 S501：411 行、`t_us` 单调、中位 dt 0.031 s、跨度 13.813 s、最大 ADC 871。

---

## 2. 触觉正典 `tactile_canonical_v31`

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/tactile_canonical_v31`
- 来源：`pipeline/tactile_pipeline/rebuild.py` 清洗产物
- 版本：`schema_version = native_faultrepair_impulse_airborne_baseline_step.v3`（v3.1 定妆 2026-10-24，行级质量包烤入 npz）
- 大小：约 56 MB；626 npz = 313 会话 × `left.npz/right.npz`
- 许可：未核实（内部数据）

### 目录结构

```text
tactile_canonical_v31/
  20260804/S5/S5011/{left.npz,right.npz}
  20260804/S6/...
  20260804/S7/...（17 会话）
  20260807/S8/...
  20260808/S9/ S10/ S11/ S12/...
  20260810/S13/ S14/...
  # 20260419、20260422 仅剩空目录（S1–S4 已隔离）
```

### 字段（22 键）

- 处理阶段：`original48`、`fault_repaired48`、`impulse_only48`、`denoised48`、`constant_corrected48`、`processed48`、`estimated_baseline48`、`constant_baseline48`
- 行/时间：`source_row0`、`native_receive_time_s`、`wall_time_day_s`
- 行级质量：`row_alignment_eligible`、`row_temporal_eligible`、`temporal_segment_id`、`cell_valid`、`cell_review_flags`、`row_quality_flags`
- 烤入质量包：`{side}_t_us`、`{side}_raw_t_us`、`{side}_valid`、`{side}_fake`
- 元数据：`schema_version`

`processed48` 为 float64、形状 `(N,48)`；单位是原始 ADC 计数，不是物理力。

### 覆盖

- 10 受试者 S5–S14，313 会话；103/105 个 subject×action 单元满 3 rep。
- 64 个会话左足为 0 行（S9 全部 33、S10 动作 01–07 共 19、S8 动作 08–11 共 12），且这些会话 `wall_time_day_s` 全 NaN；右足全部非空。**用户 2026-12-06 确认：这是部分受试者触觉记录异常后被清理的结果，不应插补或用 0 填充。**
- **双足有效样本（用户 2026-12-07 确认）**：只有左右都非空的 **249 会话 / 9 名受试者**（S9 排除；S8/S10 部分动作缺）；无有效双足信息的会话直接移除，不是有效样本。本次实验只跑双足，不做右足/左足单独的敏感性实验。

### 如何被消费

- `experiments/subject_specificity_pilot/probe.py` 直接读 `processed48` 与 `wall_time_day_s`。
- `pipeline/tactile_pipeline/data/dataset/` 是同一管线的 890 npz 参考输出（445 会话，含 S1–S4），用于 `rebuild.py --verify-reference`；不要把两者混为当前正典。

### 校验

- 626 个 npz 全部可 `np.load`；抽样检查 dtype/形状/有限值。
- 与原 `raw_csv` 的血缘：抽样 S5021 与 `tactile_4dataset/native/20260804/S5/S5021/left.npz` 的 `processed48` **逐值相等**（537×48）。

---

## 3. 4dataset 触觉 `tactile_4dataset`

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/tactile_4dataset`
- 来源：lizhe 4_Dataset 正式库（2026-12-03 更新）
- 版本：三模态筛后正式库；aligned 40 Hz + native 异步
- 大小：约 15 MB；329 npz = 119 aligned + 105 native ×2 侧
- 许可：未核实（内部数据）

### 目录结构

```text
tactile_4dataset/
  20260804/S5/S5011/pressure_48.npz        # 40 Hz aligned
  20260804/S6/... 20260807/S8/...
  20260808/S10/ S11/ S12/...              # 注意：无 S9
  20260810/S13/ S14/...
  native/
    20260804/S5/S5021/{left.npz,right.npz}  # 原生异步
    ...
```

### 字段

**aligned `pressure_48.npz`（10 键）**

| 字段 | 类型/形状 | 说明 |
|---|---|---|
| `frame_id` | int64 (N,) | 0..N-1 网格下标，**不是时间** |
| `left48`, `right48` | float32 (N,48) | 重采样后的左右脚 48 格 |
| `valid`, `fake` | uint8 (N,) | 行级有效/伪造标记 |
| `unit` | str | 全部为 `source_sensor_units`（ADC） |
| `value_min`, `value_max` | float32 | 本场值域；`value_max` 可到 23072 |
| `source_time_column` | str | `t_us` |
| `alignment_method` | str | `nearest_values_absolute_t_us` |

N 范围 130–733，中位 375；按 40 Hz 计约 3.25–18.3 s。无墙钟列。

**native `{left,right}.npz`（26 键）**

`processed48`(N,48, float64)、`source_row0`、`native_receive_time_s`、`wall_time_day_s`、`row_alignment_eligible`、`row_temporal_eligible`、`temporal_segment_id`、`row_quality_flags`、`cell_valid`、`cell_review_flags`，以及 `session_id/date/subject/recording_name/foot/sampling_mode/clock_basis/unit/schema_version/source_schema_version/quality_class/quality_reason/quality_*` 元数据。`sampling_mode=native_async`，`clock_basis=csv_t_us_plus_recording_started_at_day_s`。

### 覆盖与会话关系

- 224 会话，全部是 `tactile_canonical_v31` 的子集；正典多出 89 个。
- aligned 119 与 native 105 互斥，并集 224。
- 4dataset 缺失按受试者：S5 1、S6 0、S7 0、S8 13、S9 33、S10 20、S11 8、S12 2、S13 7、S14 5。
- **缺口原因（用户 2026-12-06 确认）**：部分受试者触觉记录异常，相关会话已被清理掉；不是下载不全或随机缺失，不要试图恢复。

### 时基

- aligned：按 `tactile_4dataset_config/pressure_time/pressure_time_index.json` 重建：
  `target_wall_time_s[i] = first_frame_wall_s + frame_id[i] / fps`，`fps=40.0`。
- native：npz 内直接有 `wall_time_day_s`，约 30 Hz 异步。
- 两者都**不**保证与 RGB 四相机或 120 Hz SMPL 逐帧同步。

### 如何被消费

- 训练/评估的多模态压力输入；aligned 用于统一时间网格，native 用于保留原始异步与墙钟。
- `tactile_4dataset_config/` 的 `time_alignment`（224 CSV）、`recording_clocks`、`pressure_time` 配套使用。

### 校验

- 119 aligned + 105 native 全部可读；aligned 元数据唯一值统计：`unit` 全部 `source_sensor_units`，`alignment_method` 全部 `nearest_values_absolute_t_us`，`source_time_column` 全部 `t_us`。
- 抽样 S5011：aligned 512 行/12.8 s；同会话正典 411 行/13.813 s，说明对齐版经过重采样/补齐，不能按行号对应。

---

## 4. 4dataset 配置 `tactile_4dataset_config`

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/tactile_4dataset_config`
- 来源/版本：4_Dataset 配套（2026-12）
- 大小：约 1.1 MB，238 文件
- 许可：未核实
- 内容：
  - `pressure_time/pressure_time_index.json` + `README.md`：119 场 aligned 的时间重建索引；`selected_camera` 分布 cam1 21 / cam2 12 / cam3 78 / cam4 8；`clock_anchor_camera=3`。
  - `time_alignment/<date>/<session>.csv`：224 个，字段 `标记,视觉时间(s),视觉帧,动捕时间(s),动捕帧,偏移量(s),会话编号,导出时间`；相对秒，需零点换算。
  - `recording_clocks/recordings.json`：各相机原始首图毫秒零点。
  - `foot_sensor_layout/`：左右脚 48 点归一化坐标 + 200 点足型轮廓；已验证 `dot_index = 通道号 + 1`，4 宽 × 12 长 row-major，row0=外侧。
  - `calibration/<date>.json`：6 个日期的相机内参/外参（与根 `config/calibration` 同源）。

---

## 5. SMPL 正典 `smpl_canonical`

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/smpl_canonical`
- 来源：自采 mocap 的 SMPL 拟合（`mocap_ori_c3d` 命名目录）
- 版本：完整键拟合产物
- 大小：2.6 GB；1525 文件 = 305 npz + 1220 JSON（每会话 4 个：`bvh_validation.json`、`motion_quality.json`、`conversion_manifest.json`、`smpl_validation.json`）
- 许可：未核实（内部数据）

### 结构

```text
smpl_canonical/
  0804/0804smpl/mocap_ori_c3d/S5011/motion_neutral_smpl.npz + 4 json
  0807/0807smpl/...   （33 会话）
  0808/0808smpl/...   （122 会话）
  0810/0810smpl/...   （66 会话）
```

### 字段（57 键）

- 姿态：`poses`(T,72)、`trans`(T,3)、`betas`(10)、`joints`(T,24,3)、`joints_rest`、`root_orient`、`pose_body`(T,63)
- marker：`markers`(T,53,3)、`marker_labels`(53)、`marker_valid`、`markers_obs/sim`、`markers_obs_dense/sim_dense`、`latent_labels`、`markers_latent`、`fit_valid`、`raw_fit_valid`、`root_branch_*`
- 诊断：`fit_marker_3d_rmse_mm`、`raw_marker_3d_rmse_mm`、`coordinate_handedness_status`、`root_branch_repair_status`、`joint_continuity_status`、`input_data_quality_status`
- 源信息：`mocap_frame_rate`、`mocap_time_length`、`source_frame_indices/numbers/times_s`、`mocap_to_smpl`、`source_to_mosh`、`raw_c3d_to_smpl`、`source_mocap_path/sha256`、`marker_layout_path/sha256`、`surface_model_path/sha256`、`pose_body_prior_path/sha256`

### 覆盖

- 305 会话 / 376,646 帧；0804 84 会话 111,755 帧；0807 33/38,210；0808 122/147,820；0810 66/78,861。
- 与触觉正典：304 个会话共有；9 个触觉会话无 SMPL（`S10032,S10052,S10061,S9043,S9052,S9053,S9093,S9102,S9111`）；1 个 SMPL 会话不在触觉正典（`S7052`）。

### 如何被消费

- 下游姿态/运动回归的 GT；与触觉按 session 对齐（需自行按时间戳换算，不能按行号）。

### 校验

- 305 npz 全部可读；抽样 S5011：`poses=(1620,72)`、`joints=(1620,24,3)`、`markers=(1620,53,3)`、120 Hz。

---

## 6. SMPL 4dataset `smpl_4dataset`

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/smpl_4dataset`
- 来源/版本：4_Dataset 正式 SMPL（27 键）+ SMPL-24 BVH
- 大小：555 MB；448 文件 = 224 npz + 224 bvh
- 许可：未核实（内部数据）

### 结构

```text
smpl_4dataset/
  20260804/S5011/motion_neutral_smpl.npz
                /motion_smpl24_blender_world_m.bvh
  20260807/ 20260808/ 20260810/...
```

### 字段（27 键）

`betas`(10)、`poses`(T,72)、`trans`(T,3)、`joints`(T,24,3)、`joints_rest`(24,3)、`gender`、`surface_model_type`、`skeleton`、`hierarchy_schema`、`joint_names`(24)、`joint_parents`(24)、`model_units`、`source_units`、`coordinate_system`、`mocap_to_smpl`、`raw_c3d_to_smpl`、`mocap_frame_rate`、`mocap_time_length`、`source_mocap_frame_rate`、`source_frame_indices`、`source_frame_numbers`、`source_frame_start`、`source_frame_step`、`source_frame_stop_exclusive`、`source_frame_times_s`、`source_mocap_sha256`、`surface_model_sha256`。

### 覆盖

- 224 会话 / 273,733 帧；0804 82/109,860；0807 20/21,729；0808 68/78,364；0810 54/63,780。
- 与 `tactile_4dataset` 224 会话完全一致；与 `smpl_canonical` 是子集关系（81 个正典会话被精简掉）。

### 如何被消费

- 多模态训练的标准运动分支；BVH 可直接进 Blender/动画工具。

### 校验

- 224 npz 与 224 bvh 均存在；npz 全部可读；BVH 首行 `HIERARCHY`（未逐帧解析）。

---

## 7. MovePort

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/datasets/moveport`
- 代码仓：`/home/data/fangyuxuan/projects/tauch_cali/MovePort`（MATLAB 工具箱，git clone）
- 来源/版本：
  - 数据：figshare DOI `10.6084/m9.figshare.25202183.v1`（article 25202183，v1，2024-07-15）
  - 论文：IEEE TNSRE 2024，DOI `10.1109/TNSRE.2024.3429637`
  - 代码：`https://github.com/Open-EXG/MovePort`（原 Open-EMG/MovePortToolbox）
- 下载：2026-12-04，经本地代理 `127.0.0.1:10809`；25 个 zip + `readme.txt`
- 大小：25 个 zip 合计 4,426,616,641 B，含 readme/log 等 raw 目录共 4,426,623,307 B（4.43 GB）；解压后 16,663,547,905 B（16.66 GB）
- 许可：**未核实**。figshare 元数据 `license.value/name/url` 均为 `null`；`readme.txt` 与 `MovePort/README.md` 只要求引用论文，没有给出 SPDX/CC 许可。

### 结构

```text
datasets/moveport/
  raw/{1..25}.zip + readme.txt + files.list + download.log
  extracted/<subject>/<condition>/
    mocap_<trial>.csv  cop_<trial>.csv  emg_<trial>.csv
    imu_<trial>.csv    ips_<trial>.csv  video_<trial>.avi
  figshare_article_25202183.json
```

条件：`still`、`forward`、`back`、`halfsquat`、`treadmill_normal`、`treadmill_leghigh`、`treadmill_dragging`、`ground_gait`（仅 S25）。

### 覆盖

- 25 受试者、392 试次、1960 CSV、392 AVI。
- 条件试次：still 29、forward 22、back 27、halfsquat 23、treadmill_normal 163、treadmill_leghigh 56、treadmill_dragging 59、ground_gait 13。
- 缺失：back 缺 S22；forward 缺 S18/S19/S20/S21/S23；halfsquat 缺 S23/S24；treadmill 三项缺 S25；ground_gait 仅 S25。
- S25 是痉挛性截瘫受试者，协议与 S1–S24 健康人不同。

### 格式

- CSV 为“通道×帧”转置矩阵；首列通道名，首行帧号，无时间列。
- 抽样通道数：mocap 78、cop 10、emg 16、imu 54、ips 682；同一试次帧数不同（mocap/imu 6391、cop/ips 3834、emg 127820），说明各模态采样率不同、未预对齐。
- 官方协议：16 EMG @2000 Hz、6 IMU @100 Hz、230 insole pressure/foot @60 Hz、26 marker Qualisys mocap @100 Hz（来自 `datasets/download_manifest.json`）。

### 如何被消费

- `MovePort/` 的 MATLAB demo（步态/姿态/病理步态识别）直接读 `data/<subject>/<condition>/`。
- 当前复现实验目录 `experiments/repro_moveport/` 已有 `run.py`、`results/`（posture、gait_normal_low）与日志；无统一 Python 适配层，结果仍需核对。

### 校验

- 25 个 zip 全部存在；`25.zip` 做 `unzip -t` 无错误；`download.log` 记录 md5 校验通过。
- 1960 CSV = 392 试次 × 5 模态，文件数量自洽；抽样 5 模态均可解析为数值矩阵。

---

## 8. UnderPressure

- 绝对路径：`/home/data/fangyuxuan/projects/tauch_cali/datasets/underpressure`
- 代码仓：`/home/data/fangyuxuan/projects/tauch_cali/UnderPressure`（代码本体约 23 MB；其 `dataset/` 已由并行复现 agent 填充约 1.2 GB，属运行态，不是本数据集的第二份拷贝）
- 来源/版本：
  - 数据：`https://files.inria.fr/UnderPressure/<subject>-<modality>.rar`
  - 论文：SCA 2022 / Computer Graphics Forum 41.8，DOI `10.1111/cgf.14635`
  - 代码：`https://github.com/InterDigitalInc/UnderPressure`
- 下载：2026-12-04，20 个 rar（10 人 × insoles/mocap-mvnx）
- 大小：压缩包 3,026,403,968 B（3.03 GB）；解压后 8,651,670,140 B（8.65 GB）；其中 insoles 629 MB、mocap 7.5 GB
- 许可：
  - 数据：**CC BY-NC-SA 4.0**（每个受试者目录下 `license.txt`）
  - 代码：**InterDigital Limited Software Evaluation License**，仅限基础研究、排除商业用途

### 结构

```text
datasets/underpressure/
  raw/{S1..S10}-{insoles,mocap-mvnx}.rar
  extracted/
    S1-insoles/S1/license.txt
                 /moticon.txt/<Sequence>.txt
                 /sync.csv/<Sequence>.csv
    S1-mocap-mvnx/S1/license.txt
                    /xsens.mvnx/<Sequence>.mvnx
```

注意：`moticon.txt`、`sync.csv`、`xsens.mvnx` 都是**目录名**，其下才是序列文件。

### 覆盖

- 10 受试者 S1–S10（`subjects.csv` 含性别/年龄/身高/鞋长/臂长/体重/鞋垫尺码）。
- 每人 insoles 21–22、sync 21–22、mocap 21–24；合计 insoles 218、sync 218、mocap 221。
- 配对（insoles ∩ mocap）= 218；仅 mocap 多出 3 条：S4 的 `HoppingRightFoot`、`JogForwards`，S9 的 `WalkRandomNormal`。
- 没有“仅 insoles”序列。

### 格式

- Moticon TXT：100 Hz（`0.00,0.01,...`），每脚 16 个压力格（N/cm²）+ 3 轴加速度（g）+ 3 轴角速度（dps）+ 总力（N）+ CoP（归一化 -0.5..0.5）。
- `sync.csv`：`obj,start,stop`，obj 为 `mocap`、`left_insole`、`right_insole`。
- `.mvnx`：Xsens MVN XML（示例 `frameRate="240"`、`segmentCount=23`），**不是 zip**。

### 派生数据：`processed_v1/`（2026-12-06 生成）

- 路径：`datasets/underpressure/processed_v1/`
- 内容：S1–S10 共 **218/218 条配对序列**，全部对齐到 **100 Hz**，合计 1,819,604 帧、约 **1.7 GB**；`index.csv` 与 `manifest.json` 记录每条序列的帧数、同步索引、值域、警告/错误。
- 口径：**raw aligned**，不是 footskate 清理后的运动；`force_bw` / `contact` 是官方压力规则派生字段（每脚 ≥0.10 BW、前/后区域 ≥0.05，平滑后）。
- 每条 `.npz` 字段：`pressure[T,2,16]`、`total_force[T,2]`、`cop[T,2,2]`、`acceleration[T,2,3]`、`angular[T,2,3]`、`joint_quat[T,23,4]`（w,x,y,z）、`joint_pos_global[T,23,3]`、`joint_pos_rel[T,23,3]`、`root_traj[T,3]`、`skeleton[23,3]`、`force_bw[T,2,16]`、`contact[T,2,2]`、`contact_foot[T,2]`，以及 `joint_names`、`mvnx_segment_labels`、`cell_areas`、`insole_size`、`weight_kg`、`sync_*` 等元数据。
- 生成/加载代码：`experiments/underpressure_extract/{updata.py, load.py, check_against_official.py}`；报告：`experiments/underpressure_extract/REPORT.md`。
- 交叉验证：与官方 `preprocess.py` 产物对照，contact 标签 0 个不一致，四元数最大差 9.6e-5，`force_bw` 最大差 1.2e-4。
- 明确排除 3 条仅 mocap、无鞋垫/sync 的序列：S4 `HoppingRightFoot`、S4 `JogForwards`、S9 `WalkRandomNormal`。

### 如何被消费

- `UnderPressure/` 官方 Python 代码期望 `./dataset/S1/{moticon.txt,sync.csv,xsens.mvnx}` 结构；并行复现 agent 已在 `UnderPressure/dataset/` 下准备该结构（约 1.2 GB）。`datasets/underpressure/extracted/` 保留原始解压层级（`S1-insoles/S1/...`），可用于重建，不要直接搬动。
- 只要“姿态 + 压力”而不需要官方模型的，直接用 `datasets/underpressure/processed_v1/` 与 `experiments/underpressure_extract/load.py`。
- `experiments/repro_underpressure/` 保留了已停止的 torch 模型复现尝试（venv、S1 预处理与 demo 说明），未复现论文模型指标。

### 校验

- 20 个 rar 大小与下载脚本预期一致；未解压校验。
- 221 个 mvnx 均为 XML；抽样 `ElementTree.parse` 成功。
- 抽样 Moticon TXT 时间列 0.00/0.01/0.02，确认 100 Hz；218 个 sync CSV 与 insoles 序列一一对应。

---

## 9. Step2Motion

- 数据路径：`/home/data/fangyuxuan/projects/tauch_cali/datasets/step2motion`（**仍为空**）
- 代码仓：`/home/data/fangyuxuan/projects/tauch_cali/Step2Motion`（2026-12-06 从 GitHub tarball 安装，**828 MB**；此前的中断 git clone 已移出）
- 来源：项目页 `https://vcai.mpi-inf.mpg.de/projects/Step2Motion/`；数据入口 `https://gvv-assets.mpi-inf.mpg.de/step2motion/`；代码 `https://github.com/JLPM22/Step2Motion`；论文 arXiv:2510.22712（Eurographics 2026）
- 代码仓内容：
  - `src/`：训练/测试/预处理（`process_underpressure.py`、`process_step2motion.py`、`test_model.py` 等）
  - `models/{UnderPressure,dancing,step2motion}/`：三套预训练权重，各约 14 MB
  - `data/dancing/`：约 76 MB，已预处理 dancing 示例（train/val/test `.pt` + bvh/json/txt）
  - `data/UnderPressure/`：约 704 MB，分卷 zip（`underpressure.zip.001..005` 与 `UnderPressure.zip.001..004` 两套；同名大小写文件 md5 不同，**尚未验证哪套可解压**）
  - `Unity/`、`Resources/`、`skeletons/`、`configs/`
- 许可：未核实
- 状态：正式数据集（`data/step2motion/<clip>/{bvh,json,txt}`）仍未下载；数据入口跳转到 WordPress 登录/注册页，未填写身份、未绕过认证。
- 建议：由用户自行注册后把数据放到 `datasets/step2motion/`，再按 `README.md` 的 `process_step2motion.py` 预处理；代码仓不是正式数据集，`data/dancing` 与 `data/UnderPressure` 仅供跑通流程。

---

## 10. 跨数据集使用注意

1. **单位不同**：自采触觉是 ADC（`source_sensor_units`）；UnderPressure 是 N/cm² / N；MovePort insole 是 230 点压力（具体单位见其 readme/论文，未在本仓库内标定）。不要直接拼接训练。
2. **传感器布局不同**：自采 4×12=48 格；UnderPressure Moticon 16 格/脚；MovePort 230 点/脚。跨数据集只能做特征级/模型级迁移，不能做逐格对应。
3. **采样率不同**：自采约 31 Hz 异步（aligned 40 Hz）；UnderPressure 100 Hz；MovePort EMG 2000 Hz、IMU/mocap 100 Hz、insole 60 Hz。
4. **受试者协议不同**：自采是脚本动作 + 3 rep；MovePort 含健康人 treadmill 与 1 名痉挛性截瘫；UnderPressure 是日常动作/楼梯/跳跃等。跨数据集“受试者特异性”结论不能直接外推。
5. **许可不同**：UnderPressure 数据 CC BY-NC-SA 4.0、代码仅非商业研究；MovePort 许可未标注；自采数据未核实。对外发布/商用前必须逐项确认。

---

## 11. 校验汇总

| 对象 | 方法 | 结果 |
|---|---|---|
| 正典 626 npz | `np.load` 全量 | 全部可读；64 个左足 0 行 |
| 4dataset 119+105 npz | `np.load` 全量 + 元数据统计 | 全部可读；unit/alignment 唯一值符合预期 |
| SMPL 305+224 npz | `np.load` 全量 + 抽样键检查 | 全部可读；120 Hz |
| raw 626 CSV | 表头 + 行数 + meta 对账 | 0 例外 |
| MovePort 1960 CSV | 数量自洽 + 5 模态抽样 | 格式确认；未全量逐行 |
| MovePort 25 zip | `unzip -t` 抽样 | 无错误；日志 md5 通过 |
| UnderPressure 221 mvnx | `file` + XML 抽样解析 | 均为 XML；解析成功 |
| UnderPressure 20 rar | 大小对账 | 与下载脚本一致；未解压 |
| SMPL 224 bvh | 存在性 + 首行 | `HIERARCHY`；未逐帧 |

未做：MovePort 16 GB CSV 全量逐行、UnderPressure 7.5 GB mvnx 全量解析、rar 解压校验、视频解码。原因是只读盘点且避免卡死/占用大量 IO。
