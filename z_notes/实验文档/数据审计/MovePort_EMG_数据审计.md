# MovePort EMG 数据审计表

- 审计范围：`data/moveport/extracted/<subject>/<condition>/emg_*.csv` 全部 392 个文件。

- 审计日期：2026-12-20

## 1. 文件格式与通道映射

- 文件数：392；总大小 8,223.28 MB；总帧数 32,253,657；按 2000 Hz 计总时长 16,126.8 s（约 4.48 h）。

- CSV 为转置表：第一行为帧索引 `0..N-1`；后续 16 行为 16 个通道，首列为通道名，其余列为样本；所有 392 个文件均为 16 行通道 × N 帧。

- 全部 392 个文件的 16 个通道名及顺序一致，均为：

  - row 0: `R_Vlat`（R, Vlat）
  - row 1: `R_RF`（R, RF）
  - row 2: `R_ST`（R, ST）
  - row 3: `R_TA`（R, TA）
  - row 4: `L_Vlat`（L, Vlat）
  - row 5: `L_RF`（L, RF）
  - row 6: `L_ST`（L, ST）
  - row 7: `L_TA`（L, TA）
  - row 8: `R_MG`（R, MG）
  - row 9: `R_LG`（R, LG）
  - row 10: `R_SOL`（R, SOL）
  - row 11: `R_IL`（R, IL）
  - row 12: `L_MG`（L, MG）
  - row 13: `L_LG`（L, LG）
  - row 14: `L_SOL`（L, SOL）
  - row 15: `L_IL`（L, IL）

- 规范双侧视图 `[N,2,8]`（侧别顺序 `(left,right)`）：
  - left: `L_Vlat(row4), L_RF(row5), L_ST(row6), L_TA(row7), L_MG(row12), L_LG(row13), L_SOL(row14), L_IL(row15)`
  - right: `R_Vlat(row0), R_RF(row1), R_ST(row2), R_TA(row3), R_MG(row8), R_LG(row9), R_SOL(row10), R_IL(row11)`

- 原始 CSV 行序不是左8/右8，而是按大腿/小腿肌群分组交错排列，使用前必须按通道名映射。

## 2. 有符号性、单位与采集预处理（可核实内容）

- README 声明：EMG 采样率 2000 Hz，单位 `Microvolts`，每列含 8 muscles on each leg 的 raw data。README 未给出滤波、陷波、高通/低通、去直流或硬件预处理参数；文件内无额外元数据。

- 全量数值审计（392 文件）：数值为有符号浮点数，无 NaN、无 Inf。每个文件负值样本比例 min/median/max = 0.503 / 0.569 / 0.683；不存在全为正值（已整流）的文件。

- 观测范围：全局 min/max = −3299.90 / +3299.90（µV，按 README 单位）；per-file mean 范围 −207.89..+1.51，median −1.73；per-file std 范围 5.91..802.29，median 44.88。

- 可确认：文件为有符号原始波形，不是整流信号。不可从 README/CSV 元数据确认是否做过模拟前端滤波或陷波；后续处理不得默认已滤波。
- 恒定通道识别必须基于原始值的 `max(r)==min(r)` 或审计标记，不能用浮点 `std==0` 阈值；float32 中心化会在恒定值上产生约 4.88e-4 µV 的伪残差，后续中心化应使用 float64，并对恒定通道直接置 `x=0`、保存原值/偏置。

### 审计中发现的通道异常（事实记录）

- 恒定通道与正常零激活不同：恒定通道是固定偏置、无变化，原始值及均值保留；审计标记以原始值 `max==min` 判定（不依赖浮点 `std==0`）。

- 精确 `ptp==0` 的恒定通道共 21 个文件：

  - S3 的 6 个文件：`L_IL = -3299.899`（constant）；文件为 `back/emg_1, forward/emg_1, halfsquat/emg_1, still/emg_1, still/emg_2, treadmill_normal/emg_high_2`。

  - S20 的 15 个文件：`R_LG = -13.394`（constant）；覆盖 S20 全部 EMG 文件。

- 53 个文件存在至少一个 |数值| ≥ 3200（最大幅值 3299.9）；检查示例文件时该极端值只出现在少数样本点。README 未说明上限来源。
- 健康人四类动作主任务（S1–S24 的 `still/back/forward/halfsquat`）共 92 条 trial；按 0.5 s / 0.25 s 窗口可生成 21,738 个窗口（S1–S17 为 71 条 trial / 16,755 个窗口）。其中 9 条主任务 trial 涉及已知恒定通道：S3 的 5 条（still×2、back、forward、halfsquat）与 S20 的 4 条（still×2、back、halfsquat）；需与正常零激活分开标记，固定偏置可能成为原始波形/均值对象的身份线索。

## 3. 记录长度（EMG 连接帧数；2000 Hz 换算为时长）

| condition | 文件数 | 帧数 min/median/max | 时长 s min/median/max |
|---|---:|---:|---:|
| still | 29 | 8162/123140/169420 | 4.08/61.57/84.71 |
| back | 27 | 10041/126460/144720 | 5.02/63.23/72.36 |
| forward | 22 | 15641/125120/167380 | 7.82/62.56/83.69 |
| halfsquat | 23 | 13461/125740/142540 | 6.73/62.87/71.27 |
| treadmill_normal | 163 | 8521/74120/142640 | 4.26/37.06/71.32 |
| treadmill_leghigh | 56 | 8501/76920/114380 | 4.25/38.46/57.19 |
| treadmill_dragging | 59 | 8321/98680/174740 | 4.16/49.34/87.37 |
| ground_gait | 13 | 2621/4800/6940 | 1.31/2.40/3.47 |
| **all** | **392** | **2621/85170/174740** | **1.31/42.58/87.37** |

- 文件大小范围 0.68–44.65 MB；总帧数 32,253,657（约 4.48 h）。

## 4. 受试者、条件与缺失覆盖（按 EMG 文件实际目录）

| subject | still | back | forward | halfsquat | treadmill_normal | treadmill_leghigh | treadmill_dragging | ground_gait |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | 1 | 6 | 2 | 3 | 0 |
| 2 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 3 | 2 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 4 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 5 | 1 | 1 | 1 | 1 | 8 | 2 | 2 | 0 |
| 6 | 1 | 1 | 1 | 1 | 7 | 2 | 2 | 0 |
| 7 | 1 | 1 | 1 | 1 | 8 | 2 | 6 | 0 |
| 8 | 1 | 1 | 2 | 1 | 6 | 2 | 2 | 0 |
| 9 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 10 | 1 | 1 | 1 | 1 | 6 | 2 | 3 | 0 |
| 11 | 1 | 1 | 1 | 1 | 6 | 4 | 2 | 0 |
| 12 | 1 | 1 | 1 | 1 | 7 | 2 | 2 | 0 |
| 13 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 14 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 15 | 1 | 2 | 1 | 1 | 8 | 5 | 2 | 0 |
| 16 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 17 | 1 | 1 | 1 | 1 | 6 | 2 | 2 | 0 |
| 18 | 1 | 1 | 0 | 1 | 6 | 2 | 2 | 0 |
| 19 | 1 | 1 | 0 | 1 | 6 | 2 | 2 | 0 |
| 20 | 2 | 1 | 0 | 1 | 7 | 2 | 2 | 0 |
| 21 | 1 | 1 | 0 | 1 | 3 | 4 | 2 | 0 |
| 22 | 1 | 0 | 1 | 1 | 10 | 2 | 5 | 0 |
| 23 | 1 | 1 | 0 | 0 | 14 | 3 | 1 | 0 |
| 24 | 1 | 1 | 1 | 0 | 7 | 2 | 5 | 0 |
| 25 | 3 | 3 | 2 | 1 | 0 | 0 | 0 | 13 |

- 受试者：S1–S24 健康受试者（24 人），S25 为痉挛性截瘫受试者（单独一例，协议不同）。

- 健康人 S1–S24 四种动作姿态合计：still 26、back 24、forward 20、halfsquat 22（共 92 条 trial）；四类动作全部齐全的健康受试者为 S1–S17（17 人）。

- 实际缺失姿态：S18/S19/S20/S21/S23 缺 forward；S22 缺 back；S23/S24 缺 halfsquat；S24 的 forward 实际存在。S25 四类姿态均存在（still 3、back 3、forward 2、halfsquat 1）。

- README 缺失说明与本地实际目录存在差异：README 写 “Participants 18, 19, 20 and 24 missing forward”，但实际 S24 forward 存在、S21/S23 forward 缺失、S23/S24 halfsquat 缺失；以本地目录审计结果为准。README 提到的 S21 正常步态低速度缺失在实际中存在（S21 treadmill_normal 仅 high×2、medium×1，无 low）。

- 步态条件：S1–S24 均有 treadmill_normal（每人均有速度后缀 trial，数量 3–14）、treadmill_leghigh（2–5 条）、treadmill_dragging（1–6 条）；ground_gait 仅 S25（13 条，时长 1.31–3.47 s）。

- 多 trial 姿态单元：S3 still×2、S8 forward×2、S15 back×2、S20 still×2；S25 still×3/back×3/forward×2/halfsquat×1；其余健康 subject-posture 单元均为 1 条 trial。

## 5. 可用动作、受试者与录制 split

- **动作类别（原始条件目录名）**：4 类 `still, back, forward, halfsquat`；步态条件 `treadmill_normal, treadmill_leghigh, treadmill_dragging, ground_gait` 为另类条件，不并入这 4 类动作。

- **受试者分组**：健康人主协议 S1–S24（24 域）；S25 病理单例单列，不混入健康人主表。若要求每个测试受试者四类姿态完整，则用 S1–S17 共 17 人；若用全部 24 健康人，则需按实际缺失类别处理/跳过缺失类折。

- **录制单位**：每个 `emg_*.csv` 文件为一条 trial，文件后缀为 trial/speed 标识；同一受试者可有多条 trial（姿态重复见上；步态正常速度名含 `low_/medium_/high_`）。没有额外 rep/date 字段。

- **可用 split**：

  - 跨人 inter：按 subject 留一（LOSO）；健康人完整四类子集 S1–S17 可直接做 17-fold 完整 4 类 LOSO；S1–S24 全量需记录缺失姿态折。

  - 人内 intra：由于绝大多数 subject×posture 仅有 1 条 trial，不能按 rep 留一；只能对单 trial 内时间分段做 blocked split（或对所有 trial 做窗口分组），4 个有 2 trial 的单元（S3 still、S8 forward、S15 back、S20 still）可做 trial 留一对照。

  - 身份读出：受试者 ID 需要在同一动作/条件内按 trial 分组；姿态 trial 数不均（1 或 2 条），身份协议需说明是否使用全部姿态子集或平衡 trial。

  - 步态任务：24 健康人均具备 treadmill_normal/leghigh/dragging，可按 subject 做 LOSO；normal 内部有 low/medium/high 速度后缀（S21 缺 low），leghigh/dragging 多 trial 可按 trial 分组；S25 ground_gait 单独。


## 6. 逐文件明细

- 392 个文件的逐文件数值/长度/异常审计见同目录 `MovePort_EMG_逐文件审计.csv`。

