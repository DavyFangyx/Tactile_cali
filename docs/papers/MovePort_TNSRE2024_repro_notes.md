# MovePort 论文复现要点（TNSRE 2024）

- 论文：Jiang X, Li J, Zhu Z, et al. *MovePort: Multimodal Dataset of EMG, IMU, MoCap, and Insole Pressure for Analyzing Abnormal Movements and Postures in Rehabilitation Training.* IEEE TNSRE, 32: 2633–2643, 2024.
- DOI：10.1109/TNSRE.2024.3429637（CC BY 4.0）
- 本目录文件：
  - `MovePort_IEEE_TNSRE_2024.pdf`（从 IEEE 下载的完整版）
  - `MovePort_TNSRE2024_text.txt`（pdftotext 抽取，表格内容缺失）
  - `MovePort_TNSRE2024_p2641_TableIV_V.png`（Table IV、Table V）
  - `MovePort_TNSRE2024_p2642_TableVI_Fig7.png`（Table VI 函数表、Fig. 7 文件结构）

> 用户原始 PDF 文件头为 `z%PDF` 且含约 212 万个 UTF-8 替换字符，二进制流已损坏，无法用于解析；本目录的 PDF 是从 IEEE Xplore 经代理重新下载的。

## 1. 数据与受试者

- 24 名健康受试者（21–35 岁，14 男 10 女）+ 1 名痉挛性截瘫患者（17 岁男，目录编号 25）。
- 17 人完成全部实验，7 人完成约 90%。
- 缺失情况：
  - 18、19、20、24：缺 `forward` 姿态
  - 21：缺 `forward` 姿态、缺 normal gait 低速
  - 22：缺 `back` 姿态
  - 23：缺 `forward`、`halfsquat` 姿态
- 传感器与采样率：
  - 16 路 EMG（每腿 Vlat/RF/ST/TA/MG/LG/SOL/IL），2000 Hz
  - 6 路 IMU（头、骨盆、左右腕、左右脚，每路 9 轴），100 Hz
  - 2 × 230 单元 IPS（Xsensor），60 Hz
  - 26 传感器 Qualisys MoCap，100 Hz
- 数据集总大小 15.5 GB。

## 2. 实验范式

| 会话 | 条件 | 速度/要求 | 每受试者时长 |
|---|---|---|---|
| 1 姿态 | `still` / `forward` / `back` / `halfsquat` | 地面保持 | 每姿态 62.1 ± 12.9 s |
| 2 正常步态 | `treadmill_normal` low / medium / high | 1 / 2 / 3–4 km/h | 94.5±31.4 / 80.1±18.2 / 72.9±16.0 s |
| 3 异常步态 | `treadmill_leghigh` | 2 km/h，模拟刺激过强 | 104.8 ± 32.0 s |
| 3 异常步态 | `treadmill_dragging` | 1 km/h，模拟拖腿 | 85.7 ± 15.4 s |
| 4 病理 | `ground_gait`（仅 25 号） | 自选舒适速度 | 32.1 s |

## 3. 特征提取（复现关键）

- 滑窗宽 50 ms、步长 50 ms。
- 姿态识别：
  - EMG：逐通道 RMS、WL、SSC、ZC → 16×4 = **64**
  - IMU：逐通道窗口均值 → 6×9 = **54**
  - IPS：逐通道窗口均值 → 230×2 = **460**
  - MoCap：以头部传感器为参考重算相对坐标，取窗口均值（25×3），外加原始 26 传感器速度（26×3）→ **153**
- 步态分析：同样特征，但把当前窗口与前 Q=5 个窗口堆叠（共 Q+1=6 个窗口，约 300 ms）。为控制 MoCap 维数，每个窗口只取各传感器速度特征（具体以 MATLAB 代码为准）。

## 4. 标签与评测

- 步态相位：右脚 IPS 总力 > 50 N 判为 stance，否则 swing；每个相位至少 200 ms；检测到相位切换后 cooldown 200 ms。
- 姿态指标：accuracy。
- 步态分段指标：事件 `Stance2swing` 与 `Swing2stance` 的 F1。
  - TP：每个 ground-truth 事件 ±Tol 窗口内第一个正确检测
  - Tol = 0.2 × 该段步态周期中位数
  - FP：容差窗外的检测，或容差窗内首个正确检测之后的多余检测
  - FN：容差窗内未检测到的 ground-truth 事件
- 验证：
  - intra-participant：每人 70% 训练 / 30% 测试
  - inter-participant：留一受试者，其余人训练
- 模型：LDA、linear、CNN。CNN 输入 R×C（R=Q+1；姿态 R=1，步态 R=6）；多模态沿 C 拼接；SGDM，batch 16，最多 10000 次迭代或 30 epoch，训练集 10% 作验证。

## 5. 论文报告的关键数值

### Table V — GDI（不同步态）

| Gait type | GDI |
|---|---|
| Normal gait from healthy subjects | 100.12 ± 11.26 |
| Gait with dragging legs from healthy subjects | 94.07 ± 8.24 |
| Gait with legs raised higher from healthy subjects | 83.16 ± 8.00 |
| Pathological gait from subject with spastic paraplegia | 72.14 |

GDI 计算：9 个 Plug-in gait 运动学变量（pelvic tilt/obliquity/rotation、hip flex/ext、hip ab/adduction、hip rotation、knee flex/ext、ankle dorsi/plantar flexion、foot progression）；每个步态周期重采样到 51 点；留一受试者建模。

### 其他可核对的量级

- 正常步态 inter-participant：CNN F1 > 96%（low）、> 98%（medium）、> 98%（high）。
- 异常步态 inter-participant：CNN F1 99.6%（leghigh）、99.3%（dragging）。
- 姿态 intra-participant 多数模态约 100%；inter-participant 明显下降。
- 病理受试者姿态（Table III）：IPS 与 MoCap 100%，IMU 最低。
- 病理步态分段（Table IV）：
  - LDA：EMG 73.9 / IMU 79.7 / MoCap 61.6 / EMG+IMU 66.6 / EMG+MoCap 88.5 / IMU+MoCap 83.9 / 三模态 72.1
  - Linear：88.6 / 92.6 / 85.9 / 78.9 / 84.7 / 98.1 / 71.2
  - CNN：93.8 / 97.1 / 91.2 / 91.2 / 93.8 / 97.1 / 91.2

## 6. Fig. 7 文件结构

```
data/
├── 1
│   └── ...
├── 25
│   ├── back
│   ├── forward
│   ├── halfsquat
│   ├── still
│   ├── treadmill_normal
│   ├── treadmill_leghigh
│   ├── treadmill_dragging
│   └── ground_gait     # 仅痉挛性截瘫受试者
│       ├── emg_1.csv ... emg_n.csv
│       ├── imu_1.csv ... imu_n.csv
│       ├── ips_1.csv ... ips_n.csv
│       ├── cop_1.csv ... cop_n.csv
│       └── mocap_1.csv ... mocap_n.csv
```

- 1–25 为受试者编号；25 号为痉挛性截瘫患者，其 `ground_gait` 为病理步态。
- 本地数据目录 `datasets/moveport/extracted/<1..25>/<condition>/` 与之一致；官方脚本中 `path='..'` 意味着代码目录与 `data/` 同级。

## 7. Table VI 代码入口

| 函数 | 作用 |
|---|---|
| `main_gait_treadmill_normal.m` | 健康人正常步态，intra，LDA/linear |
| `main_gait_treadmill_normal_inter_subject.m` | 正常步态，inter，LDA/linear |
| `main_gait_treadmill_normal_cnn.m` | 正常步态，intra，CNN |
| `main_gait_treadmill_normal_inter_subject_cnn.m` | 正常步态，inter，CNN |
| `main_gait_treadmill_abnormal.m` | 异常步态，intra，LDA/linear |
| `main_gait_treadmill_abnormal_inter_subject.m` | 异常步态，inter，LDA/linear |
| `main_gait_treadmill_abnormal_cnn.m` | 异常步态，intra，CNN |
| `main_gait_treadmill_abnormal_inter_subject_cnn.m` | 异常步态，inter，CNN |
| `main_phathological_gait.m` | 病理步态，LDA/linear |
| `main_phathological_gait_cnn.m` | 病理步态，CNN |
| `main_posture_recognition.m` | 姿态识别，intra，LDA/linear |
| `main_posture_recognition_inter_subject.m` | 姿态识别，inter，LDA/linear |
| `main_posture_recognition_cnn.m` | 姿态识别，intra，CNN |
| `main_posture_recognition_inter_subject_cnn.m` | 姿态识别，inter，CNN |
| `demo_skeleton_construct.m` | MoCap 关节骨架演示 |

> 论文写的是 `github.com/Open-EMG/MovePortToolbox`；本地克隆自 `github.com/Open-EXG/MovePort`，内容即该工具箱。
