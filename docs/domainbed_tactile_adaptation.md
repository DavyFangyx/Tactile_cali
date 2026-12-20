# DomainBed 触觉化改造：按架构层说明

- 路径：`docs/domainbed_tactile_adaptation.md`
- 项目根：仓库根目录
- DomainBed 代码根：`<repo>/DomainBed`（基于上游 commit `b93c22a`）
- 改写原因：按 DomainBed 实际架构层组织，明确“改什么 / 不改什么”与改动边界。

## 1. DomainBed 架构与改造总原则

DomainBed 中每个算法实例使用的模型结构固定为：

```
输入 x
  │
  ▼
Featurizer（按 input_shape 自动选 backbone） ──► 特征 z（固定 n_outputs 维）
  │
  ├──► Classifier（Linear: n_outputs → num_classes） ──► 类别 logits → cross_entropy
  │
  └──► 算法特有分支（DANN 的域分类器 MLP、IRM 惩罚、CORAL/MMD 对齐等）
```

算法共用的接口约定（`algorithms.py`）：

- `networks.Featurizer(input_shape, hparams)` 返回一个模块，前向 `featurizer(x) -> z`，带属性 `n_outputs`；部分算法还会设置/使用 `activation` 属性（`nn.Identity()`）。
- `networks.Classifier(featurizer.n_outputs, num_classes, nonlinear_classifier)` 默认是一个 `nn.Linear`，输出 `num_classes` 维 logits。
- 所有算法假设标签是离散类别索引（`int64`），损失为交叉熵，评测用 `argmax` 准确率；算法的额外分支只读特征 `z`，不关心输入是什么模态。

因此，**触觉化改造的边界只有两处**：

1. **数据层（Dataset）**：把触觉数据适配成 DomainBed 期望的 `(environment, sample=(x, y))` 形式；标签须为离散类别。
2. **Featurizer 层（输入端口 / 触觉特征编码器）**：新增触觉输入对应的 featurizer，使 `Featurizer(input_shape, hparams)` 对触觉 `input_shape` 返回触觉编码器，输出固定维度特征 `z`。

**不在触觉化改造范围内的东西**：

- `Classifier` 分类头：动作分类任务下保持线性分类头不变。
- `algorithms.py` 中的算法公式与接口：保留不动。
- `hparams_registry.py` 默认超参：原样使用 git 默认值。
- `scripts/train.py`、`sweep.py`、`model_selection.py`、`collect_results.py` 定义的实验协议：保持原样。
- **换分类头**的任务：如 HMR / 人体姿态重建把最后的线性分类头换成扩散模型（S2M 是扩散模型），改变了输出变量 `y` 的性质（离散类别 → 连续姿态/运动），不再能套用 DomainBed 的 `Classifier`、交叉熵、准确率选模与现有算法；这属于超出本次改造范围的新任务/新问题，不混入本适配。

## 2. 逐层：改什么 / 不改什么

| 层 | 文件 | 本次是否改 | 内容 |
|---|---|---|---|
| 数据层 | `datasets.py`（+ 新建触觉数据集模块/缓存脚本） | **改** | 新增触觉数据集类、注册到 `DATASETS`；提供 `ENVIRONMENTS`、`INPUT_SHAPE`、`num_classes`、每个 env 的 `(x, y)` 数据集 |
| Featurizer 层 | `networks.py:Featurizer` + 新建触觉 encoder | **改** | 增加触觉 `input_shape` 分支，返回触觉 backbone；实现 `forward(x)->z`、`n_outputs`、`.parameters()`，从零训练 |
| 分类头 | `networks.py:Classifier` | 不改 | `nn.Linear(n_outputs, num_classes)` 输出 logits |
| 算法层 | `algorithms.py` | 不改 | ERM / DANN / IRM / … 继续通过 featurizer + classifier 工作；算法特有分支（如 DANN 域判别器 MLP）自动接特征 z |
| 超参默认值 | `hparams_registry.py` | 不改 | `hparams_seed=0` 走 `default_hparams(algorithm, dataset)`，使用 git 原默认值；算法特有默认值保留原值 |
| 训练/评测协议 | `scripts/train.py`、`sweep.py`、`model_selection.py`、`scripts/collect_results.py`、`lib/misc.py` | 不改 | 域留一、20% out-split、模型选择、准确率评测、汇总全部沿用 |

### 2.1 数据层：具体改点

`datasets.py` 中现有数据集类都满足以下约定，新触觉数据集照此实现：

- 类属性：`ENVIRONMENTS`（每个 environment 一个名称）、`INPUT_SHAPE`、继承的 `N_STEPS` / `CHECKPOINT_FREQ`（沿用 git 默认值）。
- 构造函数：`__init__(self, root, test_envs, hparams)`；构造 `self.datasets`（长度 = `len(ENVIRONMENTS)`），每个元素是 `torch.utils.data.Dataset`，`__getitem__` 返回 `(x, y)`：
  - `x`：`torch.FloatTensor`，形状为 `(*INPUT_SHAPE)` 的单个样本；形状即模型输入接口要求的形状（由接入模型决定，不由协议固定）。
  - `y`：`torch.LongTensor` 标量，取值为 `0..num_classes-1` 的类别索引。
- `self.input_shape = INPUT_SHAPE`；`self.num_classes = 类别数`。
- 注册：在 `datasets.py` 的 `DATASETS` 列表加入数据集名，并保证类名可被 `vars(datasets)[name]` 获取（`train.py` 与 `sweep.py` 用名字直接查找）。

`train.py` 对数据的使用方式（不改）：

```
dataset = vars(datasets)[args.dataset](args.data_dir, args.test_envs, hparams)
# 每个 env 按 holdout_fraction=0.2 随机切 in/out（seed_hash(trial_seed, env_i)）
algorithm = algorithm_class(dataset.input_shape, dataset.num_classes,
                            len(dataset) - len(args.test_envs), hparams)
```

### 2.2 Featurizer 层：具体改点

当前 `networks.Featurizer(input_shape, hparams)` 按 `input_shape` 硬编码分发：

| `input_shape` | 返回 backbone | `n_outputs` |
|---|---|---|
| 一维 `(D,)` | `MLP(D, hparams["mlp_width"], hparams)` | `mlp_width` |
| `(C, 28, 28)` | `MNIST_CNN` | 128 |
| `(C, 32, 32)` | `Wide_ResNet` | — |
| `(C, 224, 224)` | `ResNet`（默认 ResNet-50；或 `resnet18`、DINOv2 分支） | 2048（或 512） |
| 其他 | `NotImplementedError` | — |

触觉输入的改造点就是在这里加入触觉分支（例如按触觉 `input_shape` 的标记/空间尺寸分发），返回一个触觉 encoder，例如：

- 输入形状由模型接口决定；若使用图像式空间布局，可保持 4D 张量 `(N, C, H, W)`，与多数算法（包括需要 4D 的 ARM/ContextNet）兼容。
- Encoder 从零初始化（无预训练权重），输出 `n_outputs` 维特征 `z`。
- Encoder 只访问对所有算法都存在的超参键，或对 `hparams.get(...)` 提供默认值，避免某些算法没有 `mlp_width` 等键时报 KeyError。
- 需要具备属性 `n_outputs`；如有算法（URM）会设置 `activation`，编码器须预留 `self.activation = nn.Identity()` 并在 forward 末尾应用它。

**接入本项目现有模型时的做法**：现有动作模型（MovePort 论文的 LDA / Linear / CNN，见 `experiments/repro_moveport/`、`experiments/posture_benchmark/src/cnn_moveport.py`）中，可微的特征提取部分包装成符合上述约定的 featurizer（`forward(x)->z`、`n_outputs`），其后的线性分类头由 DomainBed 的 `networks.Classifier` 承担（`z -> logits`）；LDA / Linear 属于外部经典基线，不是 DomainBed 的神经网络算法。模型输入需要什么特征/形状，由数据层适配器产出对应 `x`。

### 2.3 算法层兼容性检查（不改算法）

绝大多数算法只依赖 `featurizer(x)`、`n_outputs`、`parameters()`，新增 featurizer 后自动可用。`URM`、`ARM` 两个基线明确不使用，不纳入本项目算法清单。其余算法仍以分类 logits 为前提（Mixup 的 one-hot、SagNet/RSC 的类别处理等），动作分类任务下均按原算法工作；接入时对实际使用的算法做前向/单步 smoke test 即可。

## 3. 当前任务范围与标签口径

| 任务 | 标签类型 | 是否属于本次触觉化改造范围 | 状态 |
|---|---|---|---|
| `TactileSelfAction` 自采-人体动作 | 离散分类，11 类 | **是**（数据层 + featurizer 层适配） | 可集成 |
| `TactileMovePortAction` MovePort-人体动作 | 离散分类，4 类（still / forward / back / halfsquat） | **是**；多类动作 × 多受试者，每名受试者包含全部 4 类，留一受试者域协议成立 | 可集成 |
| `TactileUnderPressureAction` UnderPressure-人体动作 | 离散分类，4 类派生分组（Walk / Jog / Stairs / Jump） | **是**；多类动作 × 10 名受试者，每名受试者包含全部 4 组，留一受试者域协议成立 | 可集成 |
| `TactileS2MAction` S2M-人体动作 | 离散分类，8 类（目录 `00`–`07`，`01_2` 归入 `01`） | 标签形式属于分类，但**动作类别与受试者完全混杂**（每个动作只来自一个受试者），在 DomainBed 的留一域协议下测试类在训练域中不存在 | **不集成** |
| 自采-人体姿态（SMPL） | 连续姿态（SMPL 关节） | **否**：需要回归/重建头（如扩散模型），不是线性分类头，超出本次 featurizer 适配范围 | 待定，单独问题 |
| `S2M_bvh` / `S2M_SMPL` 姿态 | 连续姿态（BVH / 适配为 SMPL 24 关节） | **否**：同上；S2M 模型为扩散模型，替换分类头会改变算法层与协议 | 待定，单独问题 |
| 步态 gait（MovePort） | 阶段分割 / 类型分类 | 阶段分割不是样本级离散分类头 | 待定，暂不集成 |

### 3.1 自采-动作 (`TactileSelfAction`)

- 数据：`data/selfcollected/tactile_canonical_v31/.../{left,right}.npz` 的 `processed48`；会话清单 `experiments/subject_specificity_pilot/session_manifest.csv`。
- 有效样本：双足均非空且行数 > 50 的 249 会话 / 9 名受试者（排除 S9，不补 0/不插值）。
- Environments（9 个）：`S5, S6, S7, S8, S10, S11, S12, S13, S14`（domain 为受试者）。
- 标签：`action` 1–11 → 类别 0–10；`num_classes = 11`。
- 输入归一化（2026-12-17 用户最终确认）：自采 `TactileSelfAction` 与其他数据集一致，采用 `scale=1.0`（不做 z-score），按原值输入以保留体重/幅值信息；`prepare_tactile.py --self_norm` 默认 `none`，`--self_scale` 默认 `1.0`，配置写入 manifest。此前按窗口 z-score 的缓存作废并已重建。
- 标签/样本的切分与输入形状：`x` 是模型输入接口的样本；样本构造（窗口长度、重采样、特征）由模型适配器决定。

### 3.2 MovePort-动作 (`TactileMovePortAction`)

- 数据：`data/moveport/extracted/<subject>/<condition>/ips_<trial>.csv`；实际 CSV 为 682 通道 × 帧数，60 Hz。按 MATLAB 代码 `third_party/MovePort/main_gait_treadmil_abnormal_inter_subject.m:64` 的 `reshape(ips,[11,size(ips,1)/11/2,2,size(ips,2)])`，682 = 2 足 × (11×31) 压力网格；输入形状为 `(T, 2, 11, 31)`（T×足×11×31）。文档中“230 点/足”与原始 CSV 通道数不一致，以原始 CSV/MATLAB reshape 为准（待用户查证确认）。多 trial 文件按受试者×condition 存放。
- 仅使用触觉压力通道（IPS）；EMG / IMU / MoCoP / 视频不作为输入。
- Environments：`S1`–`S24` 健康受试者（24 个 domain；S25 为痉挛性截瘫受试者，协议不同，单列不混入健康人主协议）。
- 标签：condition 目录名映射为 4 类动作/静态姿态：`still`、`forward`、`back`、`halfsquat` → 类别 `0..3`；`num_classes = 4`。`treadmill_*` 与 `ground_gait` 属于步态条件，不并入动作任务。
- 覆盖：4 个 action condition 在 S1–S25 每人至少 1 个 trial；同受试者同 condition 可有多个 trial（如部分 `still`），样本窗口标签继承 condition。
- 输入形状按实测通道参数化：`(T, 2, 11, 31)`（2 足 × 11×31 网格）。原始 CSV 682 列（2 足 × 完整 31×11 矩形阵列，每脚 341 列，其中活跃传感器约 230 个/脚）全部保留，按 2×11×31 reshape 回二维鞋垫图，供空间分析/CNN 使用，不截断；时间窗/采样率 HZ 由输入适配器参数控制。

### 3.3 UnderPressure-动作 (`TactileUnderPressureAction`)

- 数据：`data/underpressure/processed_v1/index.csv` 与其 `npz_path` 指向的每条序列 `.npz`（字段 `pressure[T,2,16]`，100 Hz，N/cm²）；共 218 条配对序列 / 10 名受试者 S1–S10（每人 21–22 条）。
- 仅使用触觉压力 `pressure`（2×16/足）；mocap、total_force、cop、IMU 等字段不作为本动作任务输入。
- Environments：`S1`–`S10`（10 个 domain）。
- 标签：序列名映射到文档已定义的 4 类派生动作分组：`Walk* → Walk`、`Jog* → Jog`、`Stairs* → Stairs`、`Jump* / Hopping* → Jump`；排除 `IdleCrouchingSittingKneeing`；类别 `0..3`，`num_classes = 4`。10 名受试者均包含全部 4 组（Walk 9–10 条、Jog 4 条、Stairs 4 条、Jump 2–4 条/人）。
- 若改用原始活动细类（23 种活动，含 `-1`/`-2` 重复后缀共 27 个序列名）作为标签：存在仅出现在 1 名受试者的类别（如 `HoppingLeftFootRightFoot`）与部分受试者缺失的类别，留一域评测时需单独说明类别覆盖；默认采用 4 类派生分组。
- 输入形状参数化：`(T, 2, 1, 16)`（T × 2 脚（通道 C=2）× 1×16 网格），`pressure[T,2,16]` 轴 1 为双脚、轴 2 为每足 16 格，不把双脚混在同一网格维；采样率默认 100 Hz，与自采 `(T,2,4,12)`、MovePort `(T,2,11,31)` 同构。

## 4. 输入适配器参数化与特征提取模型候选（模型接口层）

### 4.1 参数化输入契约

输入适配器（数据层 → 模型输入）与 featurizer 均参数化，不写死某一种传感器形状或采样率。参数写入数据集 manifest / 模型配置：

| 参数 | 含义 | 示例 |
|---|---|---|
| `hz` | 采样/重采样频率 | 自采 30 Hz；UnderPressure 100 Hz；MovePort 60 Hz |
| `window_sec` | 统一时间窗长度（秒） | 固定如 0.5 s；跨数据集使用相同物理时长 |
| `stride_sec` | 窗口滑动步长（秒） | 如 0.25 s |
| `feet` | 足通道数 | 2 |
| `W, H` | 单足传感器网格宽度 × 高度（或展平点数） | 自采 `(W=4, H=12)`；UnderPressure `(W=2, H=16)`；MovePort 230 点按该数据集布局/展平配置 |

- 帧数由 Hz 与时间窗推出：`T = round(hz * window_sec)`。同一 0.5 s 窗口在不同 Hz 下帧数不同：30 Hz → 15 帧；100 Hz → 50 帧；60 Hz → 30 帧。
- 输入张量形状由适配器按模型接口输出，例如 `(T, feet, W, H)` 或模型需要的 `(feet, T, H, W)` / `(feet*T, H, W)`；DomainBed 的 `dataset.input_shape` 与 `Featurizer(input_shape, hparams)` 接收该形状并据此构造网络，不把形状写死为协议常量。
- 传感器网格与时间窗均为配置项：同一模型可在 `(4,12)` 与 `(2,16)` 等不同 `W,H`、不同 `hz` 配置下构造。

### 4.2 候选特征提取模型（Featurizer）

所有候选都满足 `forward(x) -> z`、属性 `n_outputs`、`self.activation = nn.Identity()`，从零初始化，无预训练；其后分类 logits 由 `networks.Classifier` 线性头输出。架构私有超参走模型配置/`hparams`，不改 DomainBed 默认超参。

| 候选 | 输入形式 | 结构要点 | 适用范围 |
|---|---|---|---|
| **MovePort-style 1D CNN** | 窗口特征向量 `(N, C)` | 复用 `experiments/posture_benchmark/src/cnn_moveport.py` 的 Conv1d 特征块（3 层 Conv1d+BN+ReLU+MaxPool+Dropout），取特征块输出展平为 `z`，线性分类头由 DomainBed 提供；核大小/通道由输入 `C` 参数化 | 现有动作基准模型；自采/UnderPressure/MovePort 的窗口特征 |
| **参数化时空 CNN** | `(N, feet, T, H, W)` 或 `(N, feet*T, H, W)` | 逐帧 2D Conv 处理 `W×H` 空间网格（padding 支持任意 `W,H`），时间维用 1D Conv / 时间池化聚合，AdaptiveAvgPool 输出 `z`；`T` 由 `hz*window_sec` 得到 | 任意配置的网格传感器（4×12、2×16 等）与网格化后的 MovePort |
| **MLP baseline** | 展平 `T×feet×W×H` | 展平 → 若干 Linear+ReLU → `z`；无时空归纳偏置，参数随 `T` 增长 | 最简基线，用于确认特征提取模型带来的增益 |
| **Sensor-wise 时间 1D CNN / TCN** | `(N, N_sensors, T)` 或展平 | 对每个传感器时间序列做共享 1D 卷积（或时间卷积网络），传感器维池化 → `z`；不要求规则 `W,H` 网格 | 传感器点数为 230 的 MovePort 或以点数配置的数据集 |

### 4.3 四种 Featurizer 的输入维度定义

统一样本张量为 `x ∈ R^(T × C × H × W)`（batch 为 `(B,T,C,H,W)`），参数均由数据集 manifest 的输入配置决定：

| 数据集 | T | C（双脚） | H | W | 单样本展平维度 `D=T×C×H×W` |
|---|---:|---:|---:|---:|---:|
| 自采 `TactileSelfAction`（hz=30, 0.5 s） | 15 | 2 | 4 | 12 | 1,440 |
| UnderPressure（hz=100, 0.5 s） | 50 | 2 | 1 | 16 | 1,600 |
| MovePort（hz=60, 0.5 s） | 30 | 2 | 11 | 31 | 20,460 |

四个候选网络对同一 `(B,T,C,H,W)` 输入的内部维度使用方式如下（均在 `networks.py` 实现，输出 `z ∈ R^128`，从零训练，后接 DomainBed 线性 `Classifier`）。设计原则：**不把时间维 T 展平进特征轴，也不把传感器维展到 batch 维**，避免 MovePort 20,460 维（T×2×11×31）造成巨量卷积计算/显存：

| 网络（`tactile_backbone`） | 输入维度 | 内部维度使用（参数化） | 特征提取结构 | 输出 `z` |
|---|---|---|---|---|
| `mlp` | `(B,T,C,H,W)` | 对 T 取逐传感器 mean/std，展平为 `(B, 2×C×H×W)`：自采 192、UP 64、MovePort 1364 | `Linear(2N, 256) → ReLU → Dropout → Linear(256, 128)` | 128 |
| `moveport_cnn` | `(B,T,C,H,W)` | 对 T 取 mean 得 `(B, N)`, `N=C×H×W`（自采 96、UP 32、MovePort 682）→ `(B,1,N)`，1D 卷积沿传感器特征轴；kernel `k=max(ceil(N^(1/3)),1)`（自采 5、UP 4、MovePort 9），pool stride `s=max(ceil(k/2),1)` | 3×Conv1d+BN+ReLU+MaxPool+Dropout（32/64/128 通道）→ AdaptiveAvgPool1d(1) | 128 |
| `stcnn` | `(B,T,C,H,W)` | 重排 `(B×T,C,H,W)` 做逐帧空间编码，得到 `(B,T,64)` 后转 `(B,64,T)` 做时间维 Conv1d | 空间 Conv2d(C→32→64,k=3,p=1)+GroupNorm+ReLU→AdaptiveAvgPool2d(1)；时间 Conv1d(64→128,k=3,p=1)+GroupNorm+ReLU→AdaptiveAvgPool1d(1) | 128 |
| `tcn` | `(B,T,C,H,W)` | 传感器维作为 Conv1d 输入通道：`(B,N,T)`, `N=C×H×W`（自采 96、UP 32、MovePort 682），不再展到 `B×N` | Conv1d(N→64,k=5,p=2)+GroupNorm+ReLU → Conv1d(64→64,k=5,p=2)+GroupNorm+ReLU → AdaptiveAvgPool1d(1) → Linear(64,128) | 128 |

上述维度均随输入参数（hz/window_sec/T/feet/H/W）自动推导，不写死；`tactile_feature_dim` 默认 128。2026-12-17 修正了初版 `mlp`/`moveport_cnn` 把 T 展平为 20,460 维、`tcn` 把 N=682 传感器展到 batch 维的实现（那是昨晚 MovePort 慢/未跑完的原因），修正后四个网络在三个数据集形状上均可前向输出 `(B,128)`。

说明：

- 现有 `experiments/repro_moveport/` 的 **LDA / Linear** 是经典分类器，不是可微特征提取器，不接入 DomainBed 的 featurizer/算法路径，作为外部基线单独报告。
- 现有 `third_party/Step2Motion` 的模型是人体姿态的扩散模型（序列生成头），不是分类 featurizer，不在本候选表内；对应姿态任务也不在当前触觉化范围内。
- 特征提取模型候选集合确定为上述四个：MovePort-style 1D CNN、参数化时空 CNN、MLP baseline、Sensor-wise 时间 1D CNN / TCN；后续模型实验只在此集合内选择/对比。选定模型只影响 `networks.Featurizer` 中触觉分支的 encoder 结构，不影响数据层、分类头、算法与协议。

## 5. 协议层保持不动

- `test_envs`：每次留 1 个受试者作为测试域，其余域训练（`--single_test_envs` / 显式 test_envs）。
- `holdout_fraction = 0.2`：触觉数据集（`TactileSelfAction` / `TactileSelfActionSession` / `TactileMovePortAction` / `TactileUnderPressureAction`）改为按 session/trial 整组划分，避免相邻重叠窗口在 in/out split 之间泄漏。实现为 `domainbed/lib/misc.py:split_dataset_grouped(dataset, n, seed)`，在 `scripts/train.py` 中当 env 暴露 `split_groups`/`sessions` 时自动替换原 `split_dataset` 调用，非触觉数据集仍走原随机划分；算法、协议、超参不变。
  - 分组划分逻辑：同一 session/trial（自采为 session code，MovePort 为单 trial 文件，UnderPressure 为单序列）的所有窗口只能整体进入 in-split 或 out-split；按 seed 打乱组顺序后贪心选取整组，使 out-split 窗口数最接近 `int(len(env)*holdout_fraction)`，其余组作为 in-split。
  - `TactileSelfActionSession` 额外“留一会话（cross-session）”划分：保持 DomainBed 的 environment 接口，将 249 个整会话按 `(action, subject)` 排序做全局轮转分为 5 个 fold（每个 fold 49–50 个整会话，覆盖全部 9 名受试者与 11 类动作，fold 间会话零重叠）；每次 `--test_envs` 留出 1 个 fold 作为测试域（约 1/5 会话），其余 4 个 fold 作为训练域。会话不跨 fold 拆分，窗口不跨会话泄漏；`TactileSelfAction` 本身保持受试者域 LOSO。
- 超参：`hparams_seed=0` + `--n_hparams 1`，只运行 `default_hparams(algorithm, dataset)`，即 git 默认值；不改 `hparams_registry.py`。新数据集名不在 `SMALL_IMAGES` 列表时默认走现有非小图分支（`lr=5e-5`、`weight_decay=0.0`、`batch_size=32`、`data_augmentation=True` 等），算法特有默认值也全部为 registry 原值。
- 模型选择与评测：`IIDAccuracySelectionMethod`（训练域验证集）、可选 `OracleSelectionMethod`；回归/分割指标不在当前范围。
- 训练步数/记录频率：沿用数据集基类默认（`N_STEPS=5001`、`CHECKPOINT_FREQ=100`）；sweep 默认 `n_trials=3`。若后续需要改动，统一作为协议之外的待定项处理。

## 6. 当前任务的实现清单

1. **数据适配**
   - `DomainBed/domainbed/tactile_datasets.py`：实现三个动作分类数据集类，按受试者建 env dataset，`y` 为 `LongTensor` 类别索引，设置 `ENVIRONMENTS`、`INPUT_SHAPE`、`num_classes`；`x` 按各模型输入接口形状输出：
     - `TactileSelfAction`：9 个受试者 env，`num_classes=11`，数据来自 `tactile_canonical_v31` 双足有效 249 会话。
     - `TactileMovePortAction`：`S1`–`S24` 共 24 个 env，`num_classes=4`，数据来自 `data/moveport/extracted/<subject>/<condition>/ips_<trial>.csv`（IPS 压力）。
     - `TactileUnderPressureAction`：`S1`–`S10` 共 10 个 env，`num_classes=4`（Walk/Jog/Stairs/Jump），数据来自 `data/underpressure/processed_v1/` 的 `pressure[T,2,16]`。
   - `DomainBed/domainbed/datasets.py`：导入并在 `DATASETS` 注册三个数据集名。
   - 预处理脚本（如 `scripts/prepare_tactile.py` 或数据加载内联）：触觉有效性过滤、标签映射、按模型接口配置生成样本与标签；配置与统计写入 manifest。
2. **Featurizer 适配**
   - `DomainBed/domainbed/networks.py`：按第 4.2 节四个候选（MovePort-style 1D CNN、参数化时空 CNN、MLP baseline、Sensor-wise 时间 1D CNN / TCN）实现触觉 encoder 类（从零初始化，输出 `z`，`n_outputs`，`self.activation = nn.Identity()`），并在 `Featurizer(input_shape, hparams)` 增加触觉输入分支；不同数据集的传感器形状不同（自采 `(T,2,4,12)`、MovePort `(T,2,11,31)`、UnderPressure `(T,2,1,16)`），输入形状与 encoder 结构由模型接口参数化配置。
   - 若接入现有 MovePort-style CNN / 特征管线，按模型实际输入形状包装其特征提取部分为 encoder，线性分类头仍用 `networks.Classifier`。
3. **兼容性与验收**
   - 不改 `algorithms.py`、`hparams_registry.py`、`model_selection.py`、`misc.py`、`sweep.py`、`train.py`。
   - smoke：三个动作数据集分别 + `ERM`、`DANN`、`IRM` 等短步数训练走通，生成 `results.jsonl` 与 `done`；逐一跑所用算法前向/单步检查（不使用 `URM`、`ARM`）；原有数据集测试不回归。

## 7. 超出本次改造范围的事项（另行处理）

- **姿态重建 / HMR（`S2M_bvh`、`S2M_SMPL`、自采 SMPL 姿态）**：输出 `y` 是连续姿态/运动，现有 DomainBed 的 `Classifier` + 交叉熵 + 准确率选模 + 各算法不适用；接 S2M 的扩散模型等于更换 prediction head 和算法层，属于新任务设计，不是本次“输入与 featurizer 触觉化”的改动范围。`S2M_SMPL`（BVH 22 关节到 SMPL 24 关节的标签适配）也在此单独处理。
- **步态分割**：stance/swing 为序列分割任务，指标为 F1，同样不属于分类头协议；MovePort 传感器为 230 点 IPS。
- **S2M-动作**：8 类标签存在，但动作类别与受试者完全混杂，无法在保留 DomainBed 留一域协议的前提下作为有效任务集成。
- **数据划分口径（随机窗口 vs session 整组）**：保持 DomainBed 默认代码；是否改分组方式待用户确定后再作为数据层局部改动，不改变协议定义。

## 8. 第一阶段算子的数据口径与近似约定（用户最新确认）

本节用于后续成分算子构建。采用现有数据和明确、可复现的近似；设备规格、绝对间距、真实单格面积及 ADC 到力的标定均不作为启动全部算子的前提。已有真实元数据直接使用；允许近似的对象记录假设；确实依赖缺失信息且不采用近似的派生量，在对应数据集上跳过。此处登记研究约定，不表示相关算子已实现。

### 8.1 三个数据集的使用与缺失登记

| 数据集 | 固定输入与可用信息 | 允许采用的近似 | 登记为空缺的信息 | 空缺信息对应的处理 |
|---|---|---|---|---|
| MovePort | 每脚完整 341 格，双脚共 682 格；保持 `(T,2,11,31)`。已有通道到网格的映射和左右脚归属 | 以 row/col 或其归一化值作为坐标；对通道等权求和；以接触格数表示等效接触面积 | 鞋垫具体型号/规格、真实格间距、真实单格面积；尚未确认的脚尖方向及左右逐点镜像映射 | 不等待设备规格，不要求恢复真实面积或长度。依赖绝对尺度且不采用代理的量跳过；朝向未确认前，区域命名为网格纵向分区，不擅自命名脚跟/前掌；左右逐点对应分析暂跳过，双脚总量/差值仍可计算 |
| UnderPressure | 每脚 16 格；官方多边形模板、鞋垫轮廓、左右镜像规则、前后分组；每条序列已有 `insole_size`、`cell_areas` | 使用同一模板的归一化坐标描述两种尺码的相对位置；从多边形计算中心，必要时派生邻接。面积优先读取已有对应尺码的 `cell_areas`，无需另行估计 | 几何模板与 4/6 号真实尺寸的精确对应、未经证实的绝对坐标尺度 | 模板坐标上的质心/空间矩等可做；不依赖真实尺码几何对齐。需要尺码精确几何的派生量，在信息不足且不接受模板近似时跳过 |
| 自采 | 每脚完整 48 格；使用清洗后仍保留 ADC 尺度的 `processed48`、现有左右脚归一化坐标、通道对应和朝向；`scale=1.0` | 对 ADC 等权求和，计算相对幅值分布、幅值加权中心/空间矩；接触格数或等权面积代理；保留固定布局 | 真实格间距/单格面积、ADC 到力的标定 | 不补标定也能构建上述算子；依赖真实 N、mm、cm² 且不使用代理的量跳过 |

### 8.2 固定输入与 mask

UnderPressure 的布局信息现已整理到 `config/underpressure/`：`layout.json`、`layout_arrays.npz`、`cells.csv` 和编号核对图。官方多边形派生坐标与两个尺码的面积表已准备好；尺码共用模板和邻接关系的近似见该目录 `README.md`。数据交付不自动修改现有算子入口。

- MovePort 不按旧缓存统计出的 470 个活跃通道裁剪输入，也不把活跃格统计作为算子构建的前置任务；完整保留每脚 341 格及原值零格。统一输入形状与是否使用布局 mask 是不同问题，本阶段不依赖新增的活跃格 mask。
- 从触觉值和阈值派生的接触 mask 仍是研究对象；它不改变输入通道数。低总量、缺失事件等算子有效性标记正常计算；已有观测质量标记正常保留。
- 不额外建立足局部坐标系。以鞋垫网格或已有模板坐标为参考；物理对齐及真实尺度不是第一阶段前提。

### 8.3 算子及近似的解释

- 求和、相对分布、加权中心、空间矩、时间汇总/差分、接触事件、左右总量及差值，均可在已有数值场上定义。无须先把 ADC 换算成牛顿。
- 在自采 ADC 或未经面积换算的压力上求和，结果登记为总幅值/载荷代理，保留其原始单位或说明等权假设；不把它标为已标定的 N。代理量可正常进入机器学习及信息分析。
- 缺少真实单格面积时，可取等效权重 `a_i=1`，得到接触格数及相应几何代理；不把这一计算结果报告为真实 cm²。UnderPressure 已有真实面积信息，相关算子直接使用该字段。
- 用户提供的 UnderPressure 鞋垫示意图支持格编号、前后位置和左右关系的解释；图中未给出的尺码/绝对尺度不据图臆造，继续登记为空缺。

### 8.4 后续配置与跳过规则

布局/算子配置区分 `available`（已有依据）、`approximate`（明确近似）、`missing`（空缺）。未知设备规格等字段记录为 `null`，不能悄悄补成实测值；等权面积等近似值单独记录，注明 `unit=grid/normalized/equivalent` 等适用单位。

每个算子只声明自身实际依赖：需要的字段已有或允许近似则执行；关键依赖缺失且无约定近似则标记 `skipped` 并记录原因，仅跳过该派生量，不阻塞整个数据集或第一阶段实验。
