# 触觉物理成分框架（DomainBed 局部扩展，第一阶段）

**任务定义修订，以下为既有窗口实现说明**：本轮HAR输入完整标注试次／动作实例；0.5 s是本研究HMR输入设定，应配对时间对齐的运动／姿态目标。已有0.5 s窗口继承录制动作ID的分类实验任务错配，相关任务结论作废，不作为额外窗口探索线。完整序列实现尚未迁移，本文件以下缓存、接口与命令不能当作新HAR执行协议。先按[下游任务定义与完整序列输入协议](../z_notes/实验文档/01_研究方案与任务输入.md)完成任务卡、输入与监督定义，再修改实现。

本框架在现有 DomainBed 触觉分类流程上增加成分数据、结构化编码器、自重建预训练与冻结编码分析入口。分类主流程（`Dataset -> Featurizer(z) -> Classifier -> algorithms.py -> train/sweep/model_selection/collect_results`）保持不变；`algorithms.py` 与 `hparams_registry.py` 未修改。

## 1. 数据与成分缓存

输入统一为缓存窗口张量 `X[N,T,2,H,W]`（自采 ADC 幅值、UnderPressure N/cm² 压力、MovePort IPS psi）。成分缓存由 `prepare_tactile_components.py` 生成（schema `cache_version=2`）：

```
<out_dir>/<Dataset>_components/
  manifest.json                 成分定义、传感器元数据、样本元数据摘要、来源与配置
  meta.npz                      y, session, domain, src_index (沿用源缓存顺序)
                                UnderPressure 另含 subject, sequence, weight_kg, insole_size
  sensor.npz                    coords, cell_area, active_mask, region_masks, ...
                                UnderPressure 另含 cell_area_by_size_{4,6}, cell_area_sizes,
                                adjacency, region_id, reference_weight_by_sample
  refs.npz                      zscore/phase/frame_total/region_ratio/coord_scale/weight
                                恢复参考量、事件边界截断标记、physical refs
                                UnderPressure 另含 subject, weight_kg, insole_size,
                                reference_weight_N, cell_area_cm2_total_per_foot
  components/<id>/X.npy         X_k，样本形状见 manifest['components'][id]['shape']
  components/<id>/V.npy         有效性掩码 V_k（与 X_k 同形状，uint8）
```

- 每个成分 `X_k = phi_k(X; eta_k)` 在 manifest 中记录 `operator_chain`、`params`（`eta_k`）、`physical_group`、`output_config`、`kind`、`unit`、`validity`、`validity_role`、`is_transform`/`transform_name`（若是显式变换版本）。
- `output_config` 四类：`static_field`（`[2,H,W]`）、`time_curve`（`[T,...]`）、`spatiotemporal_field`（`[T,2,H,W]`）、`low_dim`（`[...]`）。
- 五组物理归属：`load_magnitude`、`contact_geometry`、`load_distribution`、`timing`、`bilateral`；`field.full` 为 `reference` 完整场参照。
- 有效性：成分统一出口（`compute_component`）强制 `V_k==0 => X_k==0`，所有算子路径（含合法/无效边界的差分与事件差）在写入前将无效位置置 0；读取时必须使用 `V_k`，不能把填充 0 当真实零。`V_k` 用于预训练损失掩码、恢复评价与读数有效性；`validity_role` 明确其不是 v1 编码器输入通道。固定时长窗口首/末帧发生接触可能对应截断事件，截断标记写入 `refs.npz`（`cell_contact_at_window_start/end`、`foot_contact_at_window_start/end`、`cell/foot_single_event_touches_window_boundary`），不静默清零 `V_k`（策略见 manifest `event_boundary_policy`）。
- 逐样本元数据选择（UnderPressure 面积/参考重量/受试者等）：`load_underpressure_metadata(indices=...)` 与 `get_sensor_meta(..., sample_indices=...)` 按显式索引返回任意重排、子集、重复顺序，并用 `sample_indices_applied`/`selected_indices`（元数据）及 `per_sample_metadata_selection_applied`/`per_sample_metadata_selected_indices`（sensor/context）记录是否已切片；`ComponentContext(..., sample_indices=...)` 对未标记已切片的逐样本面积与参考重量数组始终按索引选取，不以数组长度相等推断切片状态。已切片但请求索引不一致时明确报错。
- 归一化变换均在 `refs.npz` 保存被移除/恢复所需参考量：`zscore_mean_std`、`phase_durations`/`phase_intervals_frames`/`phase_intervals_valid`/`phase_invalid_reason_code`、`frame_total_reference_L`、`region_ratio_reference_Lr`、`coord_scale_reference_origin/scale` 与 `coord_cop_reference_raw_cop`、`weight_reference`/`weight_reference_valid`（单位与适用条件在 manifest/params）。不适用或无效组合在 `params` 中记录 `available=false` 与 `reason`/`invalid_reason`，对应 `V_k=0`。

### 固定窗口接触统计与单次接触事件口径（timing）

主线定义为固定窗口内的接触统计，接触掩码 `M_i(t)=1[X_i(t)>theta_i]` 原样使用，不引入平滑、补洞或选最长段等隐式规则；多段接触不使窗口统计无效：

- 单格接触总时长 `time.contact_duration_map`：`D_i = dt * sum_t M_i(t)`，累加窗口内所有接触帧；多段接触仍有效；无接触时为 0 且为有效结果（`V=1`）。
- 单脚接触总时长 `time.contact_duration_foot`：`D_l = dt * sum_t 1[exists i: M_li(t)=1]`，累加所有接触帧；多段仍有效；无接触为 0 有效结果。该量为总接触时长，不是首次到末次接触的跨度。
- 窗口首次/末次接触时刻 `time.first_contact` / `time.last_contact`：窗口内首次/末次观察到接触的采样时刻，有接触即可计算（多段亦可），无接触时未定义（`V=0`）；不解释为真实起落地时刻。二者之差为窗口接触跨度（`refs.npz:foot_window_contact_span` 等明确命名为 span），不等于单次支撑时长。
- 单次接触事件分析量：`norm.phase_field`（及 `phase_*` refs）、`time.post_contact_peak_region`、`time.region_load_diff` 以连续单次接触事件为对象。固定窗口中若足/区域包含多于一段连续接触，仅对这些单事件量标记无效（`V=0`、`X=0`，原因码 2 记录为 `multi_contact_span`），不跨越中间离地段，也不影响上述窗口统计。完整步态/支撑事件检测规则与参数留待后续单独事件分析。
- 接触分段元数据记录于 `refs.npz`：`foot_n_contacts`、`foot_single_event_valid`、`foot_single_event_invalid_reason_code`、`foot_window_first_contact_time`、`foot_window_last_contact_time`、`foot_window_contact_span`、`region_n_contacts`、`region_single_event_valid`、`cell_n_contacts`、`cell_single_event_valid`、`phase_invalid_reason_code`；口径同时写入配置 `component_config.contact_event_policy` 与 manifest `event_boundary_policy`。
- 离散恒等式：`dt * sum_t A_c(t) = sum_i a_i * D_i` 对真实逐样本面积与等权 proxy 均成立，不要求单段接触。
- 传感器配置位于 `DomainBed/domainbed/configs/tactile_components.json`：
  - 自采：布局取自 `data/selfcollected/tactile_config/foot_sensor_layout/{left,right}foot_dots.csv`（4×12，通道序 row-major，坐标 (AP,ML)=(norm_y,norm_x)）；区域保持沿足长 W 方向纵向三等分（cols 0-3 toe / 4-7 midfoot / 8-11 heel，每区 16 格，共 4 行）；接触阈值默认相对 `0.20 * per-cell p95`（近似约定，非官方阈值）；单位始终标注为未标定 `ADC_amplitude`，绝不声称 N/Pa，面积用等权 proxy 1.0。
  - UnderPressure：已接入 `config/underpressure/layout_arrays.npz` / `layout.json` 的官方多边形质心 16 格坐标 `coords[2,1,16,2]`（顺序 `(AP, ML)`，`AP=0` 脚跟、`1` 脚尖；右脚镜像 `(AP, 1-ML)`，不反转通道顺序）、区域 `heel 0-3 / midfoot 4-7 / forefoot 8-15` 与近似邻接表（31 条无向边，保存于 `sensor.npz`/manifest，不用于现有算子）。张量保持 native `(B,T,2,1,16)`：1×16 只是 16 个传感格的存储方式，求和、区域载荷、接触面积直接在 16 格上计算，质心与空间矩使用各格坐标，不将 16 格插值/摆放成二维鞋垫网格；后续若采用规则二维 CNN，由模型输入适配器额外生成二维网格版本。单格面积按受试者尺码查表（`subject_insole_sizes`：S1/S2/S3/S5/S6/S7/S8→6，S4/S9/S10→4；4/6 号各 `[2,1,16]` cm² 表），逐样本选择 `insole_size` 得到 `[N,2,1,16]` 的 `cell_area`，不使用全局固定标量面积；原始处理序列 npz 的 `cell_areas`/`insole_size` 可读时与尺码表核对，缺失尺码元数据明确报错。4/6 号共用归一化模板几何/区域/邻接是显式近似，已记录于 manifest `layout_approximations`。阈值默认 0.1 N/cm²（作用于原始压力）。载荷换算 `F_i = p_i [N/cm^2] * A_i [cm^2]`，载荷/区域载荷/积分/速率单位为 `N`（或 `N*s`/`N/s`），接触面积为 `cm^2`。
  - MovePort：11×31 网格（原始 682 列=2×11×31），坐标 (AP=col/30, ML=row/10) 为固定但朝向未文档化的 index-space；阈值默认 0.5 psi；活跃掩码约定为 `all_cells`，完整保留原始 2×11×31=682 格（含全零格），全零格同样参与有效性、载荷与 z-score 统计。不提供/不存在从缓存统计推导活跃掩码的路径；若未来需要活跃电极掩码，必须由显式传感器元数据或预处理配置提供（`sensor_layout.active_mask` 显式数组）。区域按列三段 `col_0_9/col_10_20/col_21_30`，不伪造足跟/足趾方向。无单格绝对面积，使用等权 proxy 1.0，载荷单位为 `psi_cell_proxy`（不宣称物理力）。
  - 固定重量归一化 `norm.weight`：自采/MovePort 无可用参考重量，`V_k` 全为 0、`available=false` 并记录原因。UnderPressure 使用逐样本参考重量 `w_N = weight_kg * 9.80665`（记录体重质量来自 `processed_v1/index.csv`，并经处理序列 npz 核对；仅当 `load_unit=N` 时启用；体重为受试者常量、非实测地面反作用力，适用条件写在 manifest）；缺失/无效体重的样本 `V_k=0` 并记录，绝不伪造。

### 成分注册（`domainbed/tactile_components.py`，45 项）

- 空间运算：`field.full`、`load.total`、`load.region`、`load.peak`、`field.mean/peak/integral/snapshot/diff/rate_max/rate_min`、`mask.contact`（对原始输入阈值化，theta 单位记录于 params）、`area.contact/rate`、`contact.centroid/moment`、`dist.relative/region_ratio/cop/load_moment/cop_velocity/rate`。
- 时间运算：`field.snapshot/mean/peak/integral`、`load.region_rate`（新增区域加载/卸载率）、`time.first_contact/last_contact/peak_time/contact_duration_map/peak_time_foot/contact_duration_foot/post_contact_peak_region/region_load_diff`、一阶前向差分/变化率 `field.diff/field.rate_max/field.rate_min/load.rate/load.region_rate/dist.rate/area.rate/dist.cop_velocity`（按真实采样间隔 `dt=1/hz` 计算，hz 来自源缓存 manifest）。
- 左右脚运算：`bilateral.split/left/right`（新增单脚选择）、`sum/diff/asymmetry/event_diff`。
- 归一化变换：`norm.weight`、`norm.frame_total`、`norm.region_ratio`、`norm.coord_cop`、`norm.phase_field`、`norm.zscore_field`。
- 扩展方式：调用 `register_component(component_id, builder, meta)` 注册 builder；`component_overrides` 可在配置中覆写元数据/参数。
- 单位/近似汇总：自采为未标定 `ADC_amplitude` + proxy 面积；UnderPressure 为物理 `N/cm^2` × 逐样本 `cm^2` = `N`；MovePort 为 `psi` 原始压力但载荷/面积为等权 `psi_cell_proxy`/`pressure_cell_proxy`。所有坐标系、区域划分、阈值与近似来源均写入 `manifest['sensor_layout']`。`region_load_diff` 的区域对名称按各数据集 `region_names` 动态格式化。


## 2. 共享划分工具（`domainbed/lib/splits.py`）

`build_shared_split_spec(dataset, meta, env_names, holdout_fraction, trial_seed)` 生成并保存 JSON 规格与 sha256 `hash`：

- `envs[]`：每个 environment 的 `sample_indices`（全局 meta 索引，与 env 顺序一致）、`in_local/out_local`（env 内键）、`in_indices/out_indices`（全局索引）、`uda_indices`；按 session 整组划分，同组不跨 in/out。
- `folds[]`：`train`=其余 env 的 in 划分，`val`=其余 env 的 out 划分，`test`=test env 的 in 划分，`test_holdout`=test env 的 out 划分，对应 DomainBed 分类协议。
- `TactileSelfActionSession` 的 5 折整会话轮转由 `session_fold_labels` 统一提供；`TactileSelfActionSession` 与 `TactileSelfActionSessionComponents` 均调用它。
- `fold_reconstruction_indices(spec, fold_idx)`：按外层折提供源域重建/预训练划分，训练仅使用该折非测试 env 的 in-split，验证使用其 out-split，测试 env 的 in/out 索引均被排除；返回 `(train, val)` 并校验无测试 env 泄漏。
- `reconstruction_indices(spec, fold_idx=None)`：传入 `fold_idx` 时等价于 `fold_reconstruction_indices`；`fold_idx=None` 为合并全部 env 的 in/out 划分，仅供显式标记的非正式全数据诊断使用，包含被测外层受试者，不能用于正式 LOSO。
- `load_split_spec(verify=True)` 校验 hash；`validate_no_group_leakage(spec, meta)` 检查无 session 泄漏。
- 分类路径 `scripts/train.py` 支持 `--split_file` 载入共享划分，默认分组逻辑与 `misc.split_dataset_grouped` 等价并自动写出 `split_spec.json`。

## 3. Featurizer 扩展（`domainbed/networks.py`）

`Featurizer(input_shape, hparams)` 在 `hparams['tactile_component_specs']` 存在时返回 `ComponentFeaturizer`，否则沿用原四种 4D 触觉网络（`mlp/moveport_cnn/stcnn/tcn`）。

- 分支编码器按 `output_config`：`static_field`→`StaticFieldEncoder`（小型空间 CNN），`time_curve`→`TimeCurveEncoder`（时间 CNN），`spatiotemporal_field`→`SpatioTemporalEncoder`（逐帧空间 CNN + 时间 Conv1d），`low_dim`→`LowDimEncoder`（`mlp` 或 `identity`）。
- 打包输入：Dataset 将各成分按 manifest `offset/flat_dim/shape` 展平拼接为 `[B,total_dim]`；`ComponentFeaturizer._unpack` 按偏移切片回 `[B,*shape]`，也接受 list/tuple/dict 分支输入。
- 融合：`tactile_component_fusion` 支持 `concat`（默认）、`mean`、`sum`、`mlp`；对外只输出单一特征 `z` 和 `n_outputs`。
- 冻结加载：`tactile_encoder_ckpt` 可为预训练输出目录（含 `index.json`）、`.json` 或 `encoders.pt`；加载后按 `tactile_freeze_encoder=True` 默认冻结参数并保持 eval；`encoder_sources` 暴露每个分支来源与冻结状态。
- 解码器 `ComponentDecoder` 输出同形状 `X_k`，供自重建预训练使用。

## 4. 入口与命令

```bash
cd DomainBed
PY=${PYTHON:-python}   # 或指向 conda 环境中的 python

# 1) 生成成分缓存
# 1a) 三数据集小样本 smoke（覆盖全部 45 成分、3 个 env、UnderPressure 两种尺码）
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_components \
  --datasets TactileSelfAction TactileUnderPressureAction TactileMovePortAction \
  --source_dir ../data/domainbed_tactile \
  --out_dir ../data/domainbed_tactile_components \
  --max_sessions 3 --max_windows 8

# 1b) 全量生成命令（未执行；全量成分与时空场占用较大，可按需 --components 缩减）
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_components \
  --datasets TactileSelfAction TactileUnderPressureAction TactileMovePortAction \
  --source_dir ../data/domainbed_tactile \
  --out_dir ../data/domainbed_tactile_components_full

# 1c) 自采 smoke 并保存划分（旧示例）
PYTHONPATH=. $PY -m domainbed.scripts.prepare_tactile_components \
  --datasets TactileSelfAction \
  --source_dir ../data/domainbed_tactile \
  --out_dir ../data/domainbed_tactile_components \
  --max_sessions 18 --max_windows 360 \
  --save_split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json

# 2) 掩码加权自重建预训练（正式 LOSO 按外层折，仅源受试者训练/选模）
#    默认输出目录：<components_dir>/pretrained_encoders/fold{K}
#    必须显式 --fold K（或共享划分 spec 中对应的外层折编号）；
#    不传 --fold 会报错，避免默认把外层测试受试者纳入编码器训练。
for K in 0 1; do
  PYTHONPATH=. $PY -m domainbed.scripts.pretrain_component_encoder \
    --components_dir ../data/domainbed_tactile_components/TactileSelfAction_components \
    --components load.total dist.cop time.first_contact mask.contact \
    --split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json \
    --fold $K \
    --epochs 1 --batch_size 32 --latent_dim 32 --device cpu
done
# 每折输出 <components_dir>/pretrained_encoders/fold{K}/ 下的
# index.json / encoders.pt / config.json / split_spec.json；
# index/config/checkpoint 记录 training_mode=loso_fold、formal_loso=true、
# fold、test_env、excluded_test_env_name、leaks_test_env=false。
# 非正式全数据诊断（合并所有 env，含测试受试者）仅可用显式 flag：
#   --all_data_diagnostic  （输出标记 training_mode=all_data_diagnostic_non_official,
#                           formal_loso=false, leaks_test_env=true，不用于正式 LOSO）

# 3) 冻结编码分析（读出/条件读出/组合增量/跨成分恢复/CKA）
#    --encoder_dir 指向预训练根目录（含 fold{K}/index.json）时按 fold 自动读取
#    <encoder_dir>/fold{K}；也可用 --encoder_dir <root>/fold{K} 直接指定单折目录。
#    正式分析拒绝 fold 不匹配或非正式诊断编码器；仅诊断时可显式加
#    --allow_diagnostic_encoder（输出中记录 diagnostic_override）。
PYTHONPATH=. $PY -m domainbed.scripts.analyze_components \
  --components_dir ../data/domainbed_tactile_components/TactileSelfAction_components \
  --encoder_dir ../data/domainbed_tactile_components/TactileSelfAction_components/pretrained_encoders \
  --out_dir ../data/domainbed_tactile_components/analysis_self \
  --split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json \
  --components load.total dist.cop time.first_contact \
  --tasks readout conditional combination recovery cka \
  --probe_families linear mlp --probe_steps 100 \
  --recovery_families linear --recovery_steps 100 \
  --recovery_targets load.total \
  --recovery_combo_sources "dist.cop+time.first_contact" \
  --physical_targets window_mean_total_load --folds 0 1 --device cpu
```

分析输出：`readout.csv`、`conditional_readouts.csv`、`combination_increments.csv`、`recovery.csv`、`cka_matrix.csv`、`sample_relations.npz`、`summary.json`、`config.json`、`split_spec.json`；配置与元信息记录 split hash、`encoder_root`/`encoder_dirs`/`encoder_modes`（每折编码器目录、训练口径与正式 LOSO 标记）、冻结状态、探针标准化方式（固定训练集均值方差）。

分类训练追踪：`scripts/train.py` 在输出目录写 `run_meta.json`（数据集/成分/变换配置、split 文件与 hash、编码器路径与冻结状态）与 `split_spec.json`，并在 `results.jsonl` 每行写入 `tracking` 摘要；checkpoint 内也保存 `tracking`。组件数据集名：`TactileSelfActionComponents`、`TactileMovePortActionComponents`、`TactileUnderPressureActionComponents`、`TactileSelfActionSessionComponents`，可配合 `--tactile_encoder_ckpt` 使用。

## 5. 测试

```bash
cd DomainBed
PYTHONPATH=. $PY -m unittest domainbed.test.test_tactile_components -v
```

覆盖：物理恒等式（`F=L*q`、区域求和、COP 范围、左右脚 `L+/L-`、积分-均值、差分与采样率、掩码/事件有效性、归一化变换与 refs 恢复、重量归一化单位与逐样本缺失条件）、UnderPressure 新布局坐标/镜像/区域/邻接/按受试者尺码面积/`N` 单位与 `F=p*A`、自采区域修正与 ADC 单位、MovePort 完整 682 格 `all_cells` 口径与 proxy 单位、45 个成分形状/有效性/schema、所有成分 `V=0 => X=0`（含 UnderPressure 实际数据 smoke 与构造边界用例）、固定窗口接触统计与单次事件分段（多段/单段/边界截断、`n_contacts` refs、相位化不跨离地段、面积-时长恒等式）、逐样本元数据重排/子集/重复索引顺序、划分无泄漏与 hash/外层折预训练排除 test env、缓存 schema、UnderPressure/MovePort prepare smoke、打包/解包与编码器融合/冻结、旧触觉 featurizer 不回归、自重建 1 step 与掩码损失/默认拒绝无 fold 预训练/非正式诊断显式标记、分析各任务 1 step 与逐折编码器目录校验、组件数据集 `train.py` 1 step 追踪。

已生成的 smoke 缓存（`data/domainbed_tactile_components/`，每个数据集 8 窗口、3 个 env、45 个成分）：`TactileSelfAction_components`、`TactileUnderPressureAction_components`、`TactileMovePortAction_components`。

## 6. 已知限制与待确认项

- UnderPressure 坐标/区域/邻接来自 `config/underpressure/` 的官方多边形模板，4 号/6 号共用归一化几何、区域划分与近似邻接是研究近似；绝对毫米坐标与精确尺码几何变换仍为空缺（`layout.json.missing`）。
- UnderPressure 张量保持 native `(B,T,2,1,16)`，算子不插值/不摆放二维网格；当前编码器模板并非针对 16 格坐标/邻接的位置编码器，后续若使用规则二维 CNN 需另加模型输入适配器。
- UnderPressure 逐样本参考重量由 `index.csv`/处理 npz 的 `weight_kg` 乘标准重力 `9.80665` 得到，属记录体重的换算（受试者常量，非实测地面反作用力）；仅当 `load_unit=N` 时启用 `norm.weight`，缺失体重样本 `V_k=0`。
- MovePort 31 列足趾/足跟方向未确认，坐标朝向固定但任意，区域名为列范围；无单格绝对面积，载荷/面积为等权 proxy（`psi_cell_proxy`/`pressure_cell_proxy`），不宣称物理力。
- 自采接触阈值默认相对 `0.20 * per-cell p95`（来自诊断约定，非设备官方阈值），且仅在各窗口内计算；区域为沿 W 方向近似纵向三等分；源缓存未保留原始 `cell_valid`/`row_quality_flags`，无效单元有效性无法从现有缓存恢复。
- 固定时长窗口的接触统计口径为主线（单格/单脚总接触时长累加所有接触帧，多段仍有效；窗口首次/末次接触时刻为窗口观测值，不解释为真实起落地；跨度明确命名为 span）；`norm.phase_field`、`time.post_contact_peak_region`、`time.region_load_diff` 属单独的单次接触事件分析量，固定窗口多段接触时仅这些量标记 `V=0`（原因 `multi_contact_span`）。完整步态/支撑事件检测规则留待后续单独事件分析；当前不引入平滑、补洞或选最长段等隐式规则。
- 固定时长窗口首/末帧的接触可能是截断事件；当前实现保存边界标记到 `refs.npz` 而不静默置 `V_k=0`（因全部分析窗口为固定时长切片且事件时刻相对窗口起点）。
- MovePort 完整保留 682 格（`active_mask_source=all_cells`）；不从缓存统计推导活跃掩码。若后续需要活跃电极掩码，必须由显式传感器元数据或预处理配置提供。
- 逐折预训练/分析协议：正式 LOSO 必须显式 `--fold K`，编码器默认按 `pretrained_encoders/fold{K}` 保存；合并全部 env 的预训练仅通过 `--all_data_diagnostic` 显式开启并标记 `leaks_test_env=true`，正式分析默认拒绝非逐折或非正式诊断编码器。
- `validity_role` 当前作为损失/评价/恢复掩码，不作为编码器额外输入通道；如需把 `V_k` 输入网络需在编码器接口中扩展。
- 分析脚本默认在 CPU 上训练探针/恢复映射；全量组件（尤其 MovePort/UnderPressure 时空场）缓存与分析规模较大，应先按成分子集运行；本次仅生成三数据集小样本 smoke 缓存，未生成全量缓存。
- `TactileSelfActionSessionComponents` 的 `split_spec` 在 `train.py` 中通过 `base_name` 记录为 `TactileSelfActionSession`；若直接使用 `--split_file`，其 `dataset` 字段需与该名称或 `TactileSelfAction`/`TactileSelfActionComponents` 兼容。

## 7. 静态参考与第一/二阶段共同对象（2026-12 扩展）

新增静态参考与空间拆分对象定义在 `DomainBed/domainbed/tactile_static_reference.py`，配置模板 `DomainBed/domainbed/configs/tactile_references.json`。该扩展不改变原有 45 成分与历史 `norm.*` 的输出定义；基础成分缓存仍为 `cache_version=2`，兼容读取。

### 7.1 对象定义

- 参考片段 `J`：同一受试者/穿戴条件下从候选录制中选出的准静态子片段；记录来源 `recording_id`、帧/时间索引、检查范围、有效性、受试者/穿戴条件、显式选择参数及来源单位。`J` 与动态评价窗口不重叠；重叠或无法验证不重叠的窗口在样本映射中排除。录制 ID 统一规范化（支持 `subject:date:code`、`code`、`subject:条件:文件/序列` 等已知格式，映射中同时记录规范化后的录制键与受试者/日期）；重叠判断基于规范化录制标识及真实帧/时间区间，同一录制相同区间 `[0,15)` 视为重叠。缺少可靠录制键或区间、且不能证明为不同录制时标 `non_overlap_unverifiable`，不默认当作不重叠。
- 参考场 `B` `[2,H,W]`：`B_{l i}=Mean_{t in J} F_{l i}(t)`，与张量 batch 轴 `B` 区分；使用与目标成分相同的统一场单位，不重复面积换算。
- 共享静态尺度 `s=sum_{l,i} B_{l i}>0`：双脚共用单一正标量；可来自 ADC/代理单位，不要求力标定；与记录体重 `w` 分开。
- 派生参考量：`F/s=B/s`；每足分布 `q_B`、静态 COP `c_B`、静态分布中心二阶矩 `K_B`；每足静态总幅值 `s_l=sum_i B_{l i}`。
- 对应成分静态基线 `b_k=phi_k(B_I;eta_k)`：仅在 `B_I(t)=B` 对目标算子广播与派生有定义时存在（连续场、总/区域载荷、均值/峰值/积分/快照图、导数零基线、相对分布、区域占比、COP、载荷分布空间矩、左右脚总量/差/不对称等）；二值掩码、接触几何、事件时刻和阈值派生量不自动派生基线，标 `not_applicable`，不补零。
- 残差 `R_k=X_k-b_k`：连续偏差量，可为负，不继承原量非负、概率分布或半正定语义；恢复关系 `X_k=b_k+R_k`。
- 空间拆分：固定布局区域掩码 `m_H` 生成 `F_H=m_H F`、`F_notH=(1-m_H)F`；可加总量允许 `L_H`、`L_notH=L-L_H`。选择掩码/支撑域与缺测/接触有效性掩码分开保存，不隐式重新阈值化或重派生成分。
- 静态参考对象独立保存一次；映射到多个动态窗口的副本不是独立静态观测，清单中显式标记 `duplicate_copies_are_not_independent_static_samples`。纯参考派生静态对象（`baseline b_k`、`reference_s`）的独立读出按唯一 `reference_id`/受试者-穿戴分组统计，同一参考的多个窗口副本不增加独立样本数。

### 7.2 准静态片段选择规则

- 稳定性检查作用于整个双足场 `[T,2,H,W]` 的一阶与二阶时间差分（字段级 `max_abs`/`rms`/`mean_abs` 及其相对 `s` 或单格均值的统计）；`total_*` 仅作诊断输出，不能单独替代全双足场检查。正式提取/确认参考时 `stability_stats` 必须显式包含至少一项全场一阶（d1）统计与至少一项全场二阶（d2）统计，且每项均配置有限阈值；仅配置 `total_*` 或缺少 d1/d2 任一阶时校验报错并被提取入口拒绝。
- 候选片段时长、前后检查范围、步长、选择规则（`first_qualifying`/`most_stable`）、最小有效比例、是否要求全部格有效以及每个统计量的阈值均为显式配置；代码不提供隐藏数值默认。缺省阈值/参数时只允许诊断模式扫描并输出统计（`status=diagnostic_only`、报告 `mode=diagnostic_only_no_thresholds`），不选择参考、不补零、不产生正式参考 bundle；`extract` 模式缺少显式参数或阈值时直接拒绝。
- 源数据候选来源由配置定义：自采动作 01 站立类观测的稳定子片段（整条录制不默认静态）；MovePort `still` 录制的稳定子片段（保留 682 格）；UnderPressure 处理序列 `IdleCrouchingSittingKneeing` 的稳定站立子片段（整条混合活动序列不默认站立）。
- 无合格片段、参考幅值非正或观测无效时记录 `missing_reference`，保留候选统计与原因。

### 7.3 协议与可用条件

- `direct_loso_no_target_reference`：无目标受试者参考的直接跨人泛化；源域 LOSO 不使用测试受试者参考，缺本人参考的处理标不可用，不冒用他人参考。
- 所有参考选择/绑定严格按 `(subject, wear_condition)` 精确匹配；禁止“参考 bundle 只有一条就全局广播”。某样本无对应参考时保持 `missing_reference`（局部跳过/标缺失，不借用他人参考、不用零伪造）。多条参考映射键包含 subject+wear_condition；缺失 wear_condition 按已登记口径处理（自采按受试者与日期区分，MovePort/UnderPressure 源元数据无明确穿戴字段时按受试者且 wear 为空；样本缺 wear 时仅在唯一匹配录制标识可确认时采用该录制对应 wear），不忽略显式 wear_condition。第一组与第二组入口统一调用同一严格绑定/校验逻辑，并校验参考的 subject/wear 与实际样本一致。
- `cross_subject_with_static_reference`：测试人独立静态片段仅按固定规则构造 `B,s,b_k` 并作为规定的输入处理参数；标 `requires_separate_reporting=True`、`may_enter_training/encoder/selection=False`，与直接 LOSO 分开报告。`validate_no_target_reference_leak` 在训练/编码器/选择用途拒绝目标参考泄漏。

### 7.4 缓存与清单 schema 扩展

- `prepare_tactile_components.py` 生成的清单新增 `schema.stage2_object_schema` 与 `static_references`（默认 `status=not_generated_in_prepare_by_default`），不改变 `cache_version=2`、45 成分与 `norm.*`。
- `attach_references_to_component_cache`（由提取脚本 `--attach_cache_dir` 调用）在缓存目录写入 `static_references.json/.npz` 与“已检查的不重叠映射” `static_reference_mapping.json`，并在清单记录参考来源、有效性、单位、恢复关系、对象列表、独立静态对象说明及样本映射（含 `n_mapped`/`n_missing_reference`/`overlap_excluded`/`non_overlap_unverifiable` 统计）。映射含 `mapping_version=3`、`status=checked_non_overlap_mapping`、`checked_non_overlap=true`、`non_overlap_check_executed=true`、参考签名 `references_signature` 以及逐样本规范化录制键、绑定键、subject/wear 匹配校验、重叠关系与原因。
- 映射同时写入校验依赖元数据 `mapping_dependencies`（`schema_version=1`）：逐行记录样本身份与顺序（`sample_index`、原始/规范化录制键、subject/wear、绑定键）、录制键规范化字段、区间字段与可验证性（`frame_start/frame_end/time_start_s/time_end_s`、`window_frame_interval_available`、`interval_present/interval`），以及有序样本指纹 `sample_identity_signature` 和成分缓存/源缓存 manifest 的结构字段摘要（排除参考挂载与处理缓存扩展等易变块）。校验时按当前缓存 `meta.npz`、配置与源缓存元数据重新构造同样的逐行依赖并逐项比对：同长度下任一行录制/身份变化、行顺序重排、区间变化或缺失、成分缓存或源缓存 manifest 结构字段变化均判映射失效，并在错误原因中给出具体样本行与字段（或 manifest 变更字段）。
- 第一组/第二组入口（`analyze_reference_objects.py`、`run_stage2_comparison.py`）强制读取并校验该 checked mapping 的存在、版本、通过状态、参考签名与依赖元数据，不再按 bundle 即兴重建映射；`--reference_mapping_file` 可显式指定映射路径，默认读取缓存 `static_references.mapping_file` 或 `static_reference_mapping.json`。旧版映射（缺少当前版本依赖元数据，或 `mapping_version<3`）一律判无效而非沿用。映射缺失、版本/状态不符、签名不匹配或依赖校验失败时，入口记录明确错误（含具体行/字段）并将样本标 `missing_reference`/跳过（不广播、不补零、不沿用旧的重叠结论）；重叠与无法验证不重叠的窗口均不进入映射。
- 处理结果缓存（见第 9 节）保留 `treatment` 元信息、`removed_quantities/`、`treatment_references.npz`、参考片段映射与单位/恢复关系，并在 `schema.stage2_treatment_objects` 中声明。

### 7.5 源数据诊断命令

```bash
cd DomainBed
PY=${PYTHON:-python}   # 或指向 conda 环境中的 python

# 仅输出录制级/候选片段稳定性统计（不选参考；阈值未确认）
PYTHONPATH=. $PY -m domainbed.scripts.extract_static_references \
  --datasets TactileSelfAction TactileMovePortAction TactileUnderPressureAction \
  --mode diagnostic --max_recordings 1 \
  --out_dir ../experiments/static_reference_diagnostics \
  --candidate_duration_sec 0.5 --pre_check_sec 0.1 --post_check_sec 0.1 \
  --step_sec 0.5 --selection_rule first_qualifying \
  --min_valid_fraction 0.95 --require_all_cells_valid true \
  --stability_stats max_abs_d1_rel_s max_abs_d2_rel_s

# 显式阈值提取并附加到成分缓存（示例，阈值须先由源数据确认后填写）
PYTHONPATH=. $PY -m domainbed.scripts.extract_static_references \
  --mode extract --datasets TactileSelfAction \
  --selection_json path/to/confirmed_selection.json \
  --max_recordings 30 --out_dir ../experiments/static_reference_extract \
  --attach_cache_dir ../data/domainbed_tactile_components/TactileSelfAction_components
```

诊断报告字段：`mode`、`thresholds_confirmed`、`selection_params`、`records[]`（`recording_id`、`status`、`reason`、`n_frames`、`recording_metrics`、`candidate_summary`、`selected_metrics`）及 `confirmation_required`。未确认阈值时 `thresholds_confirmed=false`、`mode=diagnostic_only_no_thresholds`（手工诊断扫描可显式运行但不产生正式参考 bundle）；`extract` 模式要求显式选择参数及全场 d1+d2 有限阈值，仅 `total_*` 或缺少任一阶/阈值时拒绝。

## 8. 通用成分×处理接口（第二阶段数学契约）

实现位于 `DomainBed/domainbed/tactile_treatments.py`。入口：

```python
TT.apply_treatment(treatment_id, component_id, X, V, spec=None,
                   context=None, params=None, shared_split_id=None)
TT.restore_treatment(treatment_id, component_id, X_tilde, refs, V_tilde=None)
```

`TreatmentContext` 显式提供参考对象/按样本参考、区域掩码与名称、`frame_total_L` 或原始场 `raw_field_F`、记录体重及单位、事件区间、坐标参数、`zscore_eps`、`phase_steps`、`shared_split_id` 与参考协议信息；缺失输入产生 `missing_reference`/`not_applicable`，不补零。参考也可由 `B` 自动按 `b_k=phi_k(B_I;eta_k)` 派生并与目标形状对齐。

处理标识与方法：`N0` 恒等；`N_s` 去静态尺度；`N_B` 去静态基线；`N_H` 去空间区域；`N_L` 逐帧单脚份额；`N_static_total` 静态图空间总量归一化；`N_r` 坐标仿射；`N_z` 逐窗口逐足 z-score；`N_tau` 完整事件相位；`N_time_rel` 事件相对时刻/时间间隔；`N_w` 可选记录体重对照（与 `s` 分开）。

每个成分×处理结果返回：

- `status` 取 `applied / identity / degenerate / not_applicable / missing_reference` 之一；`not_applicable`/`missing_reference` 时 `X_tilde=None`、`V_tilde=None`（局部参考缺失时按样本/元素置 `V_tilde=0`，不伪造零）。
- `X_tilde`、`V_tilde`（报告输出有效性与被移除量）；`refs`（恢复参考数组，如 `s`、`b_k`、`mu/sigma/sigma_eps`、`L_reference`、相位区间/时长、坐标参数等）；`removed`（被移除/基线/区域/参考量）。
- `meta`：成分与处理、公式、参数、参考来源/值/单位/可用条件、作用轴与广播、输出有效性统计、被移除量形状、恢复公式与精确/近似属性、适用原因、`amplitude_degree`、`shared_split_id`。

首版适用要点：

| 处理 | 适用与恢复 | 不适用/退化 |
|---|---|---|
| `N0` | 所有对象，原样，精确恢复 | 无 |
| `N_s` | 依据已验证幅值齐次次数 `d_k`：场/载荷曲线/峰值/均值/积分/差分与加载率 `d_k=1`；`q`/区域占比/COP/载荷分布空间矩/左右不对称/速度 `d_k=0` 标 `identity`；`X=s^d X_tilde` 精确恢复 | 二值/事件/阈值派生量（接触几何、面积、时序）`not_applicable`；缺 `s` `missing_reference` |
| `N_B` | 连续量同型静态基线 `X-b_k`；`X=b_k+X_tilde` 精确恢复；残差可负 | 二值/事件/阈值派生量 `not_applicable`；无参考 `missing_reference` |
| `N_H` | 空间场 `(1-m_H)X` 与 `X_H=m_H X`；可加总量 `L_notH=L-L_H`；区域向量仅支持整布局区域通道；精确相加恢复；选择掩码与 `V_k` 分开 | 压缩 COP/空间矩/编码向量/部分切割聚合区域 `not_applicable`；缺区域掩码或总量区域参考 `missing_reference` |
| `N_L` | `F/L`、`L_r/L`、`F_max/L`，参考为同窗同脚原始 `L_l(t)`（`frame_total_L` 或原始场求和），乘回精确恢复 | `L/L=1` 标 `degenerate` 常量 1；已有 `q/q_r` 标 `identity`；事件/几何/窗口汇总/加载率 `not_applicable`；缺 `L` `missing_reference` |
| `N_static_total` | 非负静态连续幅值图（均值/峰值/积分/快照图）按每足空间和 `u` 归一化，`X=u X_tilde` 精确恢复 | 非常数负值/非静态图/非连续 `not_applicable`；全零常量图 `degenerate` 零输出且保留 `V` |
| `N_r` | COP/接触质心 `c_tilde=D^{-1}(c-r0)`、中心二阶矩 `K_tilde=D^{-1}KD^{-T}`（及速度尺度）精确恢复；默认 `r0=0,D=I` 为 `identity` | 无坐标/矩轴对象 `not_applicable`；非奇异对角/矩阵尺度校验；空间场非恒等配置仅改坐标元数据，`numeric_change=False`、`effective_input_intervention=False`，不插值/不改面积 |
| `N_z` | 连续量：时空场按样本/足统计 `T,H,W` 有效元素；静态场统计空间 `H,W`；曲线统计该足整段有效元素；低维按样本/足向量；标量组退化；`sigma_eps=max(sigma,1e-6)`；`X=sigma_eps X_tilde+mu` 精确恢复；只用有效元素 | 二值/事件 `not_applicable`；常量/标量组 `degenerate` 零输出且保留 `V`；无有效观测退化无定义 |
| `N_tau` | 连续时空场/曲线按完整单次事件 `tau=(t-t_on)/D_t` 重采样 16 相位点；相位网格与线性插值兼容现有 `norm.phase_field`；保存起止、时长、有效性、原因码；仅近似恢复事件区间内数据 | 多段/无接触/截断（触及窗口边界）/零时长不可用且不合并/补洞/选最长段；无事件信息 `missing_reference`；全部无完整事件 `not_applicable`；非时间轴/二值 `not_applicable` |
| `N_time_rel` | 低维事件时间量：绝对时刻 `(t-t_on)/D_t`（峰时刻足），时间间隔 `dt/D_t`（区域加载时间差、接触后达峰时间）；精确恢复 | 跨脚事件差、接触时长、非事件低维量、无完整单次事件 `not_applicable`；无事件信息 `missing_reference` |
| `N_w` | 可选 `X/w^{d_k}` 对照；逐样本记录体重与单位显式记录；`X=w^d X_tilde` 精确恢复；与 `s` 分离 | 缺体重 `missing_reference`，不以 `s` 替代；`d_k=0` `identity`；二值/事件 `not_applicable` |

常量/恒等/选择排除不写作缺测：`V_tilde` 保留原有效性语义，意图区域排除保存在 `selection_mask`；无有效观测才无定义。`norm.weight/frame_total/region_ratio/coord_cop/phase_field/zscore_field` 保留原实现作为历史固定输出与回归参照，不被通用接口改写。

## 9. 第一/二阶段新增分析入口与第二组比较管线

### 9.1 第一组新增对象分析

`domainbed/scripts/analyze_reference_objects.py` 将原量、静态基线/被移除量、残差 `R_k`、尺度归一量 `X/s^d` 与参考标量 `s`、区域 `region_H`/`region_notH` 及其空间汇总写入独立对象缓存（`objects_cache/`），并输出：

- `physical_recovery.csv`：`X_k=b_k+R_k`、`F=s(F/s)`、`X=X_H+X_notH` 等物理恢复误差与可用状态；
- `readout.csv`：窗口级动态对象的动作/身份读出 `U_Q`（纯参考派生静态对象 `baseline`/`reference_s` 不在此按窗口副本重复评分，行内标 `independent_static_observation=false`、`window_mapped_pairing=true`）；
- `static_object_readout.csv`：纯参考派生静态对象按唯一 `reference_id` 的独立读出，train/eval 参考集合互斥（同一参考不跨两侧；共享参考从验证侧排除并计入 `n_shared_refs_excluded`；一个参考映射多个窗口不增加独立样本数）；独立参考不足或无独立重复时输出 `status=insufficient_data` 与原因、损失为空，不输出伪造有限损失；充分时报告 `n_train_refs`/`n_eval_refs`/`n_total_unique_refs` 与读出结果；
- `combination_increments.csv`：关系对象对与“原成分+参考量”等组合的有方向增量 `Delta_Q(j|i)`（含静态对象窗口映射副本的组合显式标 `window_mapped_copy_not_independent=true`，仅作配对分析）；
- `recovery.csv`：编码空间自恢复/组合（基线+残差、区域+补集、尺度归一+`s`）恢复原成分；
- `manifest.json`：`object_status` 显式列出每个对象 `status/present/reason/role/independent_static_object/reference_source`；`static_reference_units` 记录每个唯一参考 ID/受试者-穿戴组及映射窗口数，`static_object_readout_summary` 记录独立静态读出状态；缺失参考时只在可用子集上运行并标 `subset_run=true`，不生成零填充对象。

第一组入口与第二组共用严格 `(subject, wear_condition)` 绑定及已检查的不重叠映射校验（可用 `--reference_mapping_file` 显式指定；默认从缓存 `static_references.mapping_file`/`static_reference_mapping.json` 读取）。映射校验同时核对当前缓存的逐行样本身份/顺序/录制键/区间依赖与成分缓存、源缓存 manifest 结构字段；若映射缺失、版本/状态不符、签名不匹配或依赖失效（含旧版映射），入口记录明确错误（指出不匹配的具体样本行/字段或 manifest 字段）并将样本标 `missing_reference`、跳过相关对象/处理并报告原因，不按 bundle 临时重建映射，也不沿用旧的重叠结论。

```bash
cd DomainBed
PYTHONPATH=. $PY -m domainbed.scripts.analyze_reference_objects \
  --components_dir ../data/domainbed_tactile_components/TactileSelfAction_components \
  --component field.full --region_name heel \
  --reference_file ../data/domainbed_tactile_components/TactileSelfAction_components/static_references.json \
  --reference_mapping_file ../data/domainbed_tactile_components/TactileSelfAction_components/static_reference_mapping.json \
  --split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json \
  --out_dir ../experiments/stage1_reference_objects --folds 0 \
  --probe_families linear --probe_steps 100 --epochs 1 --device cpu
```

未提供参考时同样可运行（`--no_encoder_analysis` 可仅生成对象状态与物理报告），`baseline/residual/reference_s/scale_normalized/region_H/region_notH` 标 `missing_reference`，仅 `original` 入缓存。

### 9.2 处理结果缓存与第二组比较

`domainbed/tactile_treatments.py:apply_treatment` 的结果可由 `tactile_stage2_pipeline.generate_treated_component_cache` 写成 `tactile_components` 兼容的缓存目录（`manifest.json`/`meta.npz`/`sensor.npz`/`refs.npz`/`components/`），并额外保存 `removed_quantities/`、`treatment_references.npz` 与 `manifest.treatment`（处理公式/参数/参考来源与单位/恢复关系/被移除量/共享划分标识/协议）。不适用或缺失参考时不写处理成分目录。

`domainbed/scripts/run_stage2_comparison.py` 对固定成分、固定处理/参考/区域与共享 split：

1. 生成处理后成分缓存（可选 `--reference_file`、`--region_name` 或 `--region_mask_file`、坐标参数、`--reference_features_file`、记录体重）；参考严格按 checked mapping 的 `(subject, wear_condition)` 绑定到样本，禁止单条参考全局广播，无匹配样本保持 `missing_reference`；
2. 对每个外层 fold 用同一编码模板分别重新训练处理前与处理后分支编码器；训练/验证仅取非测试源域环境的 in/out split，测试环境索引被排除并断言无泄漏（`formal_loso=true, leaks_test_env=false, encoder_retrained=true`）。**处理前(`before`)与处理后(`after`)编码器必须使用完全相同的共同可评价训练子集与共同可评价验证子集**训练/模型选择：由既有共同可评价规则（处理状态 `applied/identity/degenerate` 且 before/after `V` 均至少一个有效元素）计算后再限定在源域 fold 的 train/val 范围内；逐折/逐编码器记录 `n_train_encoder`、`n_val_encoder`、`coverage_train_encoder`、`coverage_val_encoder`、训练/验证索引哈希及实际索引文件 `indices.json`，并写入 `manifest.json`（`fold_tracking`/`encoder_subsets`/`encoders_retrained`）、`config.json` 与结果 CSV 追踪字段；若共同可评价训练或验证子集为空则该折跳过（`skipped=true, status=insufficient_data`），不训练编码器也不输出正常结果；伙伴成分编码器同样限定在共同可评价子集与伙伴成分有效样本的交集内训练/验证，外层源域隔离不回退；
3. 冻结编码后输出：
   - `results.csv`：处理前后同目标/同基线的 `R_Q`、`U_Q_before`、`U_Q_after`、`delta_U_Q=U_Q_after-U_Q_before`；跨人动作行的 `B_cross=R_Y^cross(before)-R_Y^cross(after)`（`>0` 表示跨人动作改善）；仅使用处理前后共同可评价子集（见下）并报告覆盖率；
   - `restoration.csv`：用保存 refs 补回参考/移除量的物理恢复公式、精确/近似属性、最大绝对误差、有效元素数（`n_valid_elements`）、被移除量键与参考来源/单位，并报告覆盖率；
   - `physical_readout.csv`：直接在物理空间展平表示上训练同一探针的对照 `U_Q` 与变化，不依赖编码器重训；使用同一共同可评价子集并报告覆盖率；
   - `recovery_before_after.csv`：冻结编码恢复原成分的损失/增益对照（处理前自编码恢复 vs 处理后编码到原成分）；使用共同可评价子集并报告覆盖率；
   - `combination_changes.csv`：指定伙伴成分时组合增量 `Delta_Q(j|i)` 与 `Delta_Q(i|j)` 的处理前后变化；进一步要求伙伴成分样本有效并报告覆盖率；
   - `reference_control.csv`：提供参考特征时的 `before_only/after_only/before_plus_reference/after_plus_reference` 显式对照（默认不自动把参考拼入处理后预测头），使用共同可评价子集并报告覆盖率；
   - `manifest.json`/`config.json`：记录处理、参考、来源、fold/split hash、编码器重训标记、逐折协议、覆盖率、可评价规则、被跳过折与文件清单。

可评价样本规则：对每个 treatment×component，样本可评价当且仅当处理状态为 `applied/identity/degenerate` 且处理前与处理后 `V` 至少各有一个有效元素；处理前后比较使用共同可评价子集（before 与 after 都有效可评），并以该同一子集训练/评价读出探针，同时作为处理前/处理后编码器（以及伙伴成分编码器在伙伴有效掩码交集内）的共同训练/验证子集。局部缺参考等导致处理后 `V` 全无效的样本属于“不可用缺失”，被排除并计入 `n_total`/`n_evaluable`、`n_train_total`/`n_train_evaluable`、`n_eval_total`/`n_eval_evaluable`、`coverage_train`/`coverage_eval`、`n_train_encoder`/`n_val_encoder`、`coverage_train_encoder`/`coverage_val_encoder` 等覆盖率字段（CSV 行与 `manifest.fold_tracking[fold].coverage`/`encoder_subset`/顶层 `coverage`），不得与“信息下降”混淆。若某折没有可用的可评价训练样本、可评价验证样本或可评价评价样本（例如测试折样本全部缺参考导致处理后 `V` 全零），该折明确标 `skipped=true`、`status=insufficient_data` 并记录原因，不训练编码器、不输出有限正常损失冒充结果；全部折均如此时顶层 `manifest.status=insufficient_data`、`skipped=true`、`results.csv` 为空。全有效时编码器保持使用完整源域 fold train/val（裁剪后）的原有行为。

```bash
cd DomainBed
PYTHONPATH=. $PY -m domainbed.scripts.run_stage2_comparison \
  --components_dir ../data/domainbed_tactile_components/TactileSelfAction_components \
  --component field.full --treatment N_z \
  --region_name heel \
  --out_dir ../experiments/stage2_smoke_nz \
  --folds 0 --probe_families linear --probe_steps 100 \
  --latent_dim 32 --epochs 1 --device cpu

# 使用已确认参考/区域与显式参考特征对照，并比较与另一成分的组合增量
PYTHONPATH=. $PY -m domainbed.scripts.run_stage2_comparison \
  --components_dir ../data/domainbed_tactile_components/TactileSelfAction_components \
  --component field.full --treatment N_B \
  --reference_file ../data/domainbed_tactile_components/TactileSelfAction_components/static_references.json \
  --reference_mapping_file ../data/domainbed_tactile_components/TactileSelfAction_components/static_reference_mapping.json \
  --region_name heel --combo_partners load.total \
  --reference_features_file path/to/reference_features.npy \
  --split_file ../data/domainbed_tactile_components/split_TactileSelfAction.json \
  --folds 0 1 --out_dir ../experiments/stage2_nb
```

处理结果与被移除参考量的组合仅出现在 `restoration.csv`、`recovery_before_after.csv` 与显式 `reference_control.csv` 对照中；`results.csv` 的 `U_Q_after` 始终只使用处理后成分编码。

## 10. 待确认数值参数与已知边界

- 源数据准静态片段提取仍需确认：候选片段时长、前后检查范围、搜索步长、选择规则、有效比例/全格有效要求，以及 `stability_stats` 对应的每个阈值（正式提取至少需一项全场 d1 与一项全场 d2 统计及有限阈值，`total_*` 仅作诊断辅助）。`configs/tactile_references.json` 中这些字段保持 `null`/空；诊断报告输出候选统计后应据源数据一次性固定，再以 `--selection_json` 提取。
- 源数据候选定义（自采站立类动作编号、MovePort `still`、UnderPressure `IdleCrouchingSittingKneeing` 子片段）记录在配置 `sources` 中，可在确认后调整；自采穿戴条件当前按受试者与日期区分，MovePort/UnderPressure 源元数据无明确穿戴字段时仅按受试者分组并在记录中写明。
- `N_z` 首版固定轴规则与 `sigma_eps` 下限 `1e-6`（可在 `TreatmentContext.zscore_eps`/`params.eps` 显式覆写）；其他分通道/分区域轴、先处理完整场再派生以及学习式解耦 `T_a` 不在本轮接口内。
- `N_r` 首版默认 `r0=0,D=I` 为恒等；非默认原点/尺度必须显式配置；支持非奇异对角或矩阵尺度，空间场仅改坐标元数据，不插值、不改真实面积。
- UnderPressure `IdleCrouchingSittingKneeing` 为混合活动序列，确认站立子片段阈值前不得整条作为静态参考；MovePort `still` 整条录制同样必须通过子片段稳定性检查；自采动作 01 整条包含重心移动，不得默认静态。
- 现有 smoke 缓存（`data/domainbed_tactile_components/`，各 8 窗口、45 成分）已按扩展 schema 生成；静态参考对象尚未全量生成，分析入口按配置/子集运行并在 `object_status`/`reference_protocol` 中明确标记缺失。

## 11. 信息空间展示与字段关系图分析层

该分析层由 `domainbed/information_structure.py`、`domainbed/information_structure_figures.py` 与 `domainbed/scripts/analyze_information_structure.py` 实现，按《信息空间展示与字段关系图：实验执行规范》第 3–13 节读取既有成分缓存、逐折冻结编码器、共享划分及已有静态参考/Stage-2 产物。它只新增读取与分析产物，不修改 45 个成分算子、历史 `norm.*` 定义、参考选择、归一化、编码训练或 DomainBed 分类算法。

输入与边界：

- 冻结编码器按外层折校验 dataset、fold、实际留出环境身份与 split hash，并要求每个被请求成分的有效 checkpoint（`encode_components(..., require_all=True)`），不使用随机初始化回退。
- PCA、KMeans 与物理标量分箱边界只在源训练支持上拟合；验证/测试只使用保存的均值、投影矩阵、簇中心与切点投影/分配/计分。`source_val` 为主分析，`cross_test` 单独输出；`joint_display` 仅把两集合投到同一折同一坐标用于展示，不进入正式关系或训练。
- PCA 输入为冻结编码器原始输出，仅中心化，`svd_solver=full`，不做 StandardScaler、白化或 L2；聚类使用累计解释方差 ≥ 阈值（默认 0.95）的最小维数 `d95`。无总方差标 `constant`，源训练有效样本不足 2 标 `insufficient_data`，单一有效轴显示一维点带且不虚造 PC2。
- 主聚类 `k=5`，敏感性 `k=3,10` 分别完整保存；`k-means++`, `n_init=50`, `max_iter=300`, `tol=1e-4`, `random_state=0`, `algorithm=lloyd`。源训练有效样本或不同向量少于 `k` 时标 `insufficient_data`，不隐式降低簇数。
- 物理标量在源训练拟合单位上离散化：唯一值 ≤5 保留原离散值；>5 使用线性分位五分位，重复边界合并并记录实际箱数，分界点归右区间、首尾区间向 ±∞ 延伸；原离散模式评价新值保留实际类别并标 `unseen_value`。体重边界按唯一受试者记录拟合，静态参考尺度按唯一有效 reference ID 拟合，动态窗口属性按窗口拟合。
- 任务基准固定为 `task.action`，保留数据集原动作类别（自采 11 类、MovePort 4 类、UnderPressure 4 类）；动作标签缺失/非法时明确失败；数值动作 ID 不做五分位分箱，且不参与 PCA/KMeans 拟合。
- 关系分数按 bit 熵计算 `F(i→j)=1-H(Q_j|Q_i)/H(Q_j)=I(Q_i;Q_j)/H(Q_j)`，`C=F-E_perm[F]`；固定边际期望用超几何解析公式计算，保留负 `C`，不使用 AMI/NMI 替代。空共同支持、共同支持少于 2 个观测或任一节点在共同支持上为常数时，双向均标不可估计并保留原因，数值字段留空而非填 0。
- 节点分为 `raw.<component>`、`latent.<component>`（敏感性 `latent.<component>::k<K>`）、`attribute.*`、`treated.<component>::<treatment>` 与 `state.<node>` 等独立命名空间；状态节点单独记录 `valid/partial_valid/missing_reference/event_undefined/non_overlap_unverifiable/missing_observation/not_applicable/invalid_output/unseen_value/...`，有效零或退化零不当作缺失，缺参考与无定义事件不进入普通实值类别。
- 提供 `--stage2_dir` 时读取既有 Stage-2 处理前后比较产物（含共同可评价集合、逐折 before/after 编码器及训练/验证索引、参考协议），分别在各分支源训练共同支持上拟合 PCA/聚类，用相同共同评价支持比较关系分数，并链接已有 `delta_U_Y/delta_U_S`、动作交叉熵/准确率、`B_cross`、物理/编码恢复与组合增量；未提供时 `before_after_relations.csv` 标 `not_supplied`，无 readout 时标 `readout_not_supplied`。

命令示例：

```bash
cd DomainBed
PY=${PYTHON:-python}   # 或指向 conda 环境中的 python
PYTHONPATH=. "$PY" -m domainbed.scripts.analyze_information_structure \
  --components_dir ../data/domainbed_tactile_components_full/TactileUnderPressureAction_components \
  --encoder_dir path/to/pretrained_encoders \
  --split_file path/to/shared_split.json \
  --folds 0 \
  --components field.full load.total load.region dist.relative dist.cop time.contact_duration_foot \
  --reference_component field.full \
  --task_target action \
  --attributes subject weight_kg static_scale_s window_mean_total_load \
  --scopes source_val cross_test \
  --cluster_k 5 --sensitivity_k 3 10 \
  --pca_variance 0.95 --n_init 50 --max_iter 300 --tol 1e-4 --seed 0 \
  --out_dir ../experiments/information_structure/underpressure/fold0
```

可选参数 `--reference_file`/`--reference_mapping_file` 指定静态参考 bundle 与 checked mapping；`--existing_analysis_dir` 链接既有 Stage-1 读出/恢复/组合产物；`--stage2_dir` 链接既有 Stage-2 处理前后比较目录；`--max_display_points` 仅控制展示层确定性抽样（默认 5000，random_state=seed），不改变统计与关系计数。

产物（`<out_dir>/`）：

- `config.json`、`manifest.json`：请求/实际参数、软件版本、随机种子、数据集/折/实际留出身份/split hash/编码器来源、协议、文件清单、跳过记录与链接产物摘要；
- `node_registry.json`：每节点 `node_id/node_kind/source_component/treatment_id/value_source/unit/validity_rule/native_unit_of_observation`、拟合单位、静态参考对象与按折拟合记录；
- `sample_index.csv`、`node_status.csv`、`coverage.csv`、`component_valid_fraction.csv`、`discrete_labels.csv`：稳定样本键、状态、覆盖率、逐样本元素有效率与离散标签/缺失状态；
- `pca/<node>/`（多折时 `pca/<node>/fold<K>/`）：中心化均值、完整奇异值/方差谱、完整与 d95 投影矩阵、`d95`、拟合索引与签名及二维坐标；多折轴不拼接；
- `quantizers/<node>/`：主/敏感性簇中心、拟合标签与索引签名，或原始类别/分箱切点与拟合单位（体重唯一受试者记录、静态尺度唯一 reference ID、动态窗口）；
- `pair_relations.csv`、`task_anchor_relations.csv`、`state_relations.csv`、`cluster_task_composition.csv`、`relation_edges.csv`、`before_after_relations.csv`、`multifold_summary.csv`、`supports/support_index.json` 与 `supports/support_indices.npz`；
- `figures/`：整体 PCA 面板（动作/身份必需，属性按可用性追加，连续与离散两版，相同点位与视窗，跳过原因记录于 `figure_index.json`）、聚类组成三图、双向 F/C 热图、双向关系平面、精简关系图（保留任务节点与公式/恢复/统计边区分，默认每目标最多 3 条正 C 来源边仅绘图裁剪）、状态关系图、处理前后汇总图（有配对产物时）及各图 PNG 与 SVG/PDF；
- `before_after_quantizers/` 与 `before_after_relations.csv`：仅在提供配对 Stage-2 目录时含处理前后共同可评价拟合与评价结果。

### 11.1 基准标签区域背景与派生量叠加（PCA label regions）

在完整场 common PCA（`reference_component`，默认 `field.full`）及各成分自身 PCA 的显示平面 PC1/PC2 上，增加以基准标签区域为背景的图组，用于直观展示其他派生量/属性在基准标签区域中的分布与近似度。默认开启，可用 `--pca_label_regions off` 或 `--disable_pca_label_regions` 显式关闭；也可用 `--pca_region_base_labels` 指定基准标签节点（`task.action` 始终必需并自动包含，默认附加可选的 `attribute.subject`）以及 `--pca_region_overlays` 指定叠加派生量节点（默认自动 = 已解析属性节点 + 主 latent 成分簇标签节点）。

- **区域拟合方法与边界**：对每个坐标成分 × 基准标签，在**源训练支持**的显示平面 PC1/PC2 坐标上拟合确定性的最近类中心（Voronoi）区域划分器（每类取源训练显示坐标算术均值；类别顺序确定性 tie-break；不量化/不分箱原标签类别，`task.action` 保留原类别）。拟合样本索引、哈希/签名、类别、中心、参数与坐标空间写入 `pca_label_regions.json`、`pca_label_regions_fit_indices.npz`、`config.json`、`manifest.json` 与 `node_registry.json`；验证/测试标签不参与拟合。区域划分仅用于 PCA 显示背景，不改动正式读出、关系或聚类指标。
- **图件表达**：新图以轻量半透明色块/区域底色（`light_tint_fill`）表示各标签区域，区域边界统一用**虚线**（`dashed`，SVG 为 `stroke-dasharray`）绘制；源训练拟合支持集以拟合类中心菱形标记与图注中的 `fit_support=source_train`/`n_fit`/`fit_indices_hash` 表示，展示支持集以 `display_support=scope`/`n_display`/抽样哈希/视窗表示并在图注中区分。基准标签区域颜色/名称在图例与同折所有相关面板中保持一致；叠加派生量用独立点标记（类别型用三角点与独立色表/图例，连续型用连续色条并标注缺失灰点计数），统一图例区分基准标签区域、拟合中心、边界虚线与叠加派生量。
- **同一坐标与点位规则**：派生量叠加面板（`pca_label_region_overlay_*`）只用共同完整场 `reference_component` PCA 坐标及与基准面板完全相同的显示点位、确定性抽样、视窗与抽样哈希（`displayed_points_identical_to_base_panel=true`、`view_identical_to_base_panel=true`、共享 `display_sample_indices_hash`），派生量为逐样本标签/值对应而非其他编码器坐标叠加。其他成分自身 PCA 面板（`pca_label_region_base_*` 带成分标识）分别在各编码器自己的 PC1/PC2 坐标上拟合/显示，并在元信息与图注明确 `encoder_specific_not_aligned_across_encoders`；不跨不同编码器 PCA 轴叠放或比较坐标。处理前后分支亦只在各自拟合坐标上展示，不做跨轴对齐/距离比较。
- **边界/跳过**：PCA 为 `constant`/`insufficient_data` 时区域模型标不可估计并记录原因；仅单一有效轴（`one_dimensional`，无 PC2）时跳过区域并记录 `pca_one_dimensional_no_pc2_region_not_fabricated`，不制造 PC2 或区域；源训练基准标签类别少于 2（如单受试者折的身份基准）标 `constant` 并记录 `fewer_than_2_classes_on_source_train`；基准标签节点不可用或无有效点时按原因跳过；叠加派生量无可用标签/显示点值时输出图跳过记录，不伪造区域或填零。跳过记录均写入 `pca_label_regions.json`、`figures_skipped` 与（基准不可用时的）一致性表跳过行。
- **描述性区域一致性统计**：新增 `pca_label_region_consistency.csv`（长表）与 `pca_label_region_consistency.json`（汇总 JSON），仅基于 `source_val`/`cross_test` 等规定显示支持集的**完整合格样本**（非绘图 5000 点抽样）计算。字段包括各标签区域占位计数/比例、基准真实标签×区域混淆矩阵（计数、区域内比例、按真实标签比例）、基准区域一致率 `base_region_agreement_rate` 与区域纯度 `base_region_purity`、派生量标签×区域混淆矩阵（计数、区域内/标签内比例、派生标签多数区域 `derived_majority_region`、`derived_region_purity`、`derived_region_agreement_rate`、加权/平均区域纯度 `weighted_derived_region_purity`/`mean_derived_region_purity`、多数区域与基准真值一致率）、`overlay_continuous_by_region` 的连续值计数/均值/标准差/四分位统计，以及 `n_display_support`/`n_pair`/是否未见解标签计数等。每行与 JSON 均显式携带 `is_descriptive_display_region_consistency=true`、`not_formal_readout_or_prediction_performance=true`、`not_causal_interpretation=true`、`not_for_cross_encoder_axis_comparison=true` 与说明文字：这些结果只是显示区域层面的描述性一致性，不替代正式读出/预测性能，不作因果解释，也不用于跨编码器坐标比较。
- **产物与开关**：默认生成的图件类型加入 `figures/figure_index.json`（kind=`pca_label_region_base` / `pca_label_region_overlay`，均含 PNG/SVG/PDF 与拟合/展示元数据）；新增文件 `pca_label_regions.json`、`pca_label_regions_fit_indices.npz`、`pca_label_region_consistency.csv`、`pca_label_region_consistency.json` 均在 `manifest.json` 的 `files`/`counts`/`pca_label_regions`、`config.json` 的 `pca_label_region_settings` 与 `node_registry.json` 的 `pca_label_regions` 中登记。关闭开关时仍写出带 `enabled=false/status=disabled` 的契约文件，不生成区域背景图。

定向测试：`PYTHONPATH=. "$PY" -m unittest domainbed.test.test_information_structure -v`（覆盖区域拟合仅源训练、测试标签变更不影响中心/签名、虚线边界与图件生成、叠加同点位/同视窗、一致性统计字段/标志、缺失/常数/1D 跳过及显式开关）。
