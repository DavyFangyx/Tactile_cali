# RGB / MOCAP 对齐与日期标定

此目录保留 BVH23、TRC53、空间/相机 QC、overlay 与 CSV 导出。
`bvh_motion.py` 只读原始 BVH hierarchy/offset/channels；无 legacy CSV 或固定人体骨长分支。
BVH23 是 MOCAP-derived 23-joint skeleton labels，session TRC53 是独立 marker 轨迹；
标定用 Body_0 的 12 marker 不属于人体标签。

## 当前前置流程（2026-10-25修订）

新数据集先用 `python -m Data_Process.vision.alignment_review` 从原始标定采集重新拟合K/D、world→camera与Body_0→world，先以同日期raw `2_multi` 棋盘观测校核相机点序一致性，再固定相机几何生成四方向BVH23四路overlay（每候选仅static图片/dynamic视频），再用 `python -m Data_Process.pipeline.runner --alignment-review DIR_evidence --alignment-choice ID` 显式绑定新run。详细顺序以根README为准。

当前选中参数在run/alignment_calibration中，选定时间偏移和证据在alignment_selection.json中；普通处理入口优先且只能使用该选择，不再隐式用4_Dataset替代。下面无selection的底层 `--calibration-json` 通道用于生成待审候选，历史已发布参数只作兼容读取。

## 正式运行契约

- 项目根默认为本源码树的工作区根；各模块统一引用 `Data_Process.common.sources.DEFAULT_PROJECT_ROOT`，不依赖当前 cwd。
- 已绑定run读取本次所选 `alignment_calibration/<date>/<date>.json` 的四机 K/D/R/t 与
  `mocap_raw_to_checkerboard_world.input_scale/equation/R/t`。
  缺失/错误日期或非法矩阵直接失败，不回退旧 cache、不在 runtime 重做拟合。
- TRC loader 已将 mm 乘 0.1；BVH 使用 native 项目单位。两者再执行
  `Xw = R_mw @ X + t_mw`，不重复乘 0.1，不额外变换轴。
- 时间同步只读 `AlignReviews_csv/<session>.csv`，日期由已解析的 raw source 显式传入，
  或来自 reviewed recording 路径；不从 S1/S10/S13 前缀猜日期。
  recording 必须能从 reviewed cam1 路径精确重定位，不猜短 session 名。
- `mocap_time = visual_time - reviewed_offset + mocap_time_shift`；默认 shift 为 0.40 秒。
  BVH/marker 的 validation 与 training 共用帧范围、时间映射实现。
  reviewed start/end 是闭区间；请求越界、非正 stride/frame-count 均拒绝，不静默裁剪。
- 所有 CLI 写阶段必须传 `--run-dir`。overlay 和 CSV 导出保留原有输出格式。
  marker overlay 直接读取原始 session TRC，不需要先导出 marker CSV。

```bash
cd /data/lizhe/projects/Tactile/RGB_Process
source /data/lizhe/miniconda3/etc/profile.d/conda.sh
conda activate Tactile
python run_mocap_camera_alignment.py self-test
python run_mocap_camera_alignment.py S13051 train-data --frame-count 8 --run-dir 3_Result/processed/preprocessing_runs/EXPLICIT_NEW_RUN
python run_mocap_camera_alignment.py S13051 validation --frame-count 8 --mocap-time-shift 0.40 --run-dir 3_Result/processed/preprocessing_runs/EXPLICIT_NEW_RUN
python run_marker_camera_alignment.py S13051 validation --frame-count 8 --mocap-time-shift 0.40 --run-dir 3_Result/processed/preprocessing_runs/EXPLICIT_NEW_RUN
```

相对 `--run-dir` 以项目根解析。正式 BVH 输出位于该 run 的
`mocap_camera_alignment/<session>/from_bvh/`；marker 对应 `from_marker/`。
其中保留 `training_data/`、`static/`、`dynamic/`、manifest 与已加载变换的运行记录。
普通 runtime 不读取 raw Body_0，因此不伪造 marker-fit 指标或 correspondence CSV；
只有有 raw 观测的候选/QC 阶段才生成该 CSV。

## 候选 → 人工确认 → 发布 → runtime

下面是精确接口示例，命令未在整理任务中执行。既有日期 20260810 用于说明配置格式；
它已有已验收 JSON，`publish` 会拒绝覆盖。新日期必须换成自己的采集日期、TRC、
人工验证的 Body_0 排列及方向；下面排列不可当作新日期默认值。

日期配置 JSON 示例：

```json
{
  "date": "20260810",
  "calibration_trc": "1_Data/20260810/mocap_ori_trc/calibration.trc",
  "image_size_px": [1624, 1240],
  "marker_target_ids_by_source": [11, 9, 5, 8, 0, 3, 4, 6, 1, 2, 10, 7],
  "camera_corner_orders": {
    "cam1": "identity",
    "cam2": "identity",
    "cam3": "r180",
    "cam4": "identity"
  }
}
```

Body_0 数组下标是 source id，值是 target marker id，必须为 0..11 的排列。
`camera_corner_orders` 支持 `identity/r180/flip_rows/flip_cols`，均为相对于
当前 detector 的 5×8 角点顺序的**显式待验假设**。历史 r180 结论不保证某张新图的
自动角点顺序相同；需要检查候选 overlay/多视图及人体方向，每种假设使用新的候选根。
单位/棋盘契约固定为 8×5 内角点、格长 6.0、TRC mm→world 比例 0.1。

```bash
project_root=/data/lizhe/projects/Tactile
capture_date=20260810
intrinsics_run="$project_root/3_Result/processed/calibration_candidates/intrinsics_review_v1"
candidate_run="$project_root/3_Result/processed/calibration_candidates/world_review_v1"
config_json=/absolute/path/to/date_config.json

# 1. 四机内参：输出 <intrinsics_run>/<date>/mtx*.txt、dist*.txt 与摘要。
python -m calibration.intrinsics --project-root "$project_root" --date "$capture_date" --candidate-root "$intrinsics_run" --save-corners

# 2. 外参 + Body_0 候选：输出 <candidate_run>/<date>/<date>.json 及 QC/来源 hash。
python -m calibration.world_candidates build --project-root "$project_root" --date "$capture_date" --candidate-root "$candidate_run" --intrinsics-dir "$intrinsics_run/$capture_date" --date-config "$config_json"

# 3. 显式使用候选作 overlay，尚未发布也能人工比较方向/排列。
python run_mocap_camera_alignment.py S13051 validation --project-root "$project_root" --calibration-json "$candidate_run/$capture_date/$capture_date.json" --frame-count 8 --run-dir 3_Result/processed/preprocessing_runs/candidate_overlay_review_v1
python run_marker_camera_alignment.py S13051 validation --project-root "$project_root" --calibration-json "$candidate_run/$capture_date/$capture_date.json" --frame-count 8 --run-dir 3_Result/processed/preprocessing_runs/candidate_overlay_review_v1
python run_mocap_camera_alignment.py S13051 diagnostics --project-root "$project_root" --calibration-json "$candidate_run/$capture_date/$capture_date.json" --date-config "$config_json" --run-dir 3_Result/processed/preprocessing_runs/candidate_geometry_review_v1
python run_mocap_camera_alignment.py "$capture_date" camera-diagnostics --project-root "$project_root" --calibration-json "$candidate_run/$capture_date/$capture_date.json" --run-dir 3_Result/processed/preprocessing_runs/candidate_geometry_review_v1
sha256sum "$candidate_run/$capture_date/$capture_date.json"
```

若略去 `--intrinsics-dir`，build 只允许该日期既有的
`3_Result/<date>/1_single_camera` 作为来源；其它候选目录必须带相符日期、棋盘与
四机分辨率的 `single_camera_calibration_summary.json`。
候选根必须在 `3_Result/processed/` 内，不能指向 production `camera_world_extrinsics/`；
同名日期目录已存在即拒绝，无 `all`、`overwrite` 或自动 promotion。
单图低重投影误差不证明棋盘方向正确。历史多视图/BA 升格参数由已有日期 JSON 保留；
本工具没有新增 BA 算法，也不承诺从原始图像复现这些历史升格值。

人工核对四机方向、Body_0 mapping、同步人体 overlay 以及必要的独立几何证据后，
填写 review JSON，证据路径可为项目相对路径或绝对路径，必须实际存在：

```json
{
  "date": "20260810",
  "candidate_sha256": "填写上述候选JSON的实际SHA256",
  "reviewer": "实际复核人",
  "human_reviewed": true,
  "camera_directions_confirmed": true,
  "body0_mapping_confirmed": true,
  "four_camera_overlay_confirmed": true,
  "evidence": [
    "3_Result/processed/preprocessing_runs/candidate_overlay_review_v1/mocap_camera_alignment/S13051/from_bvh/validation_manifest.json"
  ]
}
```

```bash
# 4. 仅对尚未存在正式日期 JSON 的新日期执行；既有日期绝不覆盖。
python -m calibration.world_candidates publish --project-root "$project_root" --date "$capture_date" --candidate-root "$candidate_run" --review /absolute/path/to/review.json
# 5. 发布后去掉 --calibration-json，runtime 默认读取 4_Dataset/<date>/<date>.json。
```

publish 检查候选与 review 的 date/hash、一一确认字段、证据文件及构建输入 hash；
`acceptance.json` 与源文件/角点/误差保留在 processed 候选目录，dataset 只接收参数 JSON。
人审失败应修改显式配置并生成新候选，不编辑/覆盖已有正式 JSON。

## QC 来源与接口

`load_fixed_alignment_cameras(project_root, date, camera_ids=(1,2,3,4), *, calibration_json=None)`
返回投影/positive-depth API。`load_fixed_spatial_transform(project_root, date, *,
calibration_json=None, for_qc=False, date_config=None)` 返回已发布 bridge。
显式 `calibration_json` 是人工复核通道，manifest 中标记为 candidate。

`fit_body0_transform(project_root, date, *, config=None)` 仅用于候选/QC；新日期必须提供
经 `load_candidate_config()` 验证的 config。六个历史日期保留显式 Body_0 来源和 mapping 供 QC。
`for_qc=True` 用 raw TRC 检查**当前加载的** bridge，不用新拟合值替换它。
正式 camera-world QC 读取原有 cache 的角点/图片等观测，但投影使用 dataset JSON 中的矩阵；
显式候选 QC 读取对应候选目录。原始图像、TRC、旧 cache 及升格证据均保留不改。

最小验证（均在 conda Tactile）：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_bvh_motion.py' -v
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_spatial_transform.py' -v
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_calibration*.py' -v
```
