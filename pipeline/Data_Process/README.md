# Data_Process

统一 RGB、MOCAP/BVH23 和足底压力处理入口。`RGB_Process/`、`tactile_pipeline/`、`fixpipe/` 原件保留只读；新代码不导入这些旧代码树。压力算法、阈值、锚点和 native 数组契约保持原样。


## 模块与数据

| 模块 | 职责 |
|---|---|
| `common/` | dated session身份、reviewed时间轴、共享采样计划、设备选择、哈希和输出范围 |
| `pipeline/` | 输入冻结、阶段状态/恢复、联合验证、唯一publisher |
| `vision/` | raw标定、多视图角点方向、四Body_0候选、SAM自动评分、BVH23/TRC53、masks、method_1_offset+DeepFillv2 |
| `pressure/` | 原始行故障格/脉冲/基线处理、冻结quality重放、显式墙钟targets最近行映射 |

默认读 `0_Calibration/`、`1_Data/`、`AlignReviews_csv/`。BVH23是骨架关节标签；TRC53用于人体marker投影，Body_0的12点仅用于标定。仅保留reviewed RGB↔MOCAP同步、默认`+0.40s` raw BVH补偿和空间marker offset搜索，不读fixpipe修正offset或外部facts。

压力质量材料默认显式记录为本地 `tactile_pipeline/data/quality_rows/`，历史身份/legacy advisory来自 `tactile_pipeline/inputs/raw_manifest.csv`，锚点来自迁入的 `pressure/configs/calibration_anchors.json`。这几项是**数据来源**，不是旧代码依赖；prepare将本次需要的质量包、锚点和inventory复制到artifacts并绑定hash。可用`--quality-root`、`--anchors-path`、`--raw-manifest`指定输入，适用于inspect/prepare。后续阶段只消费冻结副本，同时核验原始来源未变。

旧890脚中490脚有质量包；缺包不能当全有效。没有可用墙钟、空侧、非单调时间或未能证明质量包属于本次raw时，允许通过`pressure.processing` API生成受限native；完整aligned/publish拒绝缺证据。新session无旧inventory仍能数值处理，不能自动生成历史PressureWasher标签或新悬空锚点。详见 [压力接口与限制](pressure/README.md)。

## 两个输出根

```text
<artifacts>/
  inputs/INPUT_REPORT.json          # 同一session清单中的视觉/压力能力
  pressure_inputs/                  # 冻结质量/锚点/来源证据
  candidates_fit/                   # raw日期拟合
  candidates/                       # 每日期四个方向的BVH预览
  candidates_evidence/              # 参数/hash/AUTO_SELECTION
  run/
    RUN_MANIFEST.json
    SAMPLING_PLAN.json              # 各模态共享的不可变计划
    alignment_calibration/
    mocap_camera_alignment/
    rgb_human_masks/
    marker_removal/
    pressure/<date>/<group>/<session>/
      native/{left,right}.npz
      native_manifest.json
      aligned/{aligned_pressure.npz,aligned_manifest.json}
  publish_dryrun/ publish_final/    # 计划、hash及发布报告

<dataset>/
  rgb/<date>/<group>/<recording>/meta.json
  rgb/.../{camera,human_masks}/
  bvh/<date>/mocap_ori_bvh/<session>/
  mocap/<date>/<session>/joints_3d_world.csv
  config/calibration/<date>.json
  pressure/<date>/<group>/<session>/aligned_pressure.npz
  pressure/<date>/<group>/<session>/{left,right}.npz
```

两根互不包含。dataset默认是artifacts同级的`<artifacts-name>_dataset`；preflight不创建dataset，publish只复制到新目录并校验hash。meta使用dataset相对路径，含pressure行索引和时钟契约。左右脚完整native NPZ与aligned同目录发布，保留全部原始行及处理阶段数组；QC、处理日志和审计不发布。marker-removal的repair mask仅保留于artifacts的`run/marker_removal/`下，用于处理和质量校验，不复制到dataset，meta也不包含`repair_mask_path`。

默认输出在`3_Result/processed/dataset_builds/`。显式指定`1_Data/`或`4_Dataset/`下**全新精确子目录**可作为例外，不能指定已有原始recording、正式dataset根或覆盖既有文件；拒绝祖先重叠及symlink重定向。受管artifacts根写一份范围receipt，允许后续步骤恢复同一个根；不会扩大到兄弟目录。实际本轮没有向这些受保护目录写入。

## 七步命令

```bash
source /data/lizhe/miniconda3/etc/profile.d/conda.sh
conda activate Tactile
cd /data/lizhe/projects/Tactile
export PYTHONDONTWRITEBYTECODE=1

target=S14051+S14052+S12052
artifacts_dir="$PWD/3_Result/processed/dataset_builds/multimodal_NEW_artifacts"
dataset_dir="$PWD/3_Result/processed/dataset_builds/multimodal_NEW_dataset"
frames=(--frame-count 24 --stride 4)
frames=()
# 默认完整处理，若小批量测试验证，则reviewed区间改为 frames=(--frame-count 24 --stride 4)。

python -u Data_Process/run_pipeline.py "$target" inspect --artifacts-dir "$artifacts_dir"
python -u Data_Process/run_pipeline.py "$target" prepare --artifacts-dir "$artifacts_dir" --gpu-ids auto
python -u Data_Process/run_pipeline.py "$target" alignment --artifacts-dir "$artifacts_dir" "${frames[@]}"
python -u Data_Process/run_pipeline.py "$target" process --artifacts-dir "$artifacts_dir" "${frames[@]}" --gpu-ids auto
python -u Data_Process/run_pipeline.py "$target" validate --artifacts-dir "$artifacts_dir" "${frames[@]}"
python -u Data_Process/run_pipeline.py "$target" preflight --artifacts-dir "$artifacts_dir" --dataset-dir "$dataset_dir"
python -u Data_Process/run_pipeline.py "$target" publish --artifacts-dir "$artifacts_dir" --dataset-dir "$dataset_dir"
```

这是已实现并在四日期六session各24帧上真实执行的完整操作顺序；完整区间固定参数回归与此稀疏fresh运行分别记录。入口可用绝对路径从无关cwd执行，不需要旧树PYTHONPATH。`target`支持session、group、`+`与`all`，缺项不静默跳过。

prepare默认24预览帧、stride4；处理默认完整reviewed区间、stride1。prepare先完成raw拟合/四候选，再独立采8个时刻×四相机SAM评分。alignment不传`--choice`就使用自动默认；可显式`--choice 'DATE=candidate,DATE=candidate'`覆盖，绑定后不能换向。自动接受不标成人审。

`--modalities full`是默认，COMPLETE需要bvh/masks/removal/pressure_native/pressure_aligned，publish还要求validate完成。`--modalities rgb`明确请求视觉限定构建；压力失败不能自动降级。指定模式需在所有步骤一致。

自动GPU选择最多4卡，排除已有计算进程的GPU。明确`--gpu-ids N`前应自行检查设备空闲；不终止或抢占别人作业。

## 时间、状态与恢复

`visual_time`按reviewed start/end线性映射；`mocap_time = visual_time - reviewed_offset + bound_shift`，默认shift0.40。压力target为每相机`W0(camera)+visual_time`；四机保留各自零点，不能宣称同逻辑帧就是物理同时。`--fps`只控制QC视频播放速度。共享plan记录图像hash、实际图片墙钟、目标偏差、日期来源和unwrap策略。

左右压力值行和质量行分别最近邻选取，保留等距选左和fake缺口传播。保存边缘clamp值及历史flags，另有`out_of_span/source_usable/usable`，不能把这些样本宣称为有效监督。完整跨午夜clock必须共享同一unwrap；单机首图已在次日而metadata仍以前日为epoch的情况可能受限，程序不会自动猜测或排序压力行。

`alignment/process/validate --resume`只复用身份、代码/模型、采样和参数一致且产物重验通过的阶段。来源/质量/锚点/config/代码/采样改变必须新run。压力native与aligned均通过新attempt目录生成完整NPZ和receipt再原子提交；中断的attempt保留为审计，重试生成新attempt，不把目录存在当成功。

当prepare已经完整生成候选而GPU评分尚未开始，可执行同target的`prepare --resume`继续自动评分。它不重新拟合或覆盖候选；候选尚未完成、或已有部分评分结果时仍需新artifacts根，不能宣称任意prepare中断可恢复。

## 测试与复现实测

```bash
PYTHONDONTWRITEBYTECODE=1 TACTILE_INTEGRATION=1 python -m unittest discover -s Data_Process/tests/vision -v
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest Data_Process/tests/pressure Data_Process/tests/integration/test_lifecycle_safety.py Data_Process/tests/test_output_scopes.py Data_Process/tests/test_runtime.py -q -p no:cacheprovider
```

独立原生回归、offset控制、参考媒体组合和snapshot reader位于`tests/integration/`，其中reader不导入生产包。`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`避免系统ROS pytest插件缺依赖；只在Tactile中新增pytest9.1.1、pluggy1.7.0、iniconfig2.3.1。迁移范围见 [MIGRATION](docs/MIGRATION.zh-CN.md)；准确实跑命令、数值差异和源码起始审计缺口见验收报告。正常处理数据不需用到此节。

## 现有 Dataset 整理工具

`dataset_maintenance/` 是2026-11-21授权的独立维护模块，不改变上面的七步生产流程。`cleanup` 提供 prepare/freeze/apply/resume/rollback/status/verify；冻结计划、旧文件归档和恢复 journal 位于 Dataset 外构建根。只在现有明确授权的 `20261121_rgb_physical_cleanup_v1` 范围内使用，运行状态以该根的阶段回执和 `FINAL_VERIFICATION.json` 为准，不以代码存在判断发布成功。

新 `reader` 只接受 `tactile_recording_assets/v1`，枚举相机目录获取完整 RGB，按来源连接既有 bbox/mask/BVH23，并明确返回缺失标注。维护标记存在时默认拒绝读取。示例（已激活Tactile）：

```bash
PYTHONPATH=/data/lizhe/projects/Tactile python -m Data_Process.dataset_maintenance.reader /absolute/path/to/Dataset rgb/20260419/S1/rec20260419_162851_万山_S101_1
```

本模块的读取协议不兼容旧逻辑 snapshot，也不恢复 AnySole 训练协议。事务依赖Linux同文件系统renameat2、持久SQLite journal及协作式排他锁；禁止对媒体硬链接原位修改。
