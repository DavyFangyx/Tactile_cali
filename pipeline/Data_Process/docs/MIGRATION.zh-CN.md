# 迁移与删除清单

2026-10-27；复制迁移，旧`RGB_Process/`、`tactile_pipeline/`、`fixpipe/`没有替换、移动、加转发壳或删除。根目录不是Git worktree，未修改嵌入的`2_Code_preprocess/.git`。视觉逐文件69项映射在vision_unit/migration_manifest.json，另有9项压力算法/config记录；78项旧来源复核均未变。main初始source_inventory.json因扫描过滤错误为空，保留为审计事实；source_inventory_final.json记录当前161文件，不能追溯冒充任务开始时的全量冻结。详见source_preservation.json。

| 原位置 | 新归属/处理 |
|---|---|
| RGB_Process/run_pipeline.py | Data_Process/run_pipeline.py，保留七步，加入完整模态/冻结材料/恢复 |
| RGB_Process/preprocessing_common.py | common/sources.py、runtime.py、storage.py；去掉identity对旧4_Dataset的calibration hash副作用，增加pressure-only身份解析 |
| RGB_Process/mocap_camera_alignment/sync.py | common/timeline.py；vision原位置只作薄适配；新增公共采样计划 |
| RGB_Process/run_preprocessing.py | pipeline/runner.py，统一视觉与压力阶段状态 |
| RGB_Process/stage_validation.py | pipeline/validation.py；压力细节在pressure_stages.py |
| RGB_Process/publish_dataset.py | pipeline/publish.py，唯一完整模态发布计划/复制/hash核验 |
| 无原同级模块 | pipeline/prepare.py冻结pressure输入；pressure_stages.py原子阶段和计划/来源验证 |
| RGB_Process/calibration/** | vision/calibration/**，算法保留、导入/root/输出scope适配 |
| RGB_Process/mocap_camera_alignment/** | vision/mocap_camera_alignment/**，BVH23/TRC53职责不变 |
| RGB_Process/human_segmentation/** | vision/human_segmentation/**，SAM算法/参数不变，worker继承明确输出scope |
| RGB_Process/marker_removal/** | vision/marker_removal/**，仅method_1_offset、DeepFillv2，worker及新来源hash适配 |
| RGB_Process/alignment_{review,dates,auto}.py | vision同名文件，raw拟合、多视图相机点序、四候选和自动默认保留 |
| RGB_Process/run_{alignment_review,mocap_camera_alignment,marker_camera_alignment,rgb_human_segmentation,marker_removal}.py | 不复制冗余顶层转发；算法模块支持内部`python -m Data_Process.vision.…`及直接脚本 |
| tactile_pipeline/rebuild.py | pressure/processing.py，拆成session/side API，去固定890白名单和默认重复CSV输出 |
| tactile_pipeline/{fault_cell,quality_rules,noise_model,baseline_core,detector}.py | pressure同名，5文件byte-identical；detector仅保留可选诊断API，不接入自动修正 |
| tactile_pipeline/configs/*.json | pressure/configs同名，4文件byte-identical |
| tactile_pipeline/align.py | pressure/align.py，原数学映射保留，新增显式targets、独立值/质量行索引及usable |
| tactile_pipeline/quality_rows.py | pressure/quality_rows.py，显式质量根；不新增质量生成器 |
| tactile_pipeline/pressure_io.py | 不复制旧`root/data/dataset`读取层；processing/align显式native路径取代，避免另一套发现/发布体系 |
| tactile_pipeline/inputs、data/quality_rows | 不塞入代码树；prepare小范围复制所需证据至artifacts，原数据只读 |
| fixpipe/data_offset_fixpipe、offset_data、外部facts链 | 不进入新生产；仅独立S5091控制读取必要参考结果 |
| 原RGB tests | tests/vision，全量迁移并适配新入口/导入；追加压力、恢复、路径和独立验收tests |

新树保留`denoised48==impulse_only48`兼容字段，但计算一次；native详细数组/改变记录只放artifacts，dataset默认只发布aligned。压力原始行不排序/删除/去重；baseline仍从fault-repaired输入拟合并从impulse-only扣除。没有新增平滑、物理单位转换、新锚点估计或quality规则。

从新树删除/未迁入的是重复入口、旧全库CLI编排、默认processed CSV副本、offset/lag修正链、SMPL/网格/训练评价探针。没有删除任何旧文件或旧数据。共享层不导入vision/pressure算法；算法间不通过另一模态的读取副作用发现身份。

工程迁移、890脚压力等价性、四日期六session各24帧fresh-raw真实GPU七步及两个snapshot独立搬迁读取已通过。固定B288观测及固定A完整4156观测逐像素exact，标签/投影/时间与压力回归均通过。真实GPU证据与早期组合fixture分别保存，详主验收报告。
