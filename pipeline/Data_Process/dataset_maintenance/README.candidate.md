# Tactile 正式数据集

本目录保存当前 method_1_offset 去 marker RGB 结果及既有模态资产。RGB 文件按真实采集来源一源一份；图片未重新编码或重新推理。旧处理结果仍按原逻辑目标时刻修复，统一名称不表示其像素已按实际拍摄时刻重算。

目录布局：

```text
rgb/<date>/<group>/<recording>/
  meta.json
  bbox.json
  <camera>/<camera>_<HHMMSS.mmm>.jpg
  human_masks/<camera>/<camera>_<HHMMSS.mmm>.png
mocap/<date>/<session>/physical_joints_3d_world.json
bvh/<date>/mocap_ori_bvh/<session>/
smpl/<date>/<session>/
pressure/<date>/<group>/<session>/pressure_48.npz
config/calibration/<date>.json
config/time_alignment/<date>/<session>.csv
config/foot_sensor_layout/
RGB_dataset_statistics.json
```

读取全部 RGB 必须枚举每个 recording 的相机 1—4 目录；bbox 或 BVH23 记录仅是已有标注子集，不能用作全量图片目录。相机编号不是物理帧号。采集时钟名称不含旧逻辑 frame 编号，同名必须结合日期和 recording 身份解释。唯一全局统计以实际文件集和现有标注为依据，不判断训练资格、模态交集或质量通过率。

`meta.json` 使用 `tactile_recording_assets/v1`，只保存录制身份、相机原始零点、同步和实际资源入口、格式说明；无 `frames` 图片索引。路径以本 Dataset 根解析，来源身份中的外部路径或同步 CSV 中的 Windows 采集路径仅为出处，不是运行依赖。旧 snapshot reader 不兼容此 schema。独立读取入口为项目的 `Data_Process.dataset_maintenance.reader`，支持明确传入 Dataset 根，从其它 cwd 或重定位后的 Dataset 读取。

`bbox.json` 使用 `tactile_bbox_annotations/v1`，`bbox_xyxy_normalized` 字典以 recording 相对 `camera/filename.jpg` 为键，值保留原有归一化 xyxy 坐标。没有框的图片没有对应条目。人体 mask 仅在 `human_masks/<camera>/<RGB stem>.png` 实际存在时提供，不补空白 mask。BVH23 JSON 保留既有 source_frame_key、真实时间、BVH 浮点帧和23关节数值，读取时将明确来源身份映射到本根内 RGB。

当前 RGB 共729059个来源；mask、bbox、物理时刻 BVH23 各覆盖75819个既有新增来源。没有为旧图生成新的监督。409个已有边界来源保留；未入库的14640个来源没有新增。原始 BVH 副本存在不代表对应所有 RGB 已有逐图标签。

每路相机 `clock.cameras` 保留采集原始首图的墙钟零点与日期展开，按该路零点计算真实相对时间，不能用 Dataset 首张图重新置零。例如 S1011 cam1 原零点16:28:51.677，首张发布图16:28:52.922仍为1.245秒。同步 CSV 的 start/end 为 reviewed 锚点，不是本次筛除图片的边界。`mocap_time = visual_time - offset + mocap_time_shift_s`；已有0.40秒补偿只应用一次，不再对已保存标签重复补偿。

BVH23 标签已在棋盘格 world 下，单位为项目棋盘格世界单位（棋盘格边长6.0单位），不重复进行空间变换。TRC 原始毫米的0.1尺度仅用于TRC到项目单位；native BVH使用R/t，不再次乘TRC尺度。原始23关节BVH与SMPL24导出BVH不同。当前SMPL声明米制、+Y up、world motion preserved，这不证明SMPL与棋盘world只差单位。本轮未修改标定、BVH、SMPL或压力数值，未进行新的几何或质量审核。

本目录当前使用 method1，不恢复 method2；未提供旧AnySole实验清单、split或40Hz训练协议。足布局CSV及其[原说明](config/foot_sensor_layout/README.md)原样暂留，F14未修正。构建证据、旧文件和回滚材料保存在 Dataset 外的 `3_Result/processed/dataset_builds/20261121_rgb_physical_cleanup_v1/`；不属于运行依赖。

读取示例（代码位置可与数据根分开）：

```bash
PYTHONPATH=/data/lizhe/projects/Tactile python -m Data_Process.dataset_maintenance.reader /absolute/path/to/4_Dataset rgb/20260419/S1/rec20260419_162851_万山_S101_1
```

运行Python前激活已有Tactile环境；所有数据路径仅在显式Dataset根下解析。
