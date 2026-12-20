# RGB human segmentation

前置条件：先按根README从原始标定拟合并观看BVH/marker候选，使用统一入口显式选择并绑定新run。以下独立阶段示例的run必须已含有效alignment_selection.json；没有选择时在GPU启动前报错。时间偏移和空间参数从该选择读取。


保留 SAM3.1 视频 tracking、四相机任务分发、每 GPU 一个常驻 worker，以及
mask/index/overlay 输出。包名仍为 `human_segmentation`，根入口直接调用
`human_segmentation.cli.main`。旧 `2_Code_preprocess/` 原件保留。

删除单图模型、单帧分割分支、未调用 tracker 工厂和包内 CLI 中转文件；
`--imgsz`、`--iou` 已删除，因为它们不影响原视频 worker。其余实际生效的
prompt/conf、clip/init-search、面积/postprocess 与 GPU 参数保留。

在工作区根目录运行：

```bash
source /data/lizhe/miniconda3/etc/profile.d/conda.sh
conda activate Tactile
python RGB_Process/run_rgb_human_segmentation.py S13051 masks \
  --run-dir 3_Result/processed/preprocessing_runs/rgb_masks_example_v1 \
  --gpu-ids auto --max-gpus 4 --clip-frame-count 500
python RGB_Process/run_rgb_human_segmentation.py S13051 masks \
  --run-dir 3_Result/processed/preprocessing_runs/rgb_masks_example_v1 \
  --gpu-ids auto --max-gpus 4 --resume
python RGB_Process/run_rgb_human_segmentation.py S13051 validation \
  --run-dir 3_Result/processed/preprocessing_runs/rgb_masks_example_v1
```

`masks` 必须显式指定 `--run-dir`；已有 index 或选中 mask 时，未加 `--resume`
会拒绝覆盖。`--model-dir` 默认采用 `<project-root>/models/sam3.1`。
自动设备选择无可用 GPU 时退出；真实模型验证应等待 GPU 空闲。

最近时间戳匹配可能让多个 visual frame 指向同一 RGB。相同源图共用一张 PNG：首次选中该图时保存 mask，后续行复用它及其面积，避免覆盖 PNG 后使较早索引失效；各 visual frame 的时间键和外部 bbox/conf 修订仍独立保留。

恢复按 `(date,session,camera,visual_frame)` 合并 index。已有 PNG 对应的行
完整保留，包括 bbox/conf 原始字符串、status、mask_area 和额外修订字段；
未选中行也保留。已有 PNG 无匹配 bbox 索引、重复 key、源图或 mask 路径
变化时拒绝恢复，请使用新 run。缺失 PNG 可重新生成；已有成功行中的
bbox/conf 与修订字段保留，mask_area/status 则反映本次推理结果。

独立 CLI 的 `--resume` 在设备选择和 worker 启动前读取原
`segmentation_manifest.json.command_args`，逐项核对 clip 大小/init-search、
prompt、model-dir/checkpoint、conf、postprocess、面积上下限、stride、
visual-frame/frame-count 和 project-root。参数不同或原 manifest/任一必需参数
缺失时拒绝复用，须改用新 run；不通过默认值猜测缺失记录。stride 的默认值
与显式 `1` 等价；GPU/worker 调度、overlay 参数可单独调整。模型路径和
视觉范围参数按记录值比较，同一路径下文件内容变化仍需上层输入/资产校验。
已有输出但没有 index 也拒绝恢复；完全空的新输出目录可带 `--resume` 启动。

含缺失 PNG 的 clip 使用完整选中序列中的原边界重放 tracking，包括已有帧，
仅写缺失 PNG；主体选择从保存的 mask 恢复连续性，不把所有缺帧拼成新视频。
复现原 tracking 需保持原帧选择、clip 大小及模型/参数一致；不保证跨 GPU
运行数值完全一致，也不将人工修订 mask 与原始模型输出视为相同状态。

bbox 是 SAM 视频输出的归一化 `xyxy` 半开区间，不是 clean 后 mask 的
tight box。新行用浮点完整字符串精度，`bbox_source=sam31_video`；无检测时
为零框及 `no_detection`。恢复的历史行不伪造来源，已有 provenance 字段保留。
`segmentation_manifest.json` 的 `frame_records` 计整个合并 index，
`selected_frame_records` 计本次所选观察数。

validation 写 `dynamic/quad_mask_overlay.mp4` 和 `validation_manifest.json`：

```json
{"session":"S13051","date":"20260810","frame_count":2,"outputs":{"video":"/absolute/path/to/quad_mask_overlay.mp4"}}
```

`frame_count` 是视觉帧数，一帧包含四台相机。生成视频成功后才写 manifest。

CPU 行为验证不加载 SAM 或模型权重，使用临时合成图像和 fake tracker：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=RGB_Process \
  python -m unittest discover -s RGB_Process/tests -p 'test_human_segmentation*.py' -v
```

2026-10-25 已完成真实 SAM 单卡/双卡、两个 session 各8帧及缺失 PNG 恢复测试，32行已有 bbox/conf 原始字符串保持不变。证据见根 README。使用已有 `.pt` 权重；仅有 `.safetensors` 时兼容器仍会在权重旁生成 `.pt`，本轮未触发转换。
