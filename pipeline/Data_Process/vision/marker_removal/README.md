# Offset marker removal

前置条件：先按根README从原始标定拟合并观看BVH/marker候选，使用统一入口显式选择并绑定新run。以下独立阶段示例的run必须已含有效alignment_selection.json；没有选择时在GPU启动前报错。时间偏移和空间参数从该选择读取。


仅支持 `method_1_offset`。输入为 session TRC 的 53 个真实 skeleton markers、已验收的日期级空间/相机参数、reviewed 同步 CSV、原始 RGB 和 human masks。BVH 23-joint labels 是另一条标签链。

```bash
source /data/lizhe/miniconda3/etc/profile.d/conda.sh
conda activate Tactile
python RGB_Process/run_marker_removal.py S5051 remove \
  --run-dir 3_Result/processed/preprocessing_runs/<new_run> \
  --human-mask-source canonical --mocap-time-shift 0.40 \
  --gpu-ids 0,1,2,3 --max-gpus 4 --batch-size 8
python RGB_Process/run_marker_removal.py S5051 validation \
  --run-dir 3_Result/processed/preprocessing_runs/<new_run> \
  --human-mask-source canonical --mocap-time-shift 0.40
```

`--human-mask-source` 默认 `run`，只使用当前 run 的 `rgb_human_masks/`；写入必须显式传入 run-dir。`canonical` 显式选择 `3_Result/processed/rgb_human_masks/`。其它值为 mask 根目录，绝对路径或相对于 project-root，内部布局均为 `<session>/<camera_id>/<image_stem>.png`。缺文件、不可读、尺寸不符直接失败，绝不逐帧 fallback。

默认 project-root 是 `RGB_Process/` 的父目录。目标支持单 session、group、`+` 和 `all`；GPU worker 每设备一个并复用模型，ROI 按尺寸分组批处理。`--visual-frame/--frame-count/--stride` 的选择必须在 reviewed 闭区间内，TRC 超界也直接报错。validation 使用与 remove 相同的选择、shift 和 mask 来源，按精确源图 stem 读取产物。

新运行默认拒绝非空的既有输出目录。`--resume` 要求 `run_contract.json` 中模型/源码/同步/TRC 哈希、几何与参数一致。完成的 camera 通过 `camera_N/resume.json` 核对源 RGB/human-mask 路径及 SHA-256、修复 mask/RGB 的 SHA-256，再成对复用；无已提交 camera receipt 的中断任务成对重算。旧代码结果没有该契约，须另选新 run。不会默认删除旧产物。

mask 保留 `0/128/255`：128 是暗头肩先验，DeepFill 网络输入才按 `>0` 二值化，回贴仍读取原编码。投影半径 5px、亮域扩张 5px、25px 内最多一个最近 offset 连通域及 5px 扩张均保留，结果限制在 human mask。没有有效投影 marker 时允许带 `empty_repair_mask` 的原图输出；存在有效投影却为空则失败。

CPU 行为测试不加载 checkpoint：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=RGB_Process \
  python -m unittest discover -s RGB_Process/tests -p 'test_marker_removal*.py' -v
```

2026-10-25 已完成真实 DeepFillv2 单卡/双卡、两个 session 各8帧、shift=0.40/0.17及未提交 camera 的中断恢复测试。其他已提交 camera 的48个图像/掩码文件 hash 保持不变。证据见根 README；小批量链路通过不代表所有反光点均已清除。

终端仅保留camera job完成和session输出摘要、错误/必要warning；remove/validation不再逐帧打印，没有新建逐帧日志。
