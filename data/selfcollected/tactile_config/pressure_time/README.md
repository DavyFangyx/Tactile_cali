# Pressure Time-Basis Index (`config/pressure_time`)

本目录为 `pressure/<date>/<group>/<session>/pressure_48.npz`（`119` 场 `40 Hz` 对齐版足底压力）提供自包含的时间基准索引与相机锚点配置。与 `105` 场独立双脚原生异步压力（`pressure/native/<date>/<group>/<session>/{left,right}.npz`）严格互斥，两类子集交集为 `0`，合并覆盖正式库全部 `224` 场三模态数据；后者在各自 `.npz` 内直接保存 `wall_time_day_s` 与 `native_receive_time_s`，不使用本索引。

## 文件与 Schema 说明

- `pressure_time_index.json`：覆盖全部 `119` 个 `pressure/<date>/<group>/<session>/pressure_48.npz` 的时间基索引。
  - **顶层字段（5 个）**：
    - `schema_version`：`"tactile.pressure_time_index.v1"`
    - `target_time_domain`：`"date_seconds_of_day"`
    - `reconstruction_formula`：`"target_wall_time_s[i] = first_frame_wall_s + frame_id[i] / fps"`
    - `clock_anchor_camera`：`3`（全局 MOCAP 时间同步锚点相机）
    - `sessions`：按 `session_id` 索引的字典，每场仅包含以下 `7` 个字段：
      - `pressure_relpath`：相对于数据集根目录的 `pressure_48.npz` 路径
      - `time_basis_status`：`"resolved"`（当前 `119` 场正式入库网格场次均为 `"resolved"`）
      - `trustworthy`：`bool`（当前 `119` 场均为 `true`）
      - `selected_camera`：`"cam1"`..`"cam4"`
      - `fps`：`40.0`
      - `first_frame_wall_s`：`frame_id = 0` 对应的当日本地墙钟秒数
      - `source_span`：`{"left": [head, tail], "right": [head, tail]}`。表示**左右各脚首尾应剔除的行数**，使用时**须结合 `pressure_48.npz` 中的 `fake` 标记**（排除首尾剔除区间内的行以及 `fake != 0` 的行，同时可结合 `valid` 过滤）
- 各 `pressure_48.npz` 保留 `frame_id, left48, right48, valid, fake, unit, value_min, value_max, source_time_column, alignment_method` 共 `10` 个字段，不含墙钟或相机字段。

## 时间重建公式、时基差异与时钟域说明

对于全部 `119` 场 `40 Hz` 对齐版 session（`time_basis_status == "resolved"` 且 `trustworthy == true`）：

```python
target_wall_time_s[i] = first_frame_wall_s + frame_id[i] / fps
```

- 网格参数：`fps = 40.0`、`frame_id = 0..num_rows-1`。
- **两种压力的时基差异**：
  - `40 Hz` 对齐版（`119` 场）已将左右脚合并重采样至统一的 `40 Hz` 等间隔时间网格，`.npz` 内无时间列，必须借助本索引的 `first_frame_wall_s` 与 `fps` 重建 `date_seconds_of_day` 墙钟。
  - 独立双脚原生异步版（`105` 场 `pressure/native/.../{left,right}.npz`）不经重采样与网格对齐，左右脚各自保留独立的异步采样流（平均约 `30 Hz` 且间隔非均匀），在各自 `.npz` 内直接保存 `wall_time_day_s`（当日本地墙钟秒数）与 `native_receive_time_s`（异步接收相对秒），不使用本索引。
  - 两类压力均**不**提供与 RGB 四路相机或 `120 Hz` SMPL 的逐帧同步保证；跨模态对齐须显式基于时间戳换算并结合各自有效性标记过滤。
- **与 RGB 墙钟同域，与 `time_alignment` CSV 非直接同域**：
  - `target_wall_time_s`、`first_frame_wall_s`（`target_time_domain = "date_seconds_of_day"`）与 `rgb/<date>/<group>/<recording>/<camera>/<camera>_<HHMMSS.mmm>.jpg` 文件名均表示**采集当日的本地墙钟秒数**（自采集当日本地午夜起算，未声明 UTC 偏移）。
  - `config/time_alignment/<date>/<session>.csv` 中的 `视觉时间(s)` 与 `动捕时间(s)` 均为**相对秒**，**并非**直接与 `date_seconds_of_day` 同域，不能不经零点换算直接混用：
    - `视觉时间(s)` 以 `config/recording_clocks/recordings.json` 中对应 session 各路相机自身的首图原始墙钟零点 `origin_ms[camera]` 为 `0` 点起算：`visual_time_s = rgb_wall_time_s - origin_ms[camera] / 1000.0`（跨日时按一日取模展开）。
    - `动捕时间(s)` 为动捕录制起算的相对秒，通过 `config/time_alignment/<date>/<session>.csv` 中的 `偏移量(s)` 与 `视觉时间(s)` 换算，并保留既有单次 `0.40` 秒补偿：`mocap_time = visual_time - offset + 0.40`（`0.40` 秒补偿只应用一次，不得对已补偿的时间或标签重复叠加）。
- **区分各相机原始零点与压力 grid 起点**：
  - **各相机原始零点**：`config/recording_clocks/recordings.json` 中各 session 的 `origin_ms["1".."4"]` 记录各相机原始首图的当日本地毫秒时刻（各路相机之间及与压力起点均可能不同，不能用正式库首张发布图重新置零）。
  - **压力 grid 起点**：`pressure_time_index.json` 中的 `first_frame_wall_s` 是 `40 Hz` 压力网格 `frame_id = 0` 的当日本地墙钟秒数，按该场 `selected_camera` 锚定；它**不是** `recordings.json` 中对应相机或 `cam3` 的 `origin_ms / 1000.0`。
- **`selected_camera` 分布**：全部 `119` 场正式入库 `40 Hz` 网格场次中，压力网格所锚定的相机视角分布为 `cam1: 21`, `cam2: 12`, `cam3: 78`, `cam4: 8`，区别于顶层全局 MOCAP 时间同步锚点 `clock_anchor_camera = 3`。

## Session 级判据与局部 `fake` 过滤说明（119 场）

- 当前 `pressure_time_index.json` 仅保留同时满足正式三模态入库条件且 `time_basis_status == "resolved"`、`trustworthy == true` 的 **`119`** 场 `40 Hz` 对齐版场次；时基不可信或未解析的场次均已不在正式库中。
- **局部 `fake` 不单独剔除**：对于存在局部 `fake` 行的场次，只要在 `source_span` 首尾裁剪区间之外仍保留有效的非 `fake` 脚底采样（`valid != 0` 且 `fake == 0`），即按 session 级判据予以保留。因此使用 `pressure_48.npz` 时必须同时排除 `source_span` 首尾区间与 `fake != 0` 的行，并结合 `valid` 检查，不能假定网格内每一行均有效或与其它模态逐帧同步。
