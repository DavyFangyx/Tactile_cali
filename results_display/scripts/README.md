# 触觉可视化绘图脚本

绘图脚本与从 `tmp/` 移入的预览图、session 接触图（contact sheets）集中放在本目录。

## 目录

| 路径 | 内容 |
|---|---|
| `tactile_insole_view.py` | 鞋垫压力可视化脚本，支持自采、UnderPressure、MovePort、Step2Motion 四类布局与单位 |
| `d_test3_contact.py` | 入口包装脚本；默认委托给 `tactile_insole_view.py`，`--legacy-workspace` 走旧 Anysole 动捕/接触渲染 |
| `outputs/tactile_layouts.png` | 四数据集鞋垫布局预览图（`--preview-layouts` 产物） |
| `outputs/tactile_self_preview.gif` / `outputs/tactile_underpressure_preview.gif` | 自采 / UnderPressure 帧序列预览 GIF |
| `outputs/session_sheets_9/` | 每页 9 个会话的 3×3 接触图 PNG、`README.txt`、`sheet9_index*.csv` 与 manifest |

## 使用

在仓库根目录执行（依赖 `environment.yml` 中的 `matplotlib`、`Pillow`、`numpy`）：

```bash
conda activate tauch_cali
# 四数据集布局预览（默认输出 outputs/tactile_layouts.png）
python results_display/scripts/d_test3_contact.py --preview-layouts --show-indices

# 单帧预览
python results_display/scripts/d_test3_contact.py --dataset self --frame 5

# 生成 GIF（自采默认输出 outputs/tactile_self_preview.gif）
python results_display/scripts/d_test3_contact.py --dataset self --gif --max-frames 60 --stride 4

# 指定输出路径
python results_display/scripts/d_test3_contact.py --dataset moveport --gif \
  --out results_display/scripts/outputs/tactile_moveport_preview.gif
```

`outputs/session_sheets_9/` 的重新生成入口位于
`experiments/relative_quasi_static_reference_analysis/scripts/make_sheets_9per_page.py`，输出目录已指向本目录的 `outputs/session_sheets_9/`。


## 阶段一／二结果整理（当前128通道版本）

当前主入口为 `publish_per_timestep128_results.py`：读取 `per_timestep_128_v1/` 已算数据，重绘 `01_阶段一/`、`02_阶段二/` 并写入索引。文件名省略目录已有的阶段，使用用途在前的短名，如`母子恢复_动作_Linear.png`、`自采_动作读出.png`。UP=UnderPressure、MP=MovePort。主图保留标签读出、全部对象恢复及登记母子边恢复；F／CKA与PCA放补充。旧8维展示、两点示例、重复PNG已清理，不再次归档。

标签／身份图使用逐折 `Ũ=1−CE读出/CE先验`，下排为同折同支撑的母量差分；两个探针同排共用色标。发布时从正式逐折CE生成归一化明细和汇总，不用折均CE之比，也不改原始CE／nats表、恢复S或F。定义与零基线／缺项状态登记在图注和结果说明中。

```bash
python results_display/scripts/publish_per_timestep128_results.py
```

`present_stage12_results.py` 默认也转到上述新入口。`review_per_timestep128_results.py` 用于新版本冻结表示的分析复算，调用与覆盖范围见新版结果说明。

`full_bidirectional_recovery.py` 补齐全部对象两两方向、全部12组配对及子项、全部43折与已保存协议。主头为现有时间对齐Linear ridge；只读正式编码器和缓存，不重训编码器／标签探针、不另存高维特征或恢复头。运行`--sweep`后，依次`--summarize`、`--plot`，再运行上述发布脚本。`--self-test`核对时间／静态构型及掩码下与原校准头的数值等价性。

MLP补算使用`full_bidirectional_recovery.py --head mlp --sweep`，输出到独立方法目录，避免覆盖已完成Linear数值。`finish_mlp_recovery.py`等待43折结束，核对全部支持／基线后调用`plot_recovery_matrices.py`发布同一张图的Linear／MLP矩阵面板；不生成局部冒充全量的图，不重训编码器。矩阵行是来源A、列是目标B，S(A→B)的反向在转置位置；动作／身份协议保持分开。

`summarize_recovery_patterns.py` 保留用户新增的登记母子边图及总体分析，恢复图文件名明确含Linear；MLP母子量恢复图等待用户生成后纳入。PNG仅保存在两阶段的主图／补充目录，分析子目录保留数据表与说明。历史脚本 `complete_stage12_relations.py`、`bidirectional_recovery.py` 为旧整段8维代码，不写入当前结果目录。
