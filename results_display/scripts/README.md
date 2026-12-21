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
