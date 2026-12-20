# fixpipe 交付（2026-10-24 第二轮：offset 修正管线 + pressure fixpipe 审计全档）

## 内容

| 目录/文件 | 说明 |
| --- | --- |
| `data_offset_fixpipe/` | 视觉↔动捕逐 session 时钟修正表生成工具：`build_offset_table.py`（fleet 终表 + shared facts + splits → offset_correction.csv，内置一致性断言）、`corrected_time.py`（只读应用工具，自带自检）、`README.md`（口径全解） |
| `data_pressure_fixpipe/` | 触觉管线审计全档：audit_20261019 / audit_20261020_v3 探针与报告、传感器协议、降噪重训部署记录 |
| `offset_data/` | 当前对齐数据（冻结）：`offset_correction.csv`（140 行修正表）+ `lag_fleet.csv` / `lag_fleet_final.json`（S1 全库扫描终表，血缘上游） |
| `../tactile_pipeline/data/dataset/` | 当前压力清洗产物（890 npz，v3.1 烤入行级质量包版）——参考数据，`rebuild.py --verify-reference` 可直接对比 |

## 路径注意

脚本访问路径仍指向 `/data/fangyuxuan/projects/gait` 的中间量：

- `build_offset_table.py`：读 shared facts（`--facts-root`）、splits、对齐扫描终表（`z_note/归档/对齐扫描归档/s1_scratch/lag_fleet.csv`）；
- `corrected_time.py`：只读 shared facts。

运行时需改指或由我方提供中间量。全库扫描链（s30–s80，产出 lag_fleet）在
`z_note/归档/对齐扫描归档/`，需要时可另行交付。

## 两件事

1. 将文件整理到正确的位置：原始数据与 `AnysoleWorkspace/hf-raw` 对齐。
2. 接入管线，可以造血：接入对应的生成脚本，可以使用原材料生成——这就是过程。
