# UnderPressure：第一阶段算子使用的传感器布局

根据用户提供的鞋垫图确认编号、前后方向和左右关系，使用仓库已有的多边形计算格中心，不从截图估计坐标。这里只构建布局元数据，未修改或实现成分算子。

## 交付文件

| 文件 | 内容 |
|---|---|
| `layout.json` | 完整布局：坐标、多边形、区域、镜像、尺码面积、邻接、来源、近似与空缺字段 |
| `layout_arrays.npz` | 可直接加载的数值数组；无需 torch，无 pickle 对象 |
| `cells.csv` | 左右脚共32行；格编号、坐标、两种尺码面积与邻居 |
| `layout_preview.png` / `.svg` | 根据交付坐标与多边形绘制的编号核对图 |
| `reference_figure.png` | 用户提供的原图，保持原样 |
| `build_layout.py` | 重建脚本，含数据对应及几何一致性验证 |

## 编号与坐标

- `foot_order = [left, right]`，每脚保留完整16通道。
- 图片编号 `cell_id=1..16`，数组索引 `cell_index=cell_id-1`。
- 坐标数组 `coords[2,1,16,2]`，最后一维为 `(AP, ML)`，与当前成分框架预期的形状一致。
- `AP=0` 为脚跟，`AP=1` 为脚尖。
- 此处 `ML` 是图面中单只鞋垫从左向右增长的归一化横坐标；**不是两脚都以正方向表示内侧**。右脚坐标由左脚镜像：`(AP, ML)_R=(AP,1-ML)_L`。这与图片中两脚横轴箭头的解剖方向不是同一个符号约定；若需要按图中向内箭头同向的横坐标，可取左脚 `ML`、右脚 `1-ML`。
- 镜像保持同编号对应：左脚格1对应右脚格1。**不反转16通道顺序。**

使用官方鞋垫轮廓的同一包围盒归一化所有多边形；单格中心取多边形的面积质心，避免顶点数量不均导致的均值偏移。原始模板的 y 向脚跟增大，因此 `AP=1-(y-y_min)/(y_max-y_min)`；左脚横坐标为 `(x-x_min)/(x_max-x_min)`，右脚取其补数。坐标只表示相对鞋垫位置，不声明 mm 等绝对单位。

## 区域

| 名称 | 图片编号（1起始） | 数组索引（0起始） | 依据 |
|---|---|---|---|
| `heel` | 1–4 | 0–3 | 官方 `BACK_CELLS`，与图片蓝色区一致 |
| `midfoot` | 5–8 | 4–7 | 图中灰色区及前后分组的剩余部分 |
| `forefoot` | 9–16 | 8–15 | 官方 `FRONT_CELLS`，与图片红色区一致；含趾部，不仅指趾尖 |

## 尺码与面积

4号、6号鞋垫共用这套**归一化布局模板**，即研究近似；不声称两种真实鞋垫完全相同或存在精确的统一缩放。邻接拓扑也共用。

单格面积无需按图估计：官方 `third_party/UnderPressure/data.py:Forces.CELL_AREAS` 已提供两种尺码各16个面积，单位 cm²。本目录完整保留它们，并与 `processed_v1` 的218条有效序列逐一核对通过。实际使用时优先读取对应原始处理序列中的 `cell_areas` 和 `insole_size`，也可查本目录表。

`layout.json.subject_insole_sizes` 保存本地10名受试者的尺码对应。若从仅有 `domain/session/y` 的分类窗口缓存取数据，可通过 `domain` 查询尺码，不要给所有样本固定同一种尺码面积。

## 邻接：明确的几何近似

官方未提供邻接表。本目录采用：**两个单元多边形边界的最短距离，不超过模板鞋垫纵向长度的2%，则视为邻居**。距离在原始模板上计算，再除以纵向长度；不会因横纵轴分别归一化改变该距离规则。

默认得到31条无向边，邻接矩阵对称、无自环、全图连通。这是研究中的几何邻近约定，不是设备接线关系，也不声称多边形必须精确共边。完整距离矩阵和阈值均已保存，后续可自行修改；修改邻接不影响坐标、编号及面积。

## 算子实现时的读取方式

```python
import json
import numpy as np

meta = json.load(open("config/underpressure/layout.json"))
with np.load("config/underpressure/layout_arrays.npz", allow_pickle=False) as z:
    coords = z["coords"]                         # [2,1,16,2], (AP, ML)
    size = meta["subject_insole_sizes"]["S1"]    # 实际按样本的 subject/domain 查询
    cell_area = z[f"cell_area_cm2_size{size}"]   # [2,1,16], cm²
    adjacency = z["adjacency"]                   # [16,16], bool，两脚共用
    region_id = z["region_id"]                   # [16], 0=heel,1=midfoot,2=forefoot
```

当前 `DomainBed/domainbed/configs/tactile_components.json` 及 `_underpressure_coords()` 仍使用旧4×4占位坐标，本次没有自动接入或改动它们。后续应让算子读取上述新坐标。当前面积加载代码只支持标量，不能把16格面积表直接当标量填入旧 `cell_area`；接入时应保留单格维度及每条样本的尺码选择。

## 保留为空的规格

- 多边形模板原本对应的真实鞋垫尺码。
- 4号、6号鞋垫各自的真实毫米坐标。
- 两个尺码之间的精确几何变换。

这些项在 `layout.json.missing` 中为 `null`；不阻塞归一化模板上的算子。

## 重建与验证

在项目根执行，使用现有环境，不安装新依赖：

```bash
experiments/posture_benchmark/.venv/bin/python config/underpressure/build_layout.py
python config/underpressure/build_layout.py --render-only
```

第一个命令需要 torch/numpy，生成 JSON/CSV/NPZ 并执行检查；第二个需要 numpy/matplotlib，从 JSON 生成核对图。阈值可用 `--adjacency-gap-fraction` 显式调整。

已验证：16格编号与通道顺序、坐标范围、左右镜像、三个区域完整且不重叠、图中的前后方向及右脚格9至13横向顺序、邻接矩阵、218条序列的官方面积与尺码对应。未修改压力记录、训练配置或算子逻辑。
