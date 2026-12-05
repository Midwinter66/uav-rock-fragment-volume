# 888 个实例单尺度—正式多尺度 cascade 配置验证报告

## 实验范围

三幅空间不重叠但同属一个矿区 DOM 的 960×960 子区，标注实例数分别为 284、297 和 307，共 888 个。模型、GSD、网络输入、tile overlap、NMS、max_det 和固定置信度均记录在 `manifest/experiment_manifest.json`。多尺度融合按全景运行 `fusion_manifest.json` 重放：同尺度 conditional-union、global-or-containment-edge 匹配、跨尺度 cascade 去重和边界补全。

## 固定操作点结果

| 方法 | 候选数 | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-scale YOLO11-seg | 1459 | 853 | 606 | 35 | 0.585 | 0.961 | 0.727 |
| Formal multi-scale + cascade | 3978 | 860 | 3118 | 28 | 0.216 | 0.968 | 0.353 |

多尺度 Recall 提高 0.008，但 FP 增加 2512，Precision 下降 0.368，F1 下降 0.373。因此当前证据支持“多尺度增加候选覆盖并略微减少漏检”，不支持“多尺度整体提高实例分割性能”。

## FED 分层

正式 FED 表见 `metrics/fed_group_metrics_formal_operating.csv`。0.15–0.25 m 组 Recall 从 0.922 变为 0.953；0.25–0.50 m 组从 0.983 变为 0.975；≥0.50 m 组从 0.991 变为 0.977。小于 0.15 m 的组仅有 9 个实例，应避免过度解释。

## 融合过程

操作点多尺度原始候选共 10,084 个，同尺度融合后共 7,199 个，跨尺度 cascade 后为 3,978 个；逐图和逐尺度数量见 `metrics/fusion_statistics_formal.csv`。候选数量减少不能单独证明融合正确，必须与 TP、FP、Recall 和 F1 联合解释。

## 未完成项与边界

完整低置信度排序 AP 未完成：正式融合缓存每幅约 5,126–6,970 个候选，按 480×480 掩膜矩阵计算的成本过高，本轮已停止。不得使用探索性默认配置 AP 代替正式 AP，也不得把固定操作点的 AP 曲线末端值写成 COCO AP。该实验仅验证二维候选和融合，不验证 3D 门控、2.5D 体积或跨矿区泛化。
