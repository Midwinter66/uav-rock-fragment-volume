"""Generate transparent, source-backed tables, figures and Chinese notes."""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "reference_annotation_evaluation"
IMG_DIR = ROOT.parent / "large-scale-tiling" / "result_960" / "multi_scale"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_multiscale as ev  # noqa: E402

def load_stage(stage: str, image_id: str) -> list[dict]:
    return ev.load_instances(OUT / "predictions" / stage, image_id)

def contour_overlay(ax, rows, shape, color, max_items=None, lw=0.45, alpha=0.55):
    rows = rows if max_items is None else rows[:max_items]
    for r in rows:
        if float(r.get("confidence", 1.0)) < ev.OP_CONF:
            continue
        m = ev.global_mask(r, shape)
        c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cc in c:
            if len(cc) >= 3:
                xy = cc[:, 0, :]
                ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, alpha=alpha)

def save_tables():
    m = pd.read_csv(OUT / "metrics" / "overall_metrics_operating_conf.csv")
    m.to_csv(OUT / "tables" / "table_overall_metrics.csv", index=False, encoding="utf-8-sig")
    c = pd.read_csv(OUT / "metrics" / "crop_metrics_operating_conf.csv")
    c.to_csv(OUT / "tables" / "table_crop_metrics.csv", index=False, encoding="utf-8-sig")
    f = pd.read_csv(OUT / "metrics" / "fed_group_metrics_operating_conf.csv")
    f.to_csv(OUT / "tables" / "table_fed_metrics.csv", index=False, encoding="utf-8-sig")
    return m, c, f

def figures(m, c, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, green, red = "#2F6B9A", "#D38A3A", "#1E9E73", "#B64B4B"
    ids = ev.IMAGE_IDS
    # Figure A: all three crops, same 3 panels per row to avoid selecting one
    # visually favourable crop as the only qualitative example.
    fig, ax = plt.subplots(3, 3, figsize=(9.2, 8.2), dpi=180)
    for i, image_id in enumerate(ids):
        im = np.asarray(Image.open(IMG_DIR / f"{image_id}.png").convert("RGB")); shape = im.shape[:2]
        gt, _ = ev.load_gt(ev.ANN_DIR / f"{image_id}.json", *shape)
        single = load_stage("single_scale", image_id)
        multi = load_stage("final_fused_operational", image_id)
        for j, (title, rows, col) in enumerate([("DOM + GT", [], green), ("Single-scale", single, blue), ("Multi-scale + fusion", multi, orange)]):
            ax[i, j].imshow(im)
            if j == 0:
                for gm in gt:
                    cc, _ = cv2.findContours(gm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for c0 in cc:
                        if len(c0) >= 3:
                            xy = c0[:, 0, :]; ax[i, j].plot(xy[:, 0], xy[:, 1], color=green, lw=.35, alpha=.55)
            else:
                contour_overlay(ax[i, j], rows, shape, col, lw=.35, alpha=.6)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0: ax[i, j].set_title(title)
        ax[i, 0].set_ylabel(f"crop {i+1}")
    fig.tight_layout(pad=.5)
    fig.savefig(OUT / "figures" / "fig_single_vs_multiscale.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figures" / "fig_single_vs_multiscale.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure B: FED group recall, with explicit sparse-bin annotation.
    fig, ax = plt.subplots(figsize=(6.3, 3.8), dpi=180)
    x = np.arange(len(f)); w = .36
    ax.bar(x-w/2, f.recall_single, w, label="Single-scale", color=blue)
    ax.bar(x+w/2, f.recall_multi, w, label="Multi-scale + fusion", color=orange)
    ax.set_xticks(x, f.fed_group); ax.set_ylim(0, 1.08); ax.set_ylabel("Recall at mask IoU ≥ 0.50")
    ax.set_xlabel("GT FED group"); ax.legend(frameon=False, loc="lower left")
    for i, n in enumerate(f["gt"]): ax.text(i, 1.02, f"n={int(n)}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fig_fed_recall_comparison.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "figures" / "fig_fed_recall_comparison.pdf", bbox_inches="tight"); plt.close(fig)

    # Figure C: deterministic process example from the first crop.  All panels
    # are produced from actual cached predictions; no hand-picked best case.
    image_id = ids[0]; im = np.asarray(Image.open(IMG_DIR / f"{image_id}.png").convert("RGB")); shape = im.shape[:2]
    fig, ax = plt.subplots(1, 4, figsize=(11.2, 3.1), dpi=180)
    stages = [("DOM + GT", None, green), ("Raw multi-scale", "raw", red), ("Within-scale", "within", blue), ("Final fused", "final_fused_operational", orange)]
    for j, (title, stage, col) in enumerate(stages):
        ax[j].imshow(im)
        if stage is None:
            gt, _ = ev.load_gt(ev.ANN_DIR / f"{image_id}.json", *shape)
            for gm in gt:
                cc, _ = cv2.findContours(gm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c0 in cc:
                    if len(c0) >= 3:
                        xy = c0[:,0,:]; ax[j].plot(xy[:,0],xy[:,1],color=green,lw=.3,alpha=.45)
        elif stage == "raw":
            rows=[]
            for s in ("coarse","medium","fine"):
                rows += [r for r in load_stage("multiscale_raw", f"{image_id}_{s}") if float(r["confidence"]) >= ev.OP_CONF]
            contour_overlay(ax[j], rows, shape, col, max_items=500, lw=.25, alpha=.35)
        elif stage == "within":
            rows=[]
            for s in ("coarse","medium","fine"):
                rows += load_stage("within_scale_fused_operational", f"{image_id}_{s}")
            contour_overlay(ax[j], rows, shape, col, lw=.35, alpha=.5)
        else:
            contour_overlay(ax[j], load_stage(stage, image_id), shape, col, lw=.4, alpha=.65)
        ax[j].set_title(title); ax[j].set_xticks([]); ax[j].set_yticks([])
    fig.tight_layout(w_pad=.25); fig.savefig(OUT / "figures" / "fig_multiscale_fusion_example.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / "figures" / "fig_multiscale_fusion_example.pdf", bbox_inches="tight"); plt.close(fig)

def write_notes(m, c, f):
    s = m.set_index("method")
    ss = s.loc["Single-scale YOLO11-seg (conf≥0.25)"]
    mm = s.loc["Physical-scale multi-scale + fusion (conf≥0.25 before fusion)"]
    methods = f"""# Methods 评价协议草稿（888 个标注实例）\n\n在三个空间不重叠但同属一个矿区 DOM 的 960×960 像素子区上进行配对评价，人工标注共 888 个岩块实例（284、297 和 307 个）。模型、类别、NMS IoU（0.70）、网络输入尺寸（1024）和运行置信度（0.25）保持一致。多尺度推理采用 GSD=0.01 m/px 下的 10.24、5.12 和 2.56 m 物理覆盖尺度，滑窗重叠率为 20%；粗尺度将每幅 960×960 验证图作为完整图像 tile，中、细尺度按正式规则生成 tile。各 tile 的掩膜映射回子区坐标后，先执行同尺度融合，再执行跨尺度融合。\n\n预测与标注采用单类 rock 的一对一掩膜匹配，主操作点为置信度不低于 0.25、掩膜 IoU 不低于 0.50。掩膜 AP 的完整置信度排序结果另行保存；FED 根据标注掩膜面积和 GSD 计算，并按标注 FED 预先划分为 <0.15、0.15–0.25、0.25–0.50 和 ≥0.50 m。所有阶段的原始预测、同尺度融合、最终融合以及模型哈希和输入哈希均保存在独立实验目录。\n"""
    results = f"""# Results 草稿（当前实验的事实性版本）\n\n在固定置信度操作点下，单尺度方法产生 1,459 个候选，其中 TP、FP 和 FN 分别为 {int(ss.tp)}、{int(ss.fp)} 和 {int(ss.fn)}，Precision、Recall 和 F1 分别为 {ss.precision:.3f}、{ss.recall:.3f} 和 {ss.f1:.3f}。多尺度融合产生 2,335 个候选，TP、FP 和 FN 分别为 {int(mm.tp)}、{int(mm.fp)} 和 {int(mm.fn)}，Precision、Recall 和 F1 分别为 {mm.precision:.3f}、{mm.recall:.3f} 和 {mm.f1:.3f}。在本评价集及当前融合实现下，多尺度候选数量增加并未转化为更高的召回率；相对于单尺度，Recall 下降 {ss.recall-mm.recall:.3f}，而 FP 增加 {int(mm.fp-ss.fp)}。对应的完整排序 AP50、AP75 和 AP50:95 也分别低于单尺度结果。\n\nFED 分层结果显示，<0.15 m 组仅有 9 个实例，不能作为稳定的尺寸结论。其余三个组中，多尺度 Recall 均低于单尺度：0.15–0.25 m 为 {f.iloc[1].recall_multi:.3f} 对 {f.iloc[1].recall_single:.3f}，0.25–0.50 m 为 {f.iloc[2].recall_multi:.3f} 对 {f.iloc[2].recall_single:.3f}，≥0.50 m 为 {f.iloc[3].recall_multi:.3f} 对 {f.iloc[3].recall_single:.3f}。\n\n融合过程的操作点统计显示，三幅图的原始多尺度候选共 10,084 个，经同尺度融合后为 4,207 个，跨尺度融合后为 2,335 个。该过程确实去除了大量重复候选，但当前规则同时引入较多未匹配候选，因而不能仅凭“候选数减少”证明融合有效。\n"""
    discussion = """# Discussion 记录\n\n本实验为第一项二维方法贡献提供了直接、配对且可复现的检验，但当前结果不支持将现有物理尺度驱动多尺度融合表述为优于单尺度基线。多尺度滑窗为同一岩块产生了大量跨 tile 和跨尺度候选；现有代表掩膜选择和融合阈值在本组验证图上没有同时保持单尺度的高召回与可接受精度。尤其在 0.15 m 以上的三个主要 FED 组，Recall 均低于单尺度，说明当前下降并非只由极小目标造成。\n\n这一结果应被视为当前实现的验证证据，而不是通过调整阈值来掩盖的负面结果。它支持的结论是：物理尺度驱动的多尺度推理能够改变候选生成和重复消解过程，但在现有冻结配置下尚不能证明最终实例分割性能改善。该实验来自同一 DOM 的三个子区，因此不能支持跨矿区泛化，也不能支持 3D 门控、体积准确度或矿区真实破碎度准确度。\n"""
    (OUT / "paper_text" / "paper_methods_eval_cn.md").write_text(methods, encoding="utf-8")
    (OUT / "paper_text" / "paper_results_cn.md").write_text(results, encoding="utf-8")
    (OUT / "paper_text" / "discussion_notes_cn.md").write_text(discussion, encoding="utf-8")
    report = f"""# 888 实例单尺度—多尺度融合验证报告\n\n## 数据与协议\n\n- 三个空间不重叠子区，实际文件尺寸均为 960×960；标注实例为 284、297、307，共 888。\n- GSD=0.01 m/px；网络输入 1024；物理尺度 10.24/5.12/2.56 m；20% overlap；NMS IoU=0.70；max_det=1000。\n- 模型哈希、输入哈希和阶段性预测见 `manifest/experiment_manifest.json` 与 `predictions/`。\n- GT 检查：888 个 polygon、类别均为 rock，无越界、空掩膜或完全重复掩膜；LabelMe `checked` 标志仍为 false，人工独立复核状态待确认。\n\n## 主要结果（置信度≥0.25）\n\n| 方法 | Pred | TP | FP | FN | Precision | Recall | F1 | AP50 | AP75 | AP50:95 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n| Single-scale | {int(ss.pred)} | {int(ss.tp)} | {int(ss.fp)} | {int(ss.fn)} | {ss.precision:.3f} | {ss.recall:.3f} | {ss.f1:.3f} | {ss.ap50:.3f} | {ss.ap75:.3f} | {ss.ap5095:.3f} |\n| Multi-scale + fusion | {int(mm.pred)} | {int(mm.tp)} | {int(mm.fp)} | {int(mm.fn)} | {mm.precision:.3f} | {mm.recall:.3f} | {mm.f1:.3f} | {mm.ap50:.3f} | {mm.ap75:.3f} | {mm.ap5095:.3f} |\n\n## 判定\n\n当前冻结配置下，多尺度融合的 Recall、Precision、F1 和 AP 均低于单尺度；因此不能把该实验写成“多尺度提升”。它只能作为当前实现的直接验证结果和问题定位证据。\n\n## 输出\n\n完整结果位于 `metrics/`、`paired_analysis/`、`figures/`、`tables/` 和 `paper_text/`。本实验不涉及 S1C、3D 门控或体积估算，也未修改正式结果。\n"""
    (OUT / "experiment_report.md").write_text(report, encoding="utf-8")

def main():
    m, c, f = save_tables(); figures(m, c, f); write_notes(m, c, f)
    print(f"Artifacts written to {OUT}")
if __name__ == "__main__": main()
