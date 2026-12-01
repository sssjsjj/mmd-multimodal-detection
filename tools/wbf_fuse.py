# -*- coding: utf-8 -*-
"""加权框融合（WBF）：比 NMS 更适合多模型集成。

为什么需要：fuse_dirs / fuse_sweep 用的是类内 NMS —— 每个簇只保留 conf 最高的那个框，
其余全丢掉。多模型集成时这不是最优：三个模型都看到的目标，NMS 只留下一个模型的估计，
另外两个的定位信息白扔；而只有一个模型看到的目标，又因为 conf 低容易被别的错框压掉。

WBF 的做法是：先把 IoU 高的框聚成一簇，然后按 conf 加权平均坐标，把「多个模型都说有」
变成 conf 奖励（conf = 平均conf × min(簇内框数, 模型数) / 模型数）。实测在 COCO 上比 NMS
融合高 0.005~0.02。

用法：
    python wbf_fuse.py --raw "dir1,dir2,dir3" --out D:\工作区\fus\wbf_out \
        --iou 0.55 --n-models 3
输出目录里是融合后的 txt（class_id cx cy w h conf，归一化），可直接给 eval_map 打分或打包。
"""
import argparse
import os
from pathlib import Path

import numpy as np


def read_txt(p):
    rows = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                t = line.split()
                if len(t) < 5:
                    continue
                c = int(float(t[0]))
                vals = [float(x) for x in t[1:6]] if len(t) >= 6 else [float(x) for x in t[1:5]] + [1.0]
                rows.append([c] + vals)
    except OSError:
        pass
    return np.array(rows, dtype=np.float64) if rows else np.zeros((0, 6))


def xywh2xyxy(b):
    cx, cy, w, h = b[:, 1], b[:, 2], b[:, 3], b[:, 4]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def iou_one(a, boxes):
    """a: (4,) xyxy; boxes: (N,4) xyxy -> (N,)"""
    x1 = np.maximum(a[0], boxes[:, 0]); y1 = np.maximum(a[1], boxes[:, 1])
    x2 = np.minimum(a[2], boxes[:, 2]); y2 = np.minimum(a[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    area_b = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return inter / (area_a + area_b - inter + 1e-9)


def wbf_class(boxes, iou_thr, n_models):
    """boxes: (N,5) = cx cy w h conf（同一类）。返回融合后的 (M,5)。"""
    if len(boxes) == 0:
        return np.zeros((0, 5))
    boxes = boxes[np.argsort(-boxes[:, 4])]
    xyxy = xywh2xyxy(np.column_stack([np.zeros(len(boxes)), boxes]))
    clusters = []          # 每簇: list of row idx
    for i in range(len(boxes)):
        placed = False
        for cl in clusters:
            if iou_one(xyxy[i], xyxy[cl]).max() > iou_thr:
                cl.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])

    out = []
    for cl in clusters:
        idx = np.array(cl)
        b = boxes[idx]
        confs = b[:, 4]
        weights = confs / (confs.sum() + 1e-9)
        cx = float((b[:, 0] * weights).sum())
        cy = float((b[:, 1] * weights).sum())
        w = float((b[:, 2] * weights).sum())
        h = float((b[:, 3] * weights).sum())
        conf = float(confs.mean()) * min(len(idx), n_models) / n_models
        out.append([cx, cy, w, h, conf])
    return np.array(out) if out else np.zeros((0, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="逗号分隔的 labels 目录列表")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--n-models", type=int, default=0, help="0 = 自动取 --raw 的目录数")
    ap.add_argument("--max-det", type=int, default=100)
    args = ap.parse_args()

    dirs = [Path(d) for d in args.raw.split(",") if d.strip()]
    n_models = args.n_models or len(dirs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stems = set()
    for d in dirs:
        stems |= {p.stem for p in d.glob("*.txt")}
    print(f"[WBF] {len(dirs)} 个模型 / {len(stems)} 张图 / n_models={n_models} / iou={args.iou}")

    total = 0
    for s in sorted(stems):
        per_class = {}
        for d in dirs:
            arr = read_txt(d / f"{s}.txt")
            for row in arr:
                c = int(row[0])
                per_class.setdefault(c, []).append(row[1:6])
        lines = []
        for c, lst in per_class.items():
            fused = wbf_class(np.array(lst), args.iou, n_models)
            for b in fused:
                lines.append((c, b))
        lines.sort(key=lambda t: -t[1][4])
        lines = lines[: args.max_det]
        buf = []
        for c, b in lines:
            cx, cy, w, h, conf = b
            # 合法性裁剪：WBF 平均值不会越界，但仍统一裁一次，避免退化框进提交包
            w = min(max(w, 1e-6), 1.0); h = min(max(h, 1e-6), 1.0)
            cx = min(max(cx, 0.0), 1.0); cy = min(max(cy, 0.0), 1.0)
            buf.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.6f}")
        (out / f"{s}.txt").write_text("\n".join(buf) + ("\n" if buf else ""), encoding="utf-8")
        total += len(buf)
    print(f"[WBF] 完成：{len(stems)} 个 txt，{total} 个框 -> {out}")


if __name__ == "__main__":
    main()
