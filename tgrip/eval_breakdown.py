"""Baseline vs TGRIP: IoU / VPQ gain broken down by distance band and vehicle category.

Same evaluation as the trainer (tgrip/models/trainer.py, _common_step_metrics):
  - IoU: argmax of the binimg head vs binimg GT, both masked by valid_binimg, frames
    bev_T_P[1:] (t = 0..4), accumulated over the whole split (IntersectionOverUnion).
  - VPQ: predict_instance_segmentation with the model's own conf_threshold / NMS
    kernel, PanopticMetric matching (IoU > 0.5, temporal consistency), frames [1:].
The official metric objects run on the same tensors and give the "all" rows. The
per-instance matching below is checked against PanopticMetric on every sample; a
mismatch raises.

Breakdown protocol
  Bands (radial distance from the grid centre = ego): 0-15, 15-30, 30-50 m, plus the
  grid corners (>50 m), so that the bands partition the grid.
    IoU: TP/FP/FN accumulated over the cells inside the band.
    VPQ: global matching; TP/FN go to the band of the GT instance centroid in that
         frame, FP to the band of the predicted instance centroid.
  Categories (the model is class-agnostic; ignore-other-classes):
    IoU_c: cells of GT vehicles of another class are removed from pred and GT;
           background cells stay, so FPs on background count against every class.
    VPQ_c: TP/FN from GT instances of class c. A predicted instance is ignored for c
           if it is matched to GT of another class, or (unmatched) if > 50% of its
           cells lie on GT of one other class. Remaining unmatched predictions are FP
           for every class.
    Rec_c = sum IoU(TP) / (TP + FN/2): recall-oriented variant without FPs.
Statistics: delta = TGRIP - baseline, 95% CI from a scene-level bootstrap (scenes are
resampled, aggregated metrics recomputed).

Usage (inside the container; unknown args are forwarded as Hydra overrides):
    uv run tgrip/eval_breakdown.py --baseline-ckpt checkpoints/BEVPredFormer_scale03.ckpt \
        --tgrip-ckpt checkpoints/TGRIP_visual_CLIPL14.ckpt --out-dir logs/eval_breakdown \
        [data.version=mini]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyrootutils
import torch

pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import hydra
from omegaconf import DictConfig

from tgrip import utils
from tgrip.bev_feature_vis import REQUIRED, build_data, load_model, present_record
from tgrip.metric.segmentation import IntersectionOverUnion
from tgrip.metric.temporal import PanopticMetric
from tgrip.utils.instance_pred import predict_instance_segmentation

MODELS = ["baseline", "tgrip"]
BANDS = [("0-15m", 0, 15), ("15-30m", 15, 30), ("30-50m", 30, 50), (">50m", 50, np.inf)]
CLASS_OF = {"vehicle.car": "car", "vehicle.truck": "truck", "vehicle.bus.bendy": "bus",
            "vehicle.bus.rigid": "bus", "vehicle.trailer": "trailer",
            "vehicle.construction": "construction", "vehicle.motorcycle": "motorcycle",
            "vehicle.bicycle": "bicycle"}
CLASSES = ["car", "truck", "bus", "trailer", "construction", "motorcycle", "bicycle", "other"]
PAPER_CLASSES = ["car", "truck", "bus", "trailer", "construction"]  # rows of the .tex table
BAND_NAMES = [b[0] for b in BANDS]
IOU_GROUPS = ["all"] + BAND_NAMES + CLASSES
VPQ_GROUPS = IOU_GROUPS + [f"{c}@{b}" for c in CLASSES for b in BAND_NAMES]
GI = {g: i for i, g in enumerate(VPQ_GROUPS)}
NB, NC = len(BANDS), len(CLASSES)


# --------------------------------------------------------------------------- #
# Official prediction path (copied from trainer._common_step_metrics)
# --------------------------------------------------------------------------- #
def official_outputs(model, preds, batch):
    """Returns (pred_seg, gt_seg, pred_inst, gt_inst), each (b, t, h, w), frames [1:],
    exactly as fed to IntersectionOverUnion and PanopticMetric in the trainer."""
    pred_binimg = preds["bev"]["binimg"].sigmoid()
    valid = batch["valid_binimg"]
    pred_seg = torch.argmax(pred_binimg.contiguous(), 2, keepdims=True)[:, 1:] * valid[:, 1:]
    gt_seg = batch["binimg"][:, 1:] * valid[:, 1:]
    pred_inst = predict_instance_segmentation(
        {"instance_flow": preds["bev"]["flow"],
         "segmentation": preds["bev"]["binimg"],
         "centerness": preds["bev"]["centerness"] if model.with_centr_offs else None},
        spatial_extent=(model.grid["xbound"][1], model.grid["ybound"][1]),
        conf_threshold=model._conf_threshold,
        nms_kernel_size=model._nms_kernel_size,
    )
    pred_inst = (pred_inst[:, 1:] * valid[:, 1:].squeeze(2)).long()
    gt_inst = (batch["instance"][:, 1:] * valid[:, 1:]).squeeze(2).long()
    return pred_seg.squeeze(2).long(), gt_seg.squeeze(2).long(), pred_inst, gt_inst


# --------------------------------------------------------------------------- #
# Breakdown of one frame
# --------------------------------------------------------------------------- #
def iou_frame(pred_seg, gt_seg, cell_cls, cell_band, out):
    """out: (len(IOU_GROUPS), 3) [intersection, union, GT cells] accumulator."""
    p, g = pred_seg.bool(), gt_seg.bool()

    def add(i, keep):
        tp = (p & g & keep).sum()
        out[i, 0] += tp.item()
        out[i, 1] += (tp + (p & ~g & keep).sum() + (~p & g & keep).sum()).item()
        out[i, 2] += (g & keep).sum().item()

    add(0, torch.ones_like(p))
    for b in range(NB):
        add(1 + b, cell_band == b)
    for c in range(NC):
        add(1 + NB + c, ~(g & (cell_cls != c)))


def vpq_frame(pred, gt, gt_cls, cell_band, mapping, out):
    """Per-instance version of PanopticMetric.panoptic_metrics for the vehicle class.
    pred, gt: (h*w,) instance ids; gt_cls: id -> class index. mapping is updated in place.
    out: (len(VPQ_GROUPS), 4) [sum IoU, TP, FP, FN]. Returns the 'all' counts."""
    ug, ginv = torch.unique(gt, return_inverse=True)
    up, pinv = torch.unique(pred, return_inverse=True)
    conf = torch.bincount(ginv * len(up) + pinv, minlength=len(ug) * len(up)).reshape(len(ug), len(up))
    gfg, pfg = ug > 0, up > 0
    ag, ap = conf.sum(1), conf.sum(0)
    iou = conf.float() / (ag[:, None] + ap[None] - conf).clamp(min=1).float()

    # Centroid band per segment (mean cell position -> distance).
    def centroid_band(inv, n):
        cnt = torch.bincount(inv, minlength=n).float().clamp(min=1)
        cx = torch.bincount(inv, weights=XY[0], minlength=n) / cnt
        cy = torch.bincount(inv, weights=XY[1], minlength=n) / cnt
        return torch.bucketize(torch.sqrt(cx ** 2 + cy ** 2), EDGES, right=True) - 1

    gband = centroid_band(ginv, len(ug)).tolist()
    pband = centroid_band(pinv, len(up)).tolist()
    gid, pid = ug.tolist(), up.tolist()
    gcls = [gt_cls[i] if i > 0 else -1 for i in gid]

    # Class "ownership" of predictions: class with > 50% of the prediction's cells.
    cls_t = torch.tensor(gcls, device=conf.device)
    own = torch.zeros(NC, len(up), device=conf.device)
    if gfg.any():
        own.index_add_(0, cls_t[gfg], conf[gfg].float())
    frac, owner = (own / ap.clamp(min=1)).max(0)
    owner = torch.where(frac > 0.5, owner, torch.full_like(owner, -1)).tolist()

    def add(groups, k, v=1.0):
        for gname in groups:
            out[GI[gname], k] += v

    def groups_gt(r):
        c, b = CLASSES[gcls[r]], BAND_NAMES[gband[r]]
        return ["all", b, c, f"{c}@{b}"]

    def groups_fp(col, cls):
        """cls: class the FP is attributed to (matched GT class), or None (unmatched)."""
        b = BAND_NAMES[pband[col]]
        if cls is None:
            cls_list = [c for c in range(NC) if owner[col] in (-1, c)]
        else:
            cls_list = [cls]
        return ["all", b] + [CLASSES[c] for c in cls_list] + [f"{CLASSES[c]}@{b}" for c in cls_list]

    tot = np.zeros(4)
    matched_g, matched_p = set(), set()
    for r, col in (iou > 0.5).nonzero().tolist():
        if not (gfg[r] and pfg[col]):
            continue
        matched_g.add(r)
        matched_p.add(col)
        g_key, p_key = gid[r], pid[col]
        if g_key in mapping and mapping[g_key] != p_key:  # not temporally consistent
            add(groups_gt(r), 3)
            add(groups_fp(col, gcls[r]), 2)
            tot[2] += 1; tot[3] += 1
        else:
            v = iou[r, col].item()
            add(groups_gt(r), 0, v)
            add(groups_gt(r), 1)
            tot[0] += v; tot[1] += 1
        mapping[g_key] = p_key
    for r in range(len(ug)):
        if gfg[r] and r not in matched_g:
            add(groups_gt(r), 3)
            tot[3] += 1
    for col in range(len(up)):
        if pfg[col] and col not in matched_p:
            add(groups_fp(col, None), 2)
            tot[2] += 1
    return tot


# --------------------------------------------------------------------------- #
# Metrics, bootstrap, reports
# --------------------------------------------------------------------------- #
def metrics(iou_acc, vpq_acc):
    """iou_acc (..., Gi, 3), vpq_acc (..., Gv, 4) -> dict name -> (..., G) arrays.
    IoU is undefined (NaN) for a group without GT cells."""
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(iou_acc[..., 2] > 0, iou_acc[..., 0] / iou_acc[..., 1], np.nan)
    s, tp, fp, fn = np.moveaxis(vpq_acc, -1, 0)
    vpq = s / np.maximum(tp + fp / 2 + fn / 2, 1)
    rec = s / np.maximum(tp + fn / 2, 1)
    # Undefined for groups without any GT instance (e.g. an absent class); the official
    # "all" VPQ is unaffected since it always has GT.
    no_gt = (tp + fn) == 0
    vpq, rec = np.where(no_gt, np.nan, vpq), np.where(no_gt, np.nan, rec)
    return {"iou": iou, "vpq": vpq, "rec": rec}


def bootstrap(acc, scenes, n_boot, rng):
    """acc: {model: (iou (S, Gi, 3), vpq (S, Gv, 4))} per sample. Returns, per metric,
    (lo, hi) of the TGRIP - baseline delta over scene resamples."""
    uniq, sid = np.unique(scenes, return_inverse=True)
    per_scene = {}
    for m, (a_iou, a_vpq) in acc.items():
        s_iou = np.zeros((len(uniq),) + a_iou.shape[1:])
        s_vpq = np.zeros((len(uniq),) + a_vpq.shape[1:])
        np.add.at(s_iou, sid, a_iou)
        np.add.at(s_vpq, sid, a_vpq)
        per_scene[m] = (s_iou, s_vpq)
    deltas = {k: [] for k in ["iou", "vpq", "rec"]}
    for _ in range(n_boot):
        draw = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        res = {m: metrics(np.tensordot(draw, a, 1), np.tensordot(draw, v, 1)) for m, (a, v) in per_scene.items()}
        for k in deltas:
            deltas[k].append(res["tgrip"][k] - res["baseline"][k])
    return {k: (np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)) for k, v in deltas.items()}, len(uniq)


def fmt(x, scale=100):
    return "--" if x is None or np.isnan(x) else f"{scale * x:.1f}"


def write_reports(out_dir, rows, n_scenes, n_samples, tokens_per_class):
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(out_dir / "breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "breakdown.json", "w") as f:
        json.dump({"n_samples": n_samples, "n_scenes": n_scenes,
                   "gt_instance_tokens": tokens_per_class, "rows": rows}, f, indent=1,
                  default=lambda o: None if isinstance(o, float) and np.isnan(o) else o)

    write_tex(rows, out_dir / "breakdown_table.tex")


def write_tex(rows, path):
    """Two LaTeX tables, meant as two separate tables in the manuscript.
    Distance bands (all + 0-50 m; the >50 m corner band stays in the CSV/JSON only): IoU
    and VPQ. Categories: only the FP-free Rec, for PAPER_CLASSES. Dropped from the .tex
    (kept in the CSV/JSON): per-class IoU/VPQ (background FPs count against every class),
    TP/FN instance-frame counts (the same object recurs across frames and overlapping
    samples), and motorcycle/bicycle/other (near-floor or too few instances)."""
    by = {(r["group"], r["metric"]): r for r in rows}

    def num(x):
        return np.nan if x is None else x

    def delta(r):
        d, lo, hi = num(r["delta"]), num(r["ci_lo"]), num(r["ci_hi"])
        return "--" if np.isnan(d) else f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"

    lines = ["% Distance bands, generated by tgrip/eval_breakdown.py",
             r"\begin{tabular}{lrrrrll}", r"\toprule",
             r" & \multicolumn{2}{c}{Baseline} & \multicolumn{2}{c}{TGRIP} & \multicolumn{2}{c}{$\Delta$ [95\% CI]} \\",
             r"Group & IoU & VPQ & IoU & VPQ & IoU & VPQ \\", r"\midrule"]
    for g in ["all"] + BAND_NAMES[:-1]:
        cells = [fmt(num(by[(g, k)][m])) for m in ["baseline", "tgrip"] for k in ["iou", "vpq"]]
        cells += [delta(by[(g, "iou")]), delta(by[(g, "vpq")])]
        lines.append(f"{g} & " + " & ".join(cells) + r" \\")
        if g == "all":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", "",
              "% Vehicle categories (ignore-other-classes). Rec = sum IoU(TP) / (TP + FN/2):",
              "% recall-oriented, ignores false positives; #GT = unique GT instances.",
              r"\begin{tabular}{lrrrl}", r"\toprule",
              r"Class & \#GT & Baseline Rec & TGRIP Rec & $\Delta$ Rec [95\% CI] \\",
              r"\midrule"]
    for g in PAPER_CLASSES:
        r = by[(g, "rec")]
        lines.append(f"{g} & {r['n_gt_tokens']} & {fmt(num(r['baseline']))} & "
                     rf"{fmt(num(r['tgrip']))} & {delta(r)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def print_table(rows, groups, metric_names):
    by = {(r["group"], r["metric"]): r for r in rows}
    head = f"{'group':<22}" + "".join(f"{k + ' B':>9}{k + ' T':>9}{'d':>7}{'CI':>16}" for k in metric_names)
    print(head)
    for g in groups:
        s = f"{g:<22}"
        for k in metric_names:
            r = by[(g, k)]
            s += f"{fmt(r['baseline']):>9}{fmt(r['tgrip']):>9}{fmt(r['delta']):>7}" \
                 f"{'[' + fmt(r['ci_lo']) + ',' + fmt(r['ci_hi']) + ']':>16}"
        print(s)


# --------------------------------------------------------------------------- #
def run(cfg: DictConfig, args):
    global XY, EDGES
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)

    img_augs = {"baseline": args.baseline_img_aug, "tgrip": args.tgrip_img_aug}
    datasets = {n: build_data(cfg, a) for n, a in img_augs.items()}
    ds = datasets["tgrip"].ds
    for n, d in datasets.items():
        assert len(d) == len(ds), f"{n} val split differs in length"
        print(f"[data] {n}: img_aug={img_augs[n] or 'config default'} "
              f"final_dim={list(d.ds.img_params['final_dim'])}")
    models = {"baseline": load_model(cfg, args.baseline_ckpt, device, REQUIRED),
              "tgrip": load_model(cfg, args.tgrip_ckpt, device, REQUIRED)}
    for n, k in {"baseline": args.baseline_nms_kernel, "tgrip": args.tgrip_nms_kernel}.items():
        if k is not None:  # override the checkpoint's post-processing NMS kernel
            models[n]._nms_kernel_size = k
    for n, m in models.items():
        print(f"[model] {n}: conf_threshold={m._conf_threshold} nms_kernel={m._nms_kernel_size}")

    # Cell coordinates (m) w.r.t. the grid centre (ego).
    xb, yb = cfg.data.grid.xbound, cfg.data.grid.ybound
    hq, wq = int(round((xb[1] - xb[0]) / xb[2])), int(round((yb[1] - yb[0]) / yb[2]))
    xs = xb[0] + (torch.arange(hq, device=device) + 0.5) * xb[2]
    ys = yb[0] + (torch.arange(wq, device=device) + 0.5) * yb[2]
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    XY = torch.stack([X.reshape(-1), Y.reshape(-1)]).double()
    EDGES = torch.tensor([b[1] for b in BANDS] + [np.inf], device=device, dtype=torch.double)
    cell_band = torch.bucketize(torch.sqrt(XY[0] ** 2 + XY[1] ** 2), EDGES, right=True) - 1
    print(f"[grid] {hq}x{wq} cells; cells per band: "
          f"{dict(zip(BAND_NAMES, torch.bincount(cell_band, minlength=NB).tolist()))}")

    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    loaders = {k: torch.utils.data.DataLoader(
        torch.utils.data.Subset(d, range(n)), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda b, d=d: (d.collate_fn([x[0] for x in b]), [x[1] for x in b], [x[2] for x in b]))
        for k, d in datasets.items()}

    official = {m: (IntersectionOverUnion(n_classes=2).to(device), PanopticMetric(n_classes=2).to(device))
                for m in MODELS}
    acc = {m: (np.zeros((n, len(IOU_GROUPS), 3)), np.zeros((n, len(VPQ_GROUPS), 4))) for m in MODELS}
    scenes, tokens_per_class = [], {c: set() for c in CLASSES}
    unknown_cells = 0
    cat_cache = {}

    def category(tok):
        if tok not in cat_cache:
            inst = ds.nusc.get("instance", tok)
            cat_cache[tok] = ds.nusc.get("category", inst["category_token"])["name"]
        return cat_cache[tok]

    with torch.inference_mode():
        for step, items in enumerate(zip(*loaders.values())):
            items = dict(zip(loaders.keys(), items))
            (_, maps_b, idx_b), (_, maps_t, idx_t) = items["baseline"], items["tgrip"]
            assert idx_b == idx_t and maps_b == maps_t, "pipelines out of sync"
            for idx in idx_t:
                scenes.append(present_record(ds, idx)["scene_token"])
            # GT instance id -> class index, per sample.
            gt_cls_list = []
            for inst_map in maps_t:
                lut = {}
                for tok, i in inst_map.items():
                    cname = category(tok)
                    c = CLASSES.index(CLASS_OF.get(cname, "other"))
                    lut[i] = c
                    tokens_per_class[CLASSES[c]].add(tok)
                gt_cls_list.append(lut)

            for name, model in models.items():
                batch, _, idx = items[name]
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                preds = model(batch)
                pred_seg, gt_seg, pred_inst, gt_inst = official_outputs(model, preds, batch)
                iou_m, vpq_m = official[name]
                iou_m.update(pred_seg.unsqueeze(2), gt_seg.unsqueeze(2))
                for b in range(pred_inst.shape[0]):
                    s = idx[b]
                    vpq_m.update(pred_inst[b:b + 1], gt_inst[b:b + 1])
                    # Per-sample reference from a fresh PanopticMetric: differencing the
                    # running float32 accumulator loses ~1e-3 of IoU once it is large.
                    ref_m = PanopticMetric(n_classes=2).to(device)
                    ref_m.update(pred_inst[b:b + 1], gt_inst[b:b + 1])
                    ref = torch.stack([ref_m.iou[1], ref_m.true_positive[1],
                                       ref_m.false_positive[1], ref_m.false_negative[1]]).cpu().numpy()
                    lut = gt_cls_list[b]
                    mapping, tot = {}, np.zeros(4)
                    for t in range(pred_inst.shape[1]):
                        g = gt_inst[b, t].reshape(-1)
                        cls_of_cell = torch.full_like(g, -1)
                        if lut:
                            ids = torch.tensor(sorted(lut), device=device)
                            vals = torch.tensor([lut[i] for i in sorted(lut)], device=device)
                            table = torch.full((int(ids.max()) + 1,), -1, device=device, dtype=torch.long)
                            table[ids] = vals
                            assert int(g.max()) < len(table), "GT instance id without a token"
                            cls_of_cell = torch.where(g > 0, table[g], cls_of_cell)
                        gs = gt_seg[b, t].reshape(-1)
                        if name == "tgrip":
                            unknown_cells += int(((gs > 0) & (cls_of_cell < 0)).sum())
                        iou_frame(pred_seg[b, t].reshape(-1), gs, cls_of_cell, cell_band, acc[name][0][s])
                        tot += vpq_frame(pred_inst[b, t].reshape(-1), g, lut, cell_band, mapping, acc[name][1][s])
                    if not (np.array_equal(tot[1:], ref[1:]) and abs(tot[0] - ref[0]) < 1e-4):
                        raise RuntimeError(f"{name} sample {s}: breakdown {tot} != PanopticMetric {ref}")
            if step % 50 == 0:
                msg = []
                for m in MODELS:
                    io, vp = official[m]
                    msg.append(f"{m} IoU={100 * io.compute()[1].item():.1f} VPQ={100 * vp.compute()['pq'][1].item():.1f}")
                print(f"[{(step + 1) * args.batch_size}/{n}] running official: " + " | ".join(msg), flush=True)

    # ---- Overall (official) first: identifies a wrong checkpoint at a glance.
    print("\n=== Official metrics (same code as the trainer) ===")
    overall = {}
    for m in MODELS:
        io, vp = official[m]
        overall[m] = (io.compute()[1].item(), vp.compute()["pq"][1].item())
        print(f"{m:>9}: IoU {100 * overall[m][0]:.1f}  VPQ {100 * overall[m][1]:.1f}")
    print("Table 1 (full val): baseline 43.3 / 35.4, TGRIP CLIP-L/14 43.9 / 36.7")

    tot = {m: metrics(acc[m][0].sum(0), acc[m][1].sum(0)) for m in MODELS}
    for m in MODELS:  # breakdown "all" must equal the official numbers
        # 1e-4 = 0.01 points: the official accumulators are float32, the breakdown float64.
        assert abs(tot[m]["iou"][0] - overall[m][0]) < 1e-4 and abs(tot[m]["vpq"][0] - overall[m][1]) < 1e-4, \
            (m, tot[m]["iou"][0], tot[m]["vpq"][0], overall[m])
    if unknown_cells:
        print(f"[warn] {unknown_cells} GT vehicle cells (binimg) have no instance id: ignored for every class")

    ci, n_scenes = bootstrap(acc, np.array(scenes), args.n_boot, np.random.default_rng(args.seed))
    rows = []
    for k in ["iou", "vpq", "rec"]:
        groups = IOU_GROUPS if k == "iou" else VPQ_GROUPS
        for gi, g in enumerate(groups):
            vb, vt = tot["baseline"][k][gi], tot["tgrip"][k][gi]
            row = dict(group=g, metric=k, baseline=vb, tgrip=vt, delta=vt - vb,
                       ci_lo=ci[k][0][gi], ci_hi=ci[k][1][gi])
            if k != "iou":
                for m in MODELS:
                    s, tp, fp, fn = acc[m][1].sum(0)[gi]
                    row.update({f"{m}_tp": int(tp), f"{m}_fp": int(fp), f"{m}_fn": int(fn)})
            else:
                for m in MODELS:
                    row.update({f"{m}_tp": None, f"{m}_fp": None, f"{m}_fn": None})
            row["n_gt_tokens"] = len(tokens_per_class[g]) if g in CLASSES else None
            rows.append(row)

    counts = {c: len(v) for c, v in tokens_per_class.items()}
    print(f"\n{n} samples, {n_scenes} scenes; GT vehicle instance tokens per class: {counts}")
    print("\n=== IoU / VPQ by group (x100; d = TGRIP - baseline, scene bootstrap 95% CI) ===")
    print_table(rows, IOU_GROUPS, ["iou", "vpq", "rec"])
    print("\n=== VPQ category x band ===")
    print_table(rows, [g for g in VPQ_GROUPS if "@" in g], ["vpq"])
    by = {(r["group"], r["metric"]): r for r in rows}
    print("\n=== Instance-frame counts (TP / FN / FP) ===")
    for g in IOU_GROUPS:
        r = by[(g, "vpq")]
        print(f"{g:<14} " + "  ".join(f"{m}: {r[m + '_tp']}/{r[m + '_fn']}/{r[m + '_fp']}" for m in MODELS))
    write_reports(out_dir, rows, n_scenes, n, counts)
    print(f"\n[out] {out_dir}/breakdown.csv, breakdown.json, breakdown_table.tex")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-ckpt")
    p.add_argument("--tgrip-ckpt")
    p.add_argument("--tex-from", default=None,
                   help="only regenerate breakdown_table.tex next to this breakdown.json")
    p.add_argument("--baseline-img-aug", default="scale_0_3",
                   help="configs/data/augs/<name> for the baseline input (it was trained at scale 0.3)")
    p.add_argument("--tgrip-img-aug", default=None,
                   help="configs/data/augs/<name> for TGRIP input (default: data config's own)")
    p.add_argument("--baseline-nms-kernel", type=int, default=None,
                   help="override the baseline's instance NMS kernel (default: its own)")
    p.add_argument("--tgrip-nms-kernel", type=int, default=None,
                   help="override TGRIP's instance NMS kernel (default: its own)")
    p.add_argument("--out-dir", default="logs/eval_breakdown")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N samples")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_known_args()


if __name__ == "__main__":
    ARGS, overrides = parse_args()
    if ARGS.tex_from:
        src = Path(ARGS.tex_from)
        write_tex(json.loads(src.read_text())["rows"], src.parent / "breakdown_table.tex")
        print(f"[out] {src.parent / 'breakdown_table.tex'}")
        sys.exit(0)
    if not (ARGS.baseline_ckpt and ARGS.tgrip_ckpt):
        sys.exit("--baseline-ckpt and --tgrip-ckpt are required (unless --tex-from)")
    sys.argv = [sys.argv[0], "data=nuscenes_pred", "model=TGRIPPredictor", *overrides]

    @hydra.main(version_base="1.3", config_path="../configs", config_name="val.yaml")
    def main(cfg: DictConfig):
        utils.modif_config_based_on_flags(cfg)
        run(cfg, ARGS)

    main()
