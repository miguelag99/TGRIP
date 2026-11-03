"""Baseline vs TGRIP: BEV feature structure at t=0 (nuScenes long-range val).

Tap points (same architecture in both checkpoints):
  P1 = output of the view transform (BEVFormer, DefAttnVT), before the sparse U-Net
       decoder: F_BEV.
  P2 = input of the prediction heads (net.heads), i.e. the output of the
       spatio-temporal module. It has one slot per input frame (B, 3, C, H, W); we
       take the present-frame slot. TGRIP's semantic head reads this same tensor.

  qualitative (default), per sample:
    - pca_<idx>.pdf      : rows P1/P2; PCA->RGB fitted per model (cols 1-2) and on
                           both models pooled (cols 3-4), over the shown samples.
    - affinity_<idx>.pdf : per GT vehicle cell, cos(own instance mean) - max cos(other
                           instance means).
    - fgbg_<idx>.pdf     : cos(mean vehicle feature) - cos(mean background feature).
Usage (inside the container; unknown args are forwarded as Hydra overrides):
    uv run tgrip/bev_feature_vis.py --baseline-ckpt A.ckpt --tgrip-ckpt B.ckpt \
        --indices 25 --out-dir logs/bev_feat
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyrootutils
import torch
import torch.nn.functional as Fn

pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

from tgrip import utils



EGO_DIMS = (4.087, 1.562)  # length, width [m], as in visualize_results.py

MODELS = ["baseline", "tgrip"]



# Model / data helpers
def load_model(cfg, ckpt_path, device, required):
    model = hydra.utils.instantiate(cfg.model)
    ckpt = utils.get_ckpt_from_path(ckpt_path)
    sd = ckpt["state_dict"]
    # Fail loud if any parameter on the image->BEV path would stay at random init.
    missing = [k for k, v in model.state_dict().items()
               if k.startswith(required) and (k not in sd or sd[k].shape != v.shape)
               and "num_batches_tracked" not in k]
    if missing:
        raise RuntimeError(f"{ckpt_path}: {len(missing)} view-path params missing/mismatched, "
                           f"e.g. {missing[:5]}")
    return utils.load_state_model(model, ckpt, [], "all", verbose=1).to(device).eval()


class WithInstanceMap(torch.utils.data.Dataset):
    """Returns (batch, {instance_token: BEV instance id}, index). The dataset builds
    that mapping per item and then discards it; we keep the returned copy."""

    def __init__(self, ds, collate_fn):
        self.ds, self.collate_fn = ds, collate_fn
        orig = ds._get_outputs_bev

        def _get_outputs_bev(*a, **k):
            data_bev, inst_map = orig(*a, **k)
            ds._last_inst_map = dict(inst_map)
            return data_bev, inst_map

        ds._get_outputs_bev = _get_outputs_bev

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        return item, self.ds._last_inst_map, i

    def collate(self, b):
        assert len(b) == 1
        return self.collate_fn([b[0][0]]), b[0][1], b[0][2]


def build_data(cfg, img_aug):
    """Val dataset; img_aug (configs/data/augs/<name>.yaml) replaces the image
    resize/crop when a model was trained at a different input scale."""
    data_cfg = cfg.data.copy()
    with open_dict(data_cfg):
        data_cfg.batch_size = 1
        data_cfg.valid_batch_size = 1  # interpolates from the root cfg otherwise
        data_cfg.normalize_img = True
        data_cfg.keep_input_binimg = True
        data_cfg.keep_input_instance_bev = True
        if img_aug:
            aug = OmegaConf.load(Path(cfg.paths.root_dir) / "configs/data/augs" / f"{img_aug}.yaml")
            data_cfg.img_params = OmegaConf.merge(data_cfg.img_params, aug)
    datamodule = hydra.utils.instantiate(data_cfg)
    datamodule.setup()
    loader = datamodule.val_dataloader()
    return WithInstanceMap(loader.dataset, loader.collate_fn)


def present_index(t_p):
    idx = [i for i, (t, _) in enumerate(t_p) if t == 0]
    assert len(idx) == 1, t_p
    return idx[0]


def present_record(ds, idx):
    records = np.array([ds.ixes[j] for j in ds.indices[idx]])
    return records[ds.present_index][0]


def token_to_index(ds):
    return {present_record(ds, i)["token"]: i for i in range(len(ds))}


def orig_intrinsics(ds, rec, cams):
    """Un-augmented camera intrinsics and image files of the present frame."""
    out, files = [], []
    for cam in cams:
        sd = ds.nusc.get("sample_data", rec["data"][cam])
        cs = ds.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        out.append(np.array(cs["camera_intrinsic"]))
        files.append(Path(ds.dataroot) / sd["filename"])
    return out, files




POINTS = ["P1", "P2"]
LABEL = {"baseline": "Baseline", "tgrip": "TGRIP"}
FONT = {"family": "Georgia", "size": 12}  # matches the paper's draw.io figures


def set_font():
    import matplotlib
    from matplotlib import font_manager
    font_manager.findfont(FONT["family"], fallback_to_default=False)  # fail loud if missing
    matplotlib.rcParams.update({"font.family": FONT["family"], "font.size": FONT["size"],
                                "pdf.fonttype": 42})  # embed TrueType so text stays editable
REQUIRED = ("net.backbone", "net.neck", "net.query_gen", "net.view_transform",
            "net.decoder", "net.temporal")


class Taps:
    def __init__(self, model, t0):
        self.feats = {}
        # view_transform returns (queries (b, t, Nq, c), mask)
        model.net.view_transform.register_forward_hook(
            lambda m, a, out: self.feats.__setitem__("P1", out[0][0, t0].detach()))
        # heads(x), x: (b, t, c, h, w)
        model.net.heads.register_forward_pre_hook(
            lambda m, a: self.feats.__setitem__("P2", a[0][0, t0].detach().flatten(1).T))




# --------------------------------------------------------------------------- #
# Feature analysis of one (model, tap point, sample)
# --------------------------------------------------------------------------- #
def feature_maps(F, inst, ego_id):
    """F: (N, C) features; inst: (N,) BEV instance ids. Returns per-cell maps:
    margin = cos(own instance mean) - max cos(other instance mean), on GT vehicle cells
    (NaN elsewhere, and everywhere if fewer than 2 instances); and the fg/bg score
    cos(mean vehicle feature) - cos(mean background feature). Means are per sample,
    over L2-normalised cell features; the ego instance is excluded."""
    N = F.shape[0]
    f = Fn.normalize(F.float(), dim=1)
    veh = (inst > 0) & (inst != ego_id)
    margin = torch.full((N,), float("nan"), device=F.device)
    mu_fg = Fn.normalize(f[veh].mean(0), dim=0)
    mu_bg = Fn.normalize(f[inst == 0].mean(0), dim=0)
    fgbg = f @ mu_fg - f @ mu_bg
    ids = torch.unique(inst[veh])
    if len(ids) > 1:
        lab = torch.searchsorted(ids, inst[veh])
        fv = f[veh]
        mu = Fn.normalize(torch.zeros(len(ids), f.shape[1], device=F.device).index_add_(0, lab, fv), dim=1)
        S = fv @ mu.T
        own = S.gather(1, lab[:, None])[:, 0]
        margin[veh] = own - S.scatter(1, lab[:, None], -float("inf")).max(1).values
    return margin, fgbg


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def fit_pca(X, veh, rng, n_fit=50000):
    """3-component PCA; each component's sign is set so that it correlates positively
    with the GT vehicle mask (a deterministic convention that makes models comparable).
    Returns (mean, components (3, C), lo, hi) for RGB scaling at the 1-99th percentiles."""
    sel = rng.choice(len(X), min(len(X), n_fit), replace=False)
    Xs = X[sel]
    mean = Xs.mean(0)
    _, _, Vt = np.linalg.svd(Xs - mean, full_matrices=False)
    comp = Vt[:3]
    proj = (Xs - mean) @ comp.T
    v = veh[sel].astype(float)
    sign = np.sign([np.corrcoef(proj[:, k], v)[0, 1] if v.std() > 0 else 1.0 for k in range(3)])
    comp = comp * np.where(sign == 0, 1, sign)[:, None]
    proj = (Xs - mean) @ comp.T
    return mean, comp, np.percentile(proj, 1, 0), np.percentile(proj, 99, 0)


def to_rgb(X, pca, hw):
    mean, comp, lo, hi = pca
    return np.clip(((X - mean) @ comp.T - lo) / (hi - lo + 1e-12), 0, 1).reshape(*hw, 3)


def _decorate(ax, gt, res, color="w"):
    from matplotlib.patches import Rectangle
    hq, wq = gt.shape
    ax.contour(gt, levels=[0.5], colors=color, linewidths=0.6)
    L, W = EGO_DIMS[0] / res, EGO_DIMS[1] / res
    ax.add_patch(Rectangle((wq / 2 - W / 2, hq / 2 - L / 2), W, L, color="k"))
    ax.set_xticks([]); ax.set_yticks([])


ROW_LABELS = {"P1": "P1\nView transform", "P2": "P2\nSpatio-temporal"}


PANEL_IN = 3.6  # inches per BEV panel


def _draw_panel(ax, a, gt, res, cmap, lim):
    """One BEV panel: GT (a is None), RGB (PCA) or a signed map with a symmetric scale."""
    if a is None:
        ax.imshow(gt, cmap="gray_r", vmin=0, vmax=1.6)
        _decorate(ax, gt, res, "k")
        return None
    if a.ndim == 3:
        ax.imshow(a)
        _decorate(ax, gt, res, "w")
        return None
    ax.set_facecolor("0.9")
    im = ax.imshow(a, cmap=cmap, vmin=-lim, vmax=lim)
    _decorate(ax, gt, res, "k")
    return im


def _grid(panels, sym):
    """Rows of (point, [(header, array or None for GT)], symmetric limit)."""
    cols = list(dict.fromkeys(c for _, c in panels))
    out = []
    for p in POINTS:
        arrs = [panels[(p, c)] for c in cols]
        lim = max(np.nanmax(np.abs(a)) for a in arrs) + 1e-12 if sym else None
        out.append((p, [("GT", None)] + list(zip(cols, arrs)), lim))
    return out


def cam_title(cam):
    return cam.replace("CAM_", "").replace("_", " ").title()


def plot_grid(panels, gt, res, path, cams, cmap=None, sym=False):
    """One row of camera images on top, then one row per tap point. Column headers only
    on the first BEV row, row labels on the left, a single unlabelled colorbar per row
    (the row shares one scale; the quantity is defined in the caption).
    panels: {(point, column header): 2D or RGB array}; cams: [(name, RGB image)]."""
    import matplotlib.pyplot as plt
    grid = _grid(panels, sym)
    n = len(grid[0][1])
    cbar_w = 0.06                                    # colorbar column, relative to a panel
    width = PANEL_IN * n
    cam_aspect = cams[0][1].shape[0] / cams[0][1].shape[1]
    cam_h = width / len(cams) * cam_aspect + 0.4
    bev_h = PANEL_IN * len(grid)
    fig = plt.figure(figsize=(width, cam_h + bev_h), layout="constrained", dpi=300)
    top, bottom = fig.subfigures(2, 1, height_ratios=[cam_h, bev_h])
    for ax, (cam, img) in zip(top.subplots(1, len(cams)).flat, cams):
        ax.imshow(img)
        ax.set_title(cam_title(cam))
        ax.set_axis_off()
    axes = bottom.subplots(len(grid), n + sym, squeeze=False,
                           gridspec_kw={"width_ratios": [1] * n + [cbar_w] * sym})
    for r, (p, cells, lim) in enumerate(grid):
        im = None
        for c, (name, a) in enumerate(cells):
            im = _draw_panel(axes[r, c], a, gt, res, cmap, lim) or im
            if r == 0:
                axes[r, c].set_title(name)
        axes[r, 0].set_ylabel(ROW_LABELS[p])
        if sym:
            cb = bottom.colorbar(im, cax=axes[r, -1])
            cb.ax.locator_params(nbins=5)
            cb.outline.set_linewidth(0.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def export_drawio(panels, gt, res, path, cams, cmap=None, sym=False, panel_px=200, gap=6):
    """Same layout as plot_grid as an editable draw.io file: every camera image, BEV
    panel and colorbar strip is a separate embedded image; all labels and colorbar
    ticks are native draw.io text (FONT family / size in px)."""
    import base64
    import io
    from xml.sax.saxutils import quoteattr
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator
    from PIL import Image

    cells, next_id = [], [2]

    def add(style, x, y, w, h, value=""):
        cells.append(f'<mxCell id="c{next_id[0]}" value={quoteattr(value)} style={quoteattr(style)} '
                     f'vertex="1" parent="1"><mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
                     f'height="{h:.1f}" as="geometry"/></mxCell>')
        next_id[0] += 1

    def image(buf, fmt, x, y, w, h):
        b64 = base64.b64encode(buf).decode()
        add(f"shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;"
            f"image=data:image/{fmt},{b64};", x, y, w, h)

    def text(value, x, y, w, h, extra=""):
        add(f"text;html=1;whiteSpace=wrap;align=center;verticalAlign=middle;strokeColor=none;"
            f"fillColor=none;fontFamily={FONT['family']};fontSize={FONT['size']};{extra}", x, y, w, h, value)

    def png_of_panel(a, lim):
        fig = plt.figure(figsize=(3, 3), dpi=200)
        ax = fig.add_axes([0, 0, 1, 1])
        _draw_panel(ax, a, gt, res, cmap, lim)
        b = io.BytesIO()
        fig.savefig(b, format="png")
        plt.close(fig)
        return b.getvalue()

    grid = _grid(panels, sym)
    n = len(grid[0][1])
    label_w, text_h = 40, 20
    x0 = label_w
    total_w = n * panel_px + (n - 1) * gap
    # Cameras
    cam_w = (total_w - (len(cams) - 1) * gap) / len(cams)
    cam_h = cam_w * cams[0][1].shape[0] / cams[0][1].shape[1]
    y = 0
    for i, (cam, img) in enumerate(cams):
        x = x0 + i * (cam_w + gap)
        text(cam_title(cam), x, y, cam_w, text_h)
        b = io.BytesIO()
        Image.fromarray(img).resize((800, int(800 * img.shape[0] / img.shape[1]))).save(b, "JPEG", quality=90)
        image(b.getvalue(), "jpeg", x, y + text_h, cam_w, cam_h)
    y += text_h + cam_h + 2 * gap
    # BEV rows
    for c, (name, _) in enumerate(grid[0][1]):
        text(name.replace("\n", "<br>"), x0 + c * (panel_px + gap), y, panel_px, 2 * text_h)
    y += 2 * text_h
    for p, row, lim in grid:
        text(ROW_LABELS[p].replace("\n", "<br>"), 0, y, label_w, panel_px, "horizontal=0;")
        for c, (_, a) in enumerate(row):
            image(png_of_panel(a, lim), "png", x0 + c * (panel_px + gap), y, panel_px, panel_px)
        if sym:
            bar = plt.get_cmap(cmap)(np.linspace(1, 0, 256))[:, None, :3]
            b = io.BytesIO()
            Image.fromarray((np.repeat(bar, 12, 1) * 255).astype(np.uint8)).save(b, "PNG")
            bx = x0 + total_w + gap
            image(b.getvalue(), "png", bx, y, 12, panel_px)
            for t in MaxNLocator(nbins=5).tick_values(-lim, lim):
                if -lim <= t <= lim:
                    ty = y + panel_px * (1 - Normalize(-lim, lim)(t))
                    text(f"{t:g}".replace("-", "\u2212"), bx + 14, ty - text_h / 2, 50, text_h, "align=left;")
        y += panel_px + gap
    xml = ('<mxfile host="tgrip"><diagram name="Page-1"><mxGraphModel grid="0" page="0">'
           '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
           '</root></mxGraphModel></diagram></mxfile>')
    Path(path).write_text(xml)


# --------------------------------------------------------------------------- #
def run(cfg: DictConfig, args):
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    img_augs = {"baseline": args.baseline_img_aug, "tgrip": args.tgrip_img_aug}
    datasets = {n: build_data(cfg, a) for n, a in img_augs.items()}
    ds = datasets["tgrip"].ds
    for n, d in datasets.items():
        assert len(d) == len(ds), f"{n} val split differs in length"
        print(f"[data] {n}: img_aug={img_augs[n] or 'config default'} "
              f"final_dim={list(d.ds.img_params['final_dim'])}")

    t0_cam = present_index(cfg.data.cam_T_P)
    t0_bev = present_index(cfg.data.bev_T_P)
    models = {"baseline": load_model(cfg, args.baseline_ckpt, device, REQUIRED),
              "tgrip": load_model(cfg, args.tgrip_ckpt, device, REQUIRED)}
    taps = {n: Taps(m, t0_cam) for n, m in models.items()}

    xb, yb = cfg.data.grid.xbound, cfg.data.grid.ybound
    hq, wq = int(round((xb[1] - xb[0]) / xb[2])), int(round((yb[1] - yb[0]) / yb[2]))
    res = xb[2]

    def forward_all(items):
        """items: {model: (batch, inst_map, index)}. Returns per-sample info and features."""
        feats = {}
        with torch.inference_mode():
            for name, model in models.items():
                batch, inst_map, idx = items[name]
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                assert batch["imgs"].shape[0] == 1, "batch size must be 1"
                taps[name].feats = {}
                model(batch)
                assert set(taps[name].feats) == set(POINTS), taps[name].feats.keys()
                feats[name] = {p: v.reshape(hq * wq, -1) for p, v in taps[name].feats.items()}
                inst = batch["instance"][0, t0_bev].reshape(-1).long()
                gt = (batch["binimg"][0, t0_bev].reshape(-1, hq, wq)[0] > 0)
        (_, map_b, idx_b), (_, map_t, idx_t) = items["baseline"], items["tgrip"]
        assert idx_b == idx_t and map_b == map_t, "pipelines out of sync"
        return dict(idx=idx_t, inst=inst, gt=gt, ego=map_t.get("ego", -1)), feats

    indices = list(args.indices or [])
    if args.tokens:
        t2i = token_to_index(ds)
        unknown = [t for t in args.tokens if t not in t2i]
        if unknown:
            raise KeyError(f"Tokens not in the val split: {unknown}")
        indices += [t2i[t] for t in args.tokens]

    shown = []
    for idx in indices:
        info, feats = forward_all({n: d.collate([d[idx]]) for n, d in datasets.items()})
        shown.append((info, {n: {p: v.float().cpu().numpy() for p, v in f.items()} for n, f in feats.items()},
                      {n: {p: feature_maps(feats[n][p], info["inst"], info["ego"]) for p in POINTS}
                       for n in MODELS}))

    # PCA fitted over the shown samples: per model, and on both models pooled.
    veh_all = np.concatenate([s[0]["gt"].reshape(-1).cpu().numpy() for s in shown])
    pca = {}
    for p in POINTS:
        X = {n: np.concatenate([s[1][n][p] for s in shown]) for n in MODELS}
        for n in MODELS:
            pca[(p, n)] = fit_pca(X[n], veh_all, rng)
        pca[(p, "pooled")] = fit_pca(np.concatenate([X[n] for n in MODELS]), np.r_[veh_all, veh_all], rng)

    from PIL import Image
    set_font()
    cams = list(cfg.data.img_params.cams)
    for info, F, maps in shown:
        idx, gt = info["idx"], info["gt"].cpu().numpy().astype(float)
        _, files = orig_intrinsics(ds, present_record(ds, idx), cams)
        cam_imgs = {cam: np.asarray(Image.open(f).convert("RGB")) for cam, f in zip(cams, files)}
        # Display order: back cameras mirrored (BACK_RIGHT, BACK, BACK_LEFT) to follow the surround view.
        order = [c.replace("BACK_LEFT", "TMP").replace("BACK_RIGHT", "BACK_LEFT").replace("TMP", "BACK_RIGHT")
                 for c in cams]
        cam_imgs = [(c, cam_imgs[c]) for c in order]
        panels = {}
        for p in POINTS:
            for n in MODELS:
                panels[(p, f"{LABEL[n]}\n(own PCA)")] = to_rgb(F[n][p], pca[(p, n)], (hq, wq))
            for n in MODELS:
                panels[(p, f"{LABEL[n]}\n(pooled PCA)")] = to_rgb(F[n][p], pca[(p, "pooled")], (hq, wq))
        plot_grid(panels, gt, res, out_dir / f"pca_{idx}.pdf", cam_imgs)
        export_drawio(panels, gt, res, out_dir / f"pca_{idx}.drawio", cam_imgs)
        for key, k in [("affinity", 0), ("fgbg", 1)]:
            panels = {(p, LABEL[n]): maps[n][p][k].reshape(hq, wq).cpu().numpy() for p in POINTS for n in MODELS}
            for p in POINTS:
                panels[(p, "Difference")] = panels[(p, "TGRIP")] - panels[(p, "Baseline")]
            plot_grid(panels, gt, res, out_dir / f"{key}_{idx}.pdf", cam_imgs, cmap="RdBu_r", sym=True)
            export_drawio(panels, gt, res, out_dir / f"{key}_{idx}.drawio", cam_imgs, cmap="RdBu_r", sym=True)
        print(f"[vis] sample {idx} -> {out_dir}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-ckpt", required=True)
    p.add_argument("--tgrip-ckpt", required=True)
    p.add_argument("--indices", type=int, nargs="*", default=None, help="val dataset indices (default: 25)")
    p.add_argument("--tokens", nargs="*", default=None, help="present-frame nuScenes sample tokens")
    p.add_argument("--out-dir", default="logs/bev_feat")
    p.add_argument("--baseline-img-aug", default="scale_0_3",
                   help="configs/data/augs/<name> for the baseline input (it was trained at scale 0.3)")
    p.add_argument("--tgrip-img-aug", default=None,
                   help="configs/data/augs/<name> for TGRIP input (default: data config's own)")
    args, hydra_overrides = p.parse_known_args()
    if not args.indices and not args.tokens:
        args.indices = [25]
    return args, hydra_overrides


if __name__ == "__main__":
    ARGS, overrides = parse_args()
    sys.argv = [sys.argv[0], "data=nuscenes_pred", "model=TGRIPPredictor", *overrides]

    @hydra.main(version_base="1.3", config_path="../configs", config_name="val.yaml")
    def main(cfg: DictConfig):
        utils.modif_config_based_on_flags(cfg)
        run(cfg, ARGS)

    main()
