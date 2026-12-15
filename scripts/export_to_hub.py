"""
Export the released checkpoints to the Hugging Face Hub format and, optionally, push them.

For each model of HUB_MODELS this script:
  1. composes the Hydra task config the checkpoint is evaluated with,
  2. builds tgrip.hub.TGRIPModel from the resolved network config,
  3. loads the `net.*` weights of the Lightning checkpoint (strict),
  4. saves config.json + model.safetensors + README.md (model card) to
     logs/hub_export/<name>/,
  5. reloads it with TGRIPModel.from_pretrained and checks every tensor against the
     checkpoint,
  6. with --push, uploads the folder to <namespace>/<name> and, with --collection,
     adds it to the TGRIP collection.

Usage (inside Docker container):
    uv run scripts/export_to_hub.py                          # export + verify all
    uv run scripts/export_to_hub.py --models TGRIP-CLIPL14   # a single one
    uv run scripts/export_to_hub.py --push --collection      # also upload (needs HF_TOKEN)
"""

import argparse
import os
from pathlib import Path
from string import Template

import pyrootutils

ROOT = pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tgrip.hub import PAPER_URL, REPO_URL, TGRIPModel

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

CLIP_B16 = [
    "model.net.semantic_head.text_dim=512",
    "model.text_encoder.model_name=openai/clip-vit-base-patch16",
]

# Metrics: nuScenes val, measured with tgrip/val.py on the Hub weights (ckpt.path=hf://...).
HUB_MODELS = {
    "TGRIP-CLIPL14": dict(
        ckpt="checkpoints/TGRIP_visual_CLIPL14.ckpt",
        config="val",
        overrides=[],
        title="TGRIP (CLIP-L/14, long range)",
        description="TGRIP trained with CLIP-L/14 visual embeddings as BEV semantic supervision.",
        setting="long",
        vlm="openai/clip-vit-large-patch14",
        metrics=dict(iou=43.87, vpq=36.73),
    ),
    # Released as TGRIP_visual_CLIPL14_short.ckpt, but its semantic head is 512-dim:
    # it was trained with CLIP-B/16 embeddings.
    "TGRIP-CLIPB16-short": dict(
        ckpt="checkpoints/TGRIP_visual_CLIPL14_short.ckpt",
        config="val_short",
        overrides=CLIP_B16,
        title="TGRIP (CLIP-B/16, short range)",
        description="TGRIP trained with CLIP-B/16 visual embeddings as BEV semantic supervision.",
        setting="short",
        vlm="openai/clip-vit-base-patch16",
        metrics=dict(iou=64.6, vpq=55.96),
    ),
    "TGRIP-CLIPB16": dict(
        ckpt="checkpoints/TGRIP_visual_CLIPB16.ckpt",
        config="val",
        overrides=CLIP_B16,
        title="TGRIP (CLIP-B/16, long range)",
        description="TGRIP trained with CLIP-B/16 visual embeddings as BEV semantic supervision.",
        setting="long",
        vlm="openai/clip-vit-base-patch16",
        metrics=dict(iou=43.79, vpq=36.58),
    ),
    "BEVPredFormer": dict(
        ckpt="checkpoints/BEVPredFormer_scale05.ckpt",
        config="eval_baseline",
        overrides=[],
        title="BEVPredFormer (TGRIP baseline, long range)",
        description=(
            "BEVPredFormer, the baseline of the TGRIP paper: the same network without "
            "the semantic branch."
        ),
        setting="long",
        vlm=None,
        metrics=dict(iou=43.5, vpq=35.65),
    ),
    "BEVPredFormer-short": dict(
        ckpt="checkpoints/BEVPredFormer_scale05_short_range.ckpt",
        config="eval_baseline_short",
        overrides=[],
        title="BEVPredFormer (TGRIP baseline, short range)",
        description=(
            "BEVPredFormer, the baseline of the TGRIP paper: the same network without "
            "the semantic branch."
        ),
        setting="short",
        vlm=None,
        metrics=dict(iou=64.1, vpq=55.37),
    ),
}

SETTINGS = {
    "long": "100 m x 100 m BEV grid at 0.5 m/cell (200 x 200)",
    "short": "30 m x 30 m BEV grid at 0.15 m/cell (200 x 200)",
}

COLLECTION_TITLE = "TGRIP"
# The Hub limits collection descriptions to 150 characters.
COLLECTION_DESC = (
    "TGRIP (Image and Vision Computing): text-guided vehicle instance prediction in BEV. "
    "TGRIP and BEVPredFormer checkpoints on nuScenes."
)


def compose_cfg(config_name, overrides):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name=config_name, overrides=overrides)


def _check_no_local_paths(obj, where="net"):
    """Refuse configs that would publish a local absolute path in config.json."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_local_paths(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_local_paths(v, f"{where}[{i}]")
    elif isinstance(obj, str) and obj.startswith("/"):
        raise ValueError(f"{where} is a local path ({obj}), not publishable")


def build_init_kwargs(cfg):
    kwargs = dict(
        net=OmegaConf.to_container(cfg.model.net, resolve=True),
        grid=OmegaConf.to_container(cfg.data.grid, resolve=True),
        temporal_kwargs=OmegaConf.to_container(cfg.model.temporal_kwargs, resolve=True),
        postproc_kwargs=OmegaConf.to_container(cfg.model.postproc_kwargs, resolve=True),
    )
    _check_no_local_paths(kwargs)
    return kwargs


def render_card(name, spec, init_kwargs, repo_id):
    template = Template((ROOT / "scripts" / "hub_model_card.md").read_text())
    m = spec["metrics"]
    if m is None:
        metrics = "See the [paper](%s) for the results." % PAPER_URL
    else:
        metrics = (
            "| Setting | IoU | VPQ |\n|---|:---:|:---:|\n"
            f"| {spec['setting'].capitalize()} range | {m['iou']:.2f} | {m['vpq']:.2f} |"
        )
    semantic = (
        f"supervised with `{spec['vlm']}` embeddings "
        "(training only; its weights are included but it is not needed at inference)."
        if spec["vlm"]
        else "none (baseline)."
    )
    config = spec["config"]
    extra = "".join(f" {o}" for o in spec["overrides"])
    return template.substitute(
        title=spec["title"],
        description=spec["description"],
        repo_id=repo_id,
        repo_url=REPO_URL,
        paper_url=PAPER_URL,
        setting=SETTINGS[spec["setting"]],
        semantic=semantic,
        nms=init_kwargs["postproc_kwargs"].get("nms_kernel_size"),
        conf=init_kwargs["postproc_kwargs"].get("conf_threshold"),
        metrics=metrics,
        val_cmd=f"uv run tgrip/val.py --config-name {config} ckpt.path=hf://{repo_id}{extra}",
    )


def export(name, spec, out_root, namespace):
    print(f"\n=== {name} ===")
    repo_id = f"{namespace}/{name}"
    cfg = compose_cfg(spec["config"], [f"ckpt.path={spec['ckpt']}", *spec["overrides"]])
    init_kwargs = build_init_kwargs(cfg)

    model = TGRIPModel(**init_kwargs)
    state_dict = torch.load(ROOT / spec["ckpt"], map_location="cpu")["state_dict"]
    net_sd = {k: v for k, v in state_dict.items() if k.startswith("net.")}
    dropped = sorted(k for k in state_dict if not k.startswith("net."))
    model.load_state_dict(net_sd, strict=True)
    print(f"Loaded {len(net_sd)} tensors; dropped non-network keys: {dropped}")

    out_dir = out_root / name
    model.save_pretrained(out_dir)
    (out_dir / "README.md").write_text(render_card(name, spec, init_kwargs, repo_id))

    reloaded = TGRIPModel.from_pretrained(out_dir)
    re_sd = reloaded.state_dict()
    assert set(re_sd) == set(net_sd), "Key mismatch after reload"
    for k, v in net_sd.items():
        assert torch.equal(re_sd[k], v), f"Tensor mismatch after reload: {k}"
    print(f"Verified {len(re_sd)} tensors -> {out_dir}")
    return repo_id, out_dir


def push(repo_id, out_dir, collection_slug):
    from huggingface_hub import HfApi, add_collection_item

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id, folder_path=out_dir, commit_message="Upload TGRIP checkpoint"
    )
    print(f"Pushed https://huggingface.co/{repo_id}")
    if collection_slug:
        add_collection_item(collection_slug, item_id=repo_id, item_type="model", exists_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(HUB_MODELS), choices=list(HUB_MODELS))
    parser.add_argument("--namespace", default="miguelag99")
    parser.add_argument("--out", default=str(ROOT / "logs" / "hub_export"))
    parser.add_argument("--push", action="store_true", help="Upload to the Hub")
    parser.add_argument("--collection", action="store_true", help="Add to the TGRIP collection")
    args = parser.parse_args()

    collection_slug = None
    if args.push and args.collection:
        from huggingface_hub import (
            add_collection_item,
            create_collection,
            update_collection_metadata,
        )

        collection = create_collection(
            title=COLLECTION_TITLE, description=COLLECTION_DESC, exists_ok=True
        )
        collection_slug = collection.slug
        update_collection_metadata(collection_slug, description=COLLECTION_DESC)
        add_collection_item(
            collection_slug, item_id="2607.04812", item_type="paper", exists_ok=True
        )
        print(f"Collection: https://huggingface.co/collections/{collection_slug}")

    for name in args.models:
        repo_id, out_dir = export(name, HUB_MODELS[name], Path(args.out), args.namespace)
        if args.push:
            push(repo_id, out_dir, collection_slug)


if __name__ == "__main__":
    main()
