# TGRIP Changelog

- **v1.2.0** (December 2026)
  - Checkpoints published on the Hugging Face Hub (safetensors), one repo per model.
  - Added `tgrip.hub.TGRIPModel` (`PyTorchModelHubMixin`): `from_pretrained` builds the
    network from the `config.json` of the Hub repo, without Hydra.
  - `ckpt.path` accepts `hf://<repo_id>[@<revision>]` and local `.safetensors` files.
  - Added `scripts/export_to_hub.py` to export, verify and upload the checkpoints.
  - `TGRIP_visual_CLIPL14_short.ckpt` was trained with CLIP-B/16 embeddings; it is
    published as `TGRIP-CLIPB16-short`.
  - Security: `TGRIPModel.from_pretrained` only builds an allow-list of TGRIP classes from
    the repo's `config.json`, and `sa_mode` / `attn_type` are no longer evaluated. Before,
    an untrusted Hub repo could run arbitrary code when loaded. Only installs from `main`
    were affected, no tagged release. Reported by Naman Devnani
    ([GHSA-wm87-3r8r-2fjp](https://github.com/miguelag99/TGRIP/security/advisories/GHSA-wm87-3r8r-2fjp)).

- **v1.1.0** (September 2026)
  - Fixed the view transform loop, which never fed a layer's output into the next
    one. Only the last layer reached the output, so the released weights are a
    single-layer BEVFormer and `n_layers` is now `1`.
  - Removed three sources of parameters that never received a gradient: the
    discarded view transform layers, the unused EfficientViT stage, and the sparse
    encoder projection shortcuts. DDP no longer needs `find_unused_parameters`.
  - Added `scripts/migrate_checkpoint.py` to convert pre-v1.1.0 checkpoints, and
    `tests/test_unused_parameters.py` to guard against new dead branches.
  - Checkpoints are now published as GitHub release assets and default to CLIP-L/14.

- **v1.0.0** (March 2026)
  - Initial release.
