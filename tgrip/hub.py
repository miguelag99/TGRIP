"""
Hugging Face Hub wrapper for TGRIP networks.

TGRIPModel wraps the network built by Hydra (TGRIPPredictor) and adds
`from_pretrained` / `save_pretrained` / `push_to_hub` through
huggingface_hub's PyTorchModelHubMixin. The resolved Hydra config of the network
is stored in the repo's config.json, so the model is rebuilt without Hydra
composition:

    from tgrip.hub import TGRIPModel
    model = TGRIPModel.from_pretrained("miguelag99/TGRIP-CLIPL14").cuda().eval()
    out = model(imgs, rots, trans, intrins, bev_aug, egoTin_to_seq,
                future_egomotion=future_egomotion)

The network is stored under the `net` attribute, so the safetensors keys
(`net.*`) are the same as in the Lightning checkpoints of PredictionTrainer, and
the Hub weights can also be loaded by tgrip/val.py with ckpt.path=hf://<repo_id>.

The model needs the repo environment (custom CUDA ops: MultiScaleDeformableAttention
and spconv), see the README.
"""

from typing import Any, Dict, Optional

import hydra
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

REPO_URL = "https://github.com/miguelag99/TGRIP"
PAPER_URL = "https://arxiv.org/abs/2607.04812"


class TGRIPModel(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="tgrip",
    repo_url=REPO_URL,
    paper_url=PAPER_URL,
    docs_url=REPO_URL,
    license="mit",
    tags=[
        "autonomous-driving",
        "bev",
        "instance-prediction",
        "motion-prediction",
        "nuscenes",
    ],
):
    """TGRIP / BEVPredFormer network with Hugging Face Hub support.

    Args:
        net: resolved Hydra config of the network (cfg.model.net, with `_target_`).
        grid: BEV grid of the data config (xbound, ybound, zbound).
        temporal_kwargs: past/future sequence configuration of the model.
        postproc_kwargs: instance post-processing parameters (conf_threshold,
            nms_kernel_size) used to evaluate this checkpoint.
    """

    def __init__(
        self,
        net: Dict[str, Any],
        grid: Optional[Dict[str, Any]] = None,
        temporal_kwargs: Optional[Dict[str, Any]] = None,
        postproc_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.net = hydra.utils.instantiate(net)
        self.grid = grid or {}
        self.temporal_kwargs = temporal_kwargs or {}
        self.postproc_kwargs = postproc_kwargs or {}

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)
