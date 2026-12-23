import builtins
import json

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pathlib import Path
from safetensors.torch import save_file

from tgrip.hub import TGRIPModel, _check_net_config
from tgrip.models.view_transform import DefAttnVT

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")
PREDICTOR = "tgrip.models.predictor.TGRIPPredictor"


@pytest.fixture
def calls():
    """Records calls made by a payload that manages to run."""
    builtins._tgrip_calls = []
    yield builtins._tgrip_calls
    del builtins._tgrip_calls


@pytest.mark.parametrize(
    "net",
    [
        {"_target_": "builtins._tgrip_calls.append", "_args_": ["ran"]},
        {"_target_": PREDICTOR, "heads": {"_target_": "builtins._tgrip_calls.append"}},
        {"_target_": PREDICTOR, "heads": [{"a": [{"_target_": "os.getcwd"}]}]},
        {"_target_": PREDICTOR + "x"},
        {"_target_": "${oc.env:HOME}"},
        {"_target_": PREDICTOR, "_args_": [1]},
        {"_target_": PREDICTOR, "in_c": "${oc.env:HOME}"},
        {"_target_": "tgrip.models.img_encoder.EfficientVit", "version": "hf-hub:a/b"},
        {
            "_target_": "tgrip.models.view_transform.attention.DefAttnVT",
            "sa_mode": "_tgrip_calls.append('ran')",
        },
        {"no_target": 1},
        "os.getcwd",
    ],
)
def test_from_pretrained_rejects_untrusted_config(tmp_path, calls, net):
    # config.json is written by the author of the Hub repo: loading it must not run code.
    (tmp_path / "config.json").write_text(json.dumps({"net": net}))
    save_file({"x": torch.zeros(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        TGRIPModel.from_pretrained(tmp_path)
    assert calls == []


def test_sa_mode_is_not_evaluated(calls):
    with pytest.raises(ValueError):
        DefAttnVT({}, {}, n_layers=1, sa_mode="_tgrip_calls.append('ran') or dict")
    assert calls == []


@pytest.mark.parametrize("name", ["val", "val_short", "eval_baseline", "eval_baseline_short"])
def test_released_configs_are_allowed(name):
    # The configs exported by scripts/export_to_hub.py must keep loading.
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(config_name=name, overrides=["ckpt.path=null"])
    _check_net_config(OmegaConf.to_container(cfg.model.net, resolve=True))
