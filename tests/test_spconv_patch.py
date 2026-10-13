import warnings

import spconv.pytorch as spconv
import spconv.pytorch.core as spconv_core
import torch

import tgrip.models  # noqa: F401  applies the patch the same way training does
from tgrip.utils.spconv_patch import scatter_nd


def _random_sparse_tensor(batch=2, spatial=(8, 6), channels=4, n_active=20):
    flat = torch.randperm(batch * spatial[0] * spatial[1])[:n_active]
    b, rem = flat // (spatial[0] * spatial[1]), flat % (spatial[0] * spatial[1])
    indices = torch.stack([b, rem // spatial[1], rem % spatial[1]], dim=1).int()
    features = torch.randn(n_active, channels)
    return spconv.SparseConvTensor(features, indices, list(spatial), batch), features, indices


def test_networks_import_installs_patch():
    # Networks call .dense() on BEV queries; they must get the tuple-indexed version.
    assert spconv_core.scatter_nd is scatter_nd


def test_dense_places_each_feature_at_its_voxel():
    # A mis-indexed scatter would put BEV features in the wrong cells, corrupting predictions.
    sp, features, indices = _random_sparse_tensor()
    dense = sp.dense()  # (B, C, H, W)

    expected = torch.zeros_like(dense)
    for f, (b, y, x) in zip(features, indices.long()):
        expected[b, :, y, x] = f
    torch.testing.assert_close(dense, expected)


def test_dense_emits_no_indexing_deprecation_warning():
    sp, _, _ = _random_sparse_tensor()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Using a non-tuple sequence")
        sp.dense()
