"""Patch spconv's scatter_nd to index with a tuple instead of a list.

spconv 2.3.8 indexes with a list of tensors (`ret[slices]`), which PyTorch deprecates
and will reinterpret as a single tensor index, silently changing SparseConvTensor.dense().
"""
import spconv.pytorch.core as _spconv_core
import torch


def scatter_nd(indices, updates, shape):
    ret = torch.zeros(*shape, dtype=updates.dtype, device=updates.device)
    ndim = indices.shape[-1]
    output_shape = list(indices.shape[:-1]) + shape[ndim:]
    flatted_indices = indices.view(-1, ndim)
    slices = tuple(flatted_indices[:, i] for i in range(ndim)) + (Ellipsis,)
    ret[slices] = updates.view(*output_shape)
    return ret


_spconv_core.scatter_nd = scatter_nd
