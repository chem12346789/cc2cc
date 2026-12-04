from functools import lru_cache

import numpy as np
import opt_einsum as oe
from numba import get_num_threads, njit, prange, set_num_threads
from pyscf import lib


_einsum_backend = "numpy"


def set_einsum_device(device):
    """Select the process-wide backend for NumPy reference contractions."""
    global _einsum_backend
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported einsum device: {device}")
    if device == "cuda":
        import torch

        torch.cuda.current_device()
    _einsum_backend = "torch" if device == "cuda" else "numpy"


@lru_cache(maxsize=128)
def _contract_expression(subscripts, shapes):
    return oe.contract_expression(
        subscripts,
        *shapes,
        optimize="optimal",
        use_blas=True,
    )


def parallel_einsum(subscripts, *tensors):
    """Contract NumPy arrays on the selected device and return NumPy results.

    Only plans are cached, never input arrays or results. The PyTorch backend
    transfers inputs to the current CUDA device and results back to the CPU.
    CUDA dtype and operation support follow PyTorch.
    """
    shapes = tuple(tensor.shape for tensor in tensors)
    expression = _contract_expression(subscripts, shapes)
    if _einsum_backend == "torch":
        import torch

        # PyTorch contractions require a common dtype.
        dtype = np.result_type(
            *(
                torch.empty((), dtype=tensor.dtype, device=torch.device("cpu"))
                .numpy()
                .dtype
                if isinstance(tensor, torch.Tensor)
                else tensor.dtype
                for tensor in tensors
            )
        )
        torch_dtype = (
            torch.float64
            if dtype == np.float64
            else torch.as_tensor(
                np.empty((), dtype=dtype), device=torch.device("cpu")
            ).dtype
        )
        device = torch.device("cuda", torch.cuda.current_device())
        torch_tensors = []
        for tensor in tensors:
            # PyTorch cannot represent negative strides.
            if not isinstance(tensor, torch.Tensor) and any(
                stride < 0 for stride in tensor.strides
            ):
                tensor = tensor.copy()
            if isinstance(tensor, np.ndarray) and not tensor.dtype.isnative:
                tensor = tensor.astype(tensor.dtype.newbyteorder("="), copy=False)
            if (
                not isinstance(tensor, torch.Tensor)
                and hasattr(tensor, "__cuda_array_interface__")
                and hasattr(tensor, "__dlpack__")
            ):
                # DLPack synchronizes external producer streams.
                tensor = torch.from_dlpack(tensor).to(dtype=torch_dtype, device=device)
            else:
                tensor = torch.as_tensor(tensor, dtype=torch_dtype, device=device)
            torch_tensors.append(tensor)
        return expression(*torch_tensors, backend="torch").cpu().numpy()
    return expression(*tensors, backend="numpy")


@njit(parallel=True, cache=False)
def _accumulate_w(out, source, scale, subtract):
    n0, n1, n2, n3, n4, n5 = out.shape
    for row in prange(n0 * n1 * n2):
        i = row // (n1 * n2)
        j = (row // n2) % n1
        k = row % n2
        for a in range(n3):
            for b in range(n4):
                for c in range(n5):
                    value = source[i, j, k, a, b, c]
                    if scale is not None:
                        value = value * scale
                    if subtract:
                        out[i, j, k, a, b, c] -= value
                    else:
                        out[i, j, k, a, b, c] += value


def _parallel_accumulate_w(out, source, scale, subtract):
    # Follow the destination's physical layout without copying either operand.
    axes = tuple(sorted(range(6), key=lambda axis: abs(out.strides[axis]), reverse=True))
    threads = get_num_threads()
    set_num_threads(min(threads, lib.num_threads()))
    try:
        _accumulate_w(out.transpose(axes), source.transpose(axes), scale, subtract)
    finally:
        set_num_threads(threads)


def w_einsum(
    subscripts, *tensors,
    out=None, scale=None, subtract=False,
):
    """Contract on the selected device and fuse W scaling/accumulation on CPU."""
    result = parallel_einsum(subscripts, *tensors)
    if scale is not None and out is None:
        scaled = result * scale
        del result
        result = scaled
        del scaled
    if out is not None:
        _parallel_accumulate_w(out, result, scale, subtract)
        del result
        result = out
    return result
