"""Custom PyTorch operators that docc lowers to dedicated library nodes."""

import torch


@torch.library.custom_op("docc::dft", mutates_args=())
def dft(x: torch.Tensor) -> torch.Tensor:
    """Batched, unnormalized forward DFT of complex data stored as real tensors.

    ``x`` has shape ``[..., L, 2]``: the last dimension holds (real, imaginary)
    pairs and the transform runs along dimension ``-2``. The result has the
    same shape and dtype. Equivalent to ``torch.fft.fft(..., dim=-1)`` on the
    complex view, but expressible without complex dtypes so that docc can lower
    it to its ``ml::DFT`` library node.
    """
    if x.dim() < 2 or x.shape[-1] != 2:
        raise ValueError(f"docc::dft expects shape [..., L, 2] but got {tuple(x.shape)}")
    spectrum = torch.fft.fft(torch.view_as_complex(x.float().contiguous()), dim=-1)
    return torch.view_as_real(spectrum).to(x.dtype)


@dft.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)
