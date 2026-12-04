import glob
import os

import torch

from tests import check


class _Scale(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 + 1.0


def test_reuse_compiles_where_no_reusable_build_is(monkeypatch, tmp_path) -> None:
    """A build without reuse leaves no post-schedule SDFG to reuse: a compile asking for reuse compiles anew there,
    and a later one reuses what it left."""
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    x = torch.randn(4, 8)
    check(_Scale(), x)

    def compile_with_reuse() -> int:
        torch._dynamo.reset()
        check(_Scale(), x, options={"reuse_binaries": True})
        (library,) = glob.glob(f"{tmp_path}/*/lib*.so")
        return os.stat(library).st_mtime_ns

    built = compile_with_reuse()
    assert compile_with_reuse() == built
