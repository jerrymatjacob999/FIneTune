"""The server launcher keeps MLX from probing for MPI (which aborts with Anaconda's MPICH)."""

import pytest

mx = pytest.importorskip("mlx.core")

from finetune import mlx_serve  # noqa: E402


def test_server_start_up_never_probes_every_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mx.distributed, "init", lambda strict=False, backend="any": calls.append(backend)
    )
    mlx_serve.single_machine()
    mx.distributed.init()  # what the mlx-lm server calls
    mx.distributed.init(backend="mpi")  # an explicit choice is kept
    mlx_serve.single_machine()  # a second call doesn't wrap twice
    mx.distributed.init()
    assert calls == ["ring", "mpi", "ring"]


def test_single_machine_group():
    mlx_serve.single_machine()
    assert mx.distributed.init().size() == 1
