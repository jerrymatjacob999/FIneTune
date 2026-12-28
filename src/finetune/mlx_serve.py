"""Run mlx-lm's OpenAI-compatible server on this one machine.

    python -m finetune.mlx_serve --model MODEL --adapter-path ADAPTER --port 8090

Takes the same options as ``python -m mlx_lm server``. The difference: at start-up that
server asks MLX for a multi-machine group (``mx.distributed.init()``), and MLX then probes for
an MPI library. If it finds one MLX doesn't support, such as the MPICH that Anaconda installs,
the process aborts. Here the group is always looked for with the ``ring`` backend, which
needs no MPI and, unless it was set up for several machines (``MLX_HOSTFILE``), gives the
single-machine group, so the server runs as it would on any Mac.
"""

from __future__ import annotations

import sys


def single_machine() -> None:
    """Make ``mx.distributed.init()`` use the ring backend instead of probing every backend."""
    import mlx.core as mx

    original = mx.distributed.init
    if getattr(original, "_single_machine", False):
        return

    def init(strict: bool = False, backend: str = "any", **kwargs):
        return original(strict=strict, backend="ring" if backend == "any" else backend, **kwargs)

    init._single_machine = True
    mx.distributed.init = init


def main(argv: list[str] | None = None) -> None:
    single_machine()
    from mlx_lm import server

    sys.argv = ["mlx_lm.server", *(sys.argv[1:] if argv is None else argv)]
    server.main()


if __name__ == "__main__":
    main()
