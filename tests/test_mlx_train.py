"""MLX trainer checks (skipped where MLX is not installed)."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")

from finetune.mlx_train import PAD_MULTIPLE, lr_schedule, make_loss, to_batch  # noqa: E402


def tiny_model():
    from mlx_lm.models import llama

    args = llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2,
                           intermediate_size=64, num_attention_heads=4, rms_norm_eps=1e-5,
                           vocab_size=101, num_key_value_heads=4, tie_word_embeddings=True)
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


def example():
    ids = [(7 * i) % 100 + 1 for i in range(50)]
    positions = list(range(10, 20)) + list(range(35, 49))  # two answers in one conversation
    return {"ids": ids, "positions": positions}


def test_to_batch_pads_to_fixed_sizes():
    inputs, positions, targets, weights = to_batch(example(), pad_id=0)
    assert inputs.shape == (1, PAD_MULTIPLE) and positions.shape == (PAD_MULTIPLE,)
    assert weights.sum().item() == 24
    assert targets[0, 0].item() == example()["ids"][11]


def test_answer_only_loss_matches_full_loss():
    model, ex = tiny_model(), example()
    ours = make_loss(model)(model, *to_batch(ex, pad_id=0))
    ids = mx.array([ex["ids"][:-1]])
    targets = mx.array([ex["ids"][1:]])
    mask = mx.zeros(targets.shape)
    mask[0, mx.array(ex["positions"])] = 1
    ce = nn.losses.cross_entropy(model(ids).astype(mx.float32), targets) * mask
    assert abs(ours.item() - (ce.sum() / mask.sum()).item()) < 1e-5


def test_lr_schedule_warms_up_then_decays():
    sched = lr_schedule(1e-3, total_steps=100, warmup_ratio=0.1, kind="cosine")
    assert sched(0).item() == 0
    assert abs(sched(10).item() - 1e-3) < 1e-9
    assert sched(99).item() < 1e-5
