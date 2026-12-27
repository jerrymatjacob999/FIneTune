import pytest

from finetune.config import apply_overrides, load_config


def test_load_default_config():
    cfg = load_config("configs/default.yaml")
    assert cfg["model"]["name_or_path"]
    assert cfg["lora"]["r"] > 0
    assert cfg["data"]["train_file"] == "data/sample.jsonl"


def test_overrides_parse_types():
    cfg = apply_overrides(
        {"training": {"num_train_epochs": 3}},
        [
            "training.num_train_epochs=1",
            "training.bf16=true",
            "lora.target_modules=[q_proj, v_proj]",
        ],
    )
    assert cfg["training"]["num_train_epochs"] == 1
    assert cfg["training"]["bf16"] is True
    assert cfg["lora"]["target_modules"] == ["q_proj", "v_proj"]


def test_overrides_do_not_mutate_input():
    original = {"a": {"b": 1}}
    apply_overrides(original, ["a.b=2"])
    assert original["a"]["b"] == 1


def test_bad_override_raises():
    with pytest.raises(ValueError):
        apply_overrides({}, ["no_equals_sign"])


def test_yaml_no_is_a_strategy_name():
    pytest.importorskip("transformers")
    from finetune.train import build_training_args

    args = build_training_args({"output_dir": "/tmp/x", "save_strategy": False,
                                "eval_strategy": False, "report_to": "none"})
    assert str(args.save_strategy).lower().endswith("no")
