"""Runs a real fine-tuning for a few steps on the CPU, with a tiny random model from the Hugging Face hub.

Opt-in: `pytest --run-slow`. It needs the `train` extra and a network connection for the first download.
"""

import json

import pytest

from mctrain.cli import main
from tracebuilder import simple_session

TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"


@pytest.mark.slow
def test_a_few_steps_on_a_tiny_model_write_a_trained_adapter(tmp_path, capsys):
  pytest.importorskip("torch")
  pytest.importorskip("peft")
  from safetensors.torch import load_file

  for day in range(1, 9):
    simple_session(tmp_path / "traces", f"202701{day:02d}-080000-{day:04x}", steps=3)
  # One session with a conversation far longer than the others, to be dropped rather than cut.
  simple_session(tmp_path / "traces", "20270120-080000-00ff", steps=40)
  data = tmp_path / "data"
  assert (
    main(["export", str(tmp_path / "traces"), "--out", str(data), "--val-fraction", "0.25", "--seed", "3"])
    == 0
  )

  config = tmp_path / "config.toml"
  config.write_text(
    f"""
[model]
base = "{TINY_MODEL}"
device = "cpu"

[data]
train = "{data / "train.jsonl"}"
validation = "{data / "validation.jsonl"}"
max_seq_length = 1024

[lora]
r = 4
alpha = 8

[training]
learning_rate = 1e-3
gradient_accumulation = 2
logging_steps = 1
max_steps = 3

[output]
dir = "{tmp_path / "run"}"
"""
  )
  assert main(["train", "--config", str(config)]) == 0
  capsys.readouterr()

  run = json.loads((tmp_path / "run" / "run.json").read_text())
  train = run["data"]["train"]
  assert train["droppedTooLong"] > 0 and train["used"] + train["droppedTooLong"] == train["examples"]
  assert train["tokens"]["max"] <= 1024 < train["longestDropped"]
  assert 0 < train["tokens"]["supervisedMean"] < train["tokens"]["mean"]
  assert train["boundaryFallback"] == 0
  assert len(train["sha256"]) == 64
  assert run["chatTemplate"] == "model" and run["device"] == "cpu" and run["fourBit"] is False
  assert run["training"]["steps"] == 3 and run["training"]["loss"] > 0
  assert len(run["training"]["log"]) == 3
  assert run["evaluation"]["lossBefore"] > 0 and run["evaluation"]["lossAfter"] > 0
  assert 0 < run["parameters"]["trainable"] < run["parameters"]["total"]
  assert {"torch", "transformers", "peft", "python"} <= set(run["versions"])
  assert run["config"]["model"]["base"] == TINY_MODEL

  adapter = tmp_path / "run" / "adapter"
  assert json.loads((adapter / "adapter_config.json").read_text())["r"] == 4
  assert (adapter / "chat_template.jinja").exists() or (adapter / "tokenizer_config.json").exists()
  # A LoRA adapter starts with its B matrices at zero. Any other value there was put by training.
  weights = load_file(adapter / "adapter_model.safetensors")
  b_matrices = [tensor for name, tensor in weights.items() if "lora_B" in name]
  assert b_matrices and any(bool(tensor.abs().sum() > 0) for tensor in b_matrices)

  # The adapter can be served as it is: the base model with the adapter merged in answers a request.
  from mctrain.serve import complete, load_generator

  generate = load_generator(TINY_MODEL, str(adapter), device="cpu", log=lambda _: None)
  tools = [{"type": "function", "function": {"name": "wave", "parameters": {"type": "object"}}}]
  answer = complete(
    {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "max_tokens": 8}, generate, "run"
  )
  assert answer["usage"]["prompt_tokens"] > 0 and 0 < answer["usage"]["completion_tokens"] <= 8
  assert isinstance(answer["choices"][0]["message"]["content"], str)


@pytest.mark.slow
def test_the_builtin_chat_template_trains_and_is_saved_with_the_adapter(tmp_path, capsys):
  pytest.importorskip("torch")
  pytest.importorskip("peft")
  for day in range(1, 4):
    simple_session(tmp_path / "traces", f"202701{day:02d}-080000-{day:04x}", steps=2)
  data = tmp_path / "data"
  assert main(["export", str(tmp_path / "traces"), "--out", str(data), "--val-fraction", "0"]) == 0
  config = tmp_path / "config.toml"
  config.write_text(
    f"""
[model]
base = "{TINY_MODEL}"
device = "cpu"
chat_template = "builtin"

[data]
train = "{data / "train.jsonl"}"

[training]
gradient_accumulation = 1
max_steps = 1

[output]
dir = "{tmp_path / "run"}"
"""
  )
  assert main(["train", "--config", str(config)]) == 0
  capsys.readouterr()

  run = json.loads((tmp_path / "run" / "run.json").read_text())
  assert run["chatTemplate"] == "mctrain-builtin"
  assert run["data"]["train"]["used"] == 6 and run["data"]["train"]["boundaryFallback"] == 0
  assert "validation" not in run["data"] and run["evaluation"] == {}
  saved = (tmp_path / "run" / "adapter" / "chat_template.jinja").read_text()
  assert "<tool_call>" in saved and "<tools>" in saved
