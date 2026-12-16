import pytest

from mctrain.cli import main
from mctrain.trainconfig import DEFAULTS, load_config

MINIMAL = '[model]\nbase = "some/model"\n[data]\ntrain = "train.jsonl"\n'


def write(tmp_path, text):
  path = tmp_path / "config.toml"
  path.write_text(text)
  return path


def test_a_minimal_file_gets_the_defaults(tmp_path):
  config = load_config(write(tmp_path, MINIMAL))
  assert config["model"]["base"] == "some/model"
  assert config["model"]["load_in_4bit"] == "auto"
  assert config["lora"] == {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"}
  assert config["training"]["batch_size"] == 1 and config["training"]["gradient_checkpointing"] is True
  assert DEFAULTS["model"]["base"] == ""


def test_the_base_model_and_everything_else_come_from_the_file(tmp_path):
  text = MINIMAL.replace("some/model", "another/model") + (
    '[lora]\nr = 8\ntarget_modules = ["q_proj", "v_proj"]\n'
    "[training]\nlearning_rate = 2e-5\nepochs = 2\n"
    "[model.template_options]\nenable_thinking = false\n"
  )
  config = load_config(
    write(tmp_path, text), {("output", "dir"): "elsewhere", ("training", "max_steps"): None}
  )
  assert config["model"]["base"] == "another/model"
  assert config["model"]["template_options"] == {"enable_thinking": False}
  assert config["lora"]["r"] == 8 and config["lora"]["target_modules"] == ["q_proj", "v_proj"]
  assert config["training"]["learning_rate"] == 2e-5 and config["training"]["epochs"] == 2.0
  assert config["output"]["dir"] == "elsewhere" and config["training"]["max_steps"] == -1


@pytest.mark.parametrize(
  ("text", "message"),
  [
    ("[data]\ntrain = 'x'\n", "model.base is not set"),
    ("[model]\nbase = 'x'\n", "data.train is not set"),
    (MINIMAL + "[lora]\nrank = 8\n", "unknown setting lora.rank"),
    (MINIMAL + "[optimizer]\nname = 'adam'\n", r"unknown section \[optimizer\]"),
    (MINIMAL + "[training]\nbatch_size = '4'\n", "training.batch_size must be int"),
    (MINIMAL + "[training]\ngradient_checkpointing = 1\n", "must be bool"),
    (MINIMAL + "[training]\nwarmup = 1.5\n", "training.warmup"),
    (MINIMAL + "max_seq_length = 0\n", "data.max_seq_length must be at least 1"),
    (MINIMAL + "[data]\nmax_seq_length = 4096\n", "config.toml: .*twice"),
    (MINIMAL.replace('"some/model"', '"x"\ndtype = "int8"'), "model.dtype"),
    (MINIMAL.replace('"some/model"', '"x"\nload_in_4bit = "yes"'), "model.load_in_4bit"),
    (MINIMAL + "[lora]\ntarget_modules = 3\n", "lora.target_modules"),
  ],
)
def test_mistakes_in_the_file_are_named(tmp_path, text, message):
  with pytest.raises(ValueError, match=message):
    load_config(write(tmp_path, text))


def test_the_example_configuration_is_valid():
  config = load_config("configs/train.example.toml")
  assert config["model"]["base"] and config["data"]["train"]


def test_the_train_command_reports_a_bad_configuration(tmp_path, capsys):
  assert main(["train", "--config", str(write(tmp_path, "[model]\n"))]) == 1
  assert "model.base is not set" in capsys.readouterr().err
