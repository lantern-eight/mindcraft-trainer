"""The training configuration: a TOML file with every setting of a run.

Everything that depends on the base model is here, so trying another base model means changing the file and
nothing else.
"""

import copy
import tomllib
from pathlib import Path

DEFAULTS = {
  "model": {
    # A Hugging Face model ID or a local folder.
    "base": "",
    # "auto" loads in 4-bit when a CUDA GPU and bitsandbytes are there. true demands it, false forbids it.
    "load_in_4bit": "auto",
    # "auto" is bfloat16 on CUDA and float32 elsewhere. Or "float32", "float16", "bfloat16".
    "dtype": "auto",
    # "auto" picks CUDA, then Apple MPS, then the CPU. "cpu" forces the CPU.
    "device": "auto",
    # A Jinja file to use in place of the model's own chat template, or "builtin" for mctrain's plain one.
    # A model with no template of its own gets the plain one.
    "chat_template": "",
    # Extra variables for the chat template, such as { enable_thinking = false }.
    "template_options": {},
  },
  "data": {
    "train": "",
    "validation": "",
    # In tokens. A longer example is dropped whole and counted, never cut.
    "max_seq_length": 8192,
  },
  "lora": {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    # "all-linear", or a list of module names such as ["q_proj", "v_proj"].
    "target_modules": "all-linear",
  },
  "training": {
    "learning_rate": 1e-4,
    "epochs": 1.0,
    "batch_size": 1,
    "gradient_accumulation": 16,
    # The share of steps over which the learning rate climbs from 0.
    "warmup": 0.03,
    "scheduler": "cosine",
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "gradient_checkpointing": True,
    "seed": 0,
    "logging_steps": 10,
    # Above 0, stop after this many optimizer steps whatever `epochs` says.
    "max_steps": -1,
  },
  "output": {"dir": "out/run"},
}

# Settings whose value may be of more than one type.
FREE_FORM = {("model", "load_in_4bit"), ("model", "template_options"), ("lora", "target_modules")}


def load_config(path, overrides=None):
  """Reads a configuration file over the defaults and checks it.

  `overrides` is `{(section, key): value}` from the command line; a None value is ignored.
  """
  with Path(path).open("rb") as handle:
    try:
      given = tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
      raise ValueError(f"{path}: {error}") from None
  config = copy.deepcopy(DEFAULTS)
  for section, values in given.items():
    if section not in config or not isinstance(values, dict):
      raise ValueError(f"{path}: unknown section [{section}]; the sections are {', '.join(config)}")
    for key, value in values.items():
      if key not in config[section]:
        raise ValueError(
          f"{path}: unknown setting {section}.{key}; [{section}] has {', '.join(config[section])}"
        )
      config[section][key] = _checked(section, key, value, path)
  for (section, key), value in (overrides or {}).items():
    if value is not None:
      config[section][key] = value
  return validate(config, path)


def _checked(section, key, value, path):
  default = DEFAULTS[section][key]
  if (section, key) in FREE_FORM:
    return value
  if isinstance(default, bool):
    ok = isinstance(value, bool)
  elif isinstance(default, int):
    ok = isinstance(value, int) and not isinstance(value, bool)
  elif isinstance(default, float):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
  else:
    ok = isinstance(value, type(default))
  if not ok:
    raise ValueError(f"{path}: {section}.{key} must be {type(default).__name__}, not {value!r}")
  return float(value) if isinstance(default, float) else value


def validate(config, path="the configuration"):
  model, data, lora, training = config["model"], config["data"], config["lora"], config["training"]
  if not model["base"]:
    raise ValueError(f"{path}: model.base is not set")
  if not data["train"]:
    raise ValueError(f"{path}: data.train is not set")
  if model["load_in_4bit"] not in ("auto", True, False):
    raise ValueError(f'{path}: model.load_in_4bit must be "auto", true or false')
  if model["dtype"] not in ("auto", "float32", "float16", "bfloat16"):
    raise ValueError(f'{path}: model.dtype must be "auto", "float32", "float16" or "bfloat16"')
  if model["device"] not in ("auto", "cpu"):
    raise ValueError(f'{path}: model.device must be "auto" or "cpu"')
  if not isinstance(model["template_options"], dict):
    raise ValueError(f"{path}: model.template_options must be a table")
  targets = lora["target_modules"]
  if not (
    isinstance(targets, str) or (isinstance(targets, list) and all(isinstance(t, str) for t in targets))
  ):
    raise ValueError(f"{path}: lora.target_modules must be a string or a list of strings")
  for section, key in (
    ("data", "max_seq_length"),
    ("lora", "r"),
    ("lora", "alpha"),
    ("training", "batch_size"),
    ("training", "gradient_accumulation"),
    ("training", "logging_steps"),
  ):
    if config[section][key] < 1:
      raise ValueError(f"{path}: {section}.{key} must be at least 1")
  if not 0 <= training["warmup"] < 1:
    raise ValueError(f"{path}: training.warmup is a share of the steps, at least 0 and below 1")
  if training["learning_rate"] <= 0 or training["epochs"] <= 0:
    raise ValueError(f"{path}: training.learning_rate and training.epochs must be above 0")
  return config
