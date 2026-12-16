"""`mctrain train`: QLoRA fine-tuning from an exported dataset.

Uses Hugging Face transformers and peft, with bitsandbytes for 4-bit loading on CUDA. Those are imported
inside the functions that need them, so the rest of the package runs without them. Written against
transformers 5.27 and peft 0.22.
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .encode import IGNORE, encode_dataset, template_problems
from .export import read_examples

LIBRARIES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "tokenizers", "safetensors")

INSTALL_HINT = "mctrain train needs the training libraries: pip install 'mindcraft-trainer[train]'"

# The value of `model.chat_template` that asks for the template below.
BUILTIN = "builtin"

# A chat template for a base model that has none, or whose own cannot write tools. It writes the tools as
# JSON before the conversation, each turn between tags naming its role, and a tool call as JSON in
# <tool_call> tags. A model served after training must be given the same template; it is saved with the
# adapter's tokenizer.
FALLBACK_TEMPLATE = r"""
{%- if tools %}
{{- '<tools>\n' }}
{%- for tool in tools %}
{{- (tool | tojson) + '\n' }}
{%- endfor %}
{{- '</tools>\n' }}
{%- endif %}
{%- for message in messages %}
{{- '<' + message.role + '>\n' }}
{%- if message.content is string and message.content %}
{{- message.content + '\n' }}
{%- endif %}
{%- for call in message.tool_calls or [] %}
{%- set shown = {'name': call.function.name, 'arguments': call.function.arguments} %}
{{- '<tool_call>' + (shown | tojson) + '</tool_call>\n' }}
{%- endfor %}
{{- '</' + message.role + '>' }}
{%- if message.role == 'assistant' and eos_token %}
{{- eos_token }}
{%- endif %}
{{- '\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<assistant>\n' }}
{%- endif %}
"""


def versions():
  """The installed version of each library a run depends on, for `run.json`."""
  found = {"python": platform.python_version(), "mctrain": __version__}
  for name in LIBRARIES:
    try:
      found[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      pass
  return found


def file_sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def pick_device(setting, torch):
  if setting == "cpu":
    return "cpu"
  if torch.cuda.is_available():
    return "cuda"
  if torch.backends.mps.is_available():
    return "mps"
  return "cpu"


def pick_four_bit(setting, device):
  """Whether to load the base model in 4-bit. Raises when it was demanded and cannot be done."""
  available = device == "cuda" and importlib.util.find_spec("bitsandbytes") is not None
  if setting is True and not available:
    raise ValueError("model.load_in_4bit is true, which needs a CUDA GPU and the bitsandbytes package")
  return available if setting == "auto" else bool(setting)


def pick_dtype(setting, device, torch):
  if setting == "auto":
    return torch.bfloat16 if device == "cuda" else torch.float32
  return getattr(torch, setting)


def load_tokenizer(model_config):
  """The base model's tokenizer with the chat template a run uses, and where that template came from."""
  from transformers import AutoTokenizer

  tokenizer = AutoTokenizer.from_pretrained(model_config["base"])
  source = "model"
  if model_config["chat_template"] == BUILTIN:
    tokenizer.chat_template = FALLBACK_TEMPLATE
    source = "mctrain-builtin"
  elif model_config["chat_template"]:
    tokenizer.chat_template = Path(model_config["chat_template"]).read_text(encoding="utf-8")
    source = "file"
  elif not tokenizer.chat_template:
    tokenizer.chat_template = FALLBACK_TEMPLATE
    source = "mctrain-builtin"
  if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
  return tokenizer, source


def load_model(config, device, four_bit, torch):
  """The base model with a fresh LoRA adapter on it."""
  from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
  from transformers import AutoModelForCausalLM

  model_config, lora, training = config["model"], config["lora"], config["training"]
  if four_bit:
    from transformers import BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
      model_config["base"], quantization_config=quantization, device_map={"": 0}
    )
    model = prepare_model_for_kbit_training(
      model, use_gradient_checkpointing=training["gradient_checkpointing"]
    )
  else:
    dtype = pick_dtype(model_config["dtype"], device, torch)
    model = AutoModelForCausalLM.from_pretrained(model_config["base"], dtype=dtype)
  # The cache of past keys and values is for generating, and does not go with activation checkpointing.
  model.config.use_cache = False
  adapter = LoraConfig(
    r=lora["r"],
    lora_alpha=lora["alpha"],
    lora_dropout=lora["dropout"],
    target_modules=lora["target_modules"],
    bias="none",
    task_type="CAUSAL_LM",
  )
  return get_peft_model(model, adapter)


def make_collator(pad_token_id, torch):
  """Pads a batch on the right. Padding is masked from attention and from the loss."""

  def collate(batch):
    longest = max(len(item["input_ids"]) for item in batch)
    input_ids, attention, labels = [], [], []
    for item in batch:
      pad = longest - len(item["input_ids"])
      input_ids.append(item["input_ids"] + [pad_token_id] * pad)
      attention.append([1] * len(item["input_ids"]) + [0] * pad)
      labels.append(item["labels"] + [IGNORE] * pad)
    return {
      "input_ids": torch.tensor(input_ids, dtype=torch.long),
      "attention_mask": torch.tensor(attention, dtype=torch.long),
      "labels": torch.tensor(labels, dtype=torch.long),
    }

  return collate


def as_rows(encoded):
  return [{"input_ids": item.input_ids, "labels": item.labels} for item in encoded]


def prepare_data(config, tokenizer, log):
  """Reads and encodes the datasets. Returns the encoded splits and what `run.json` says about them."""
  data = config["data"]
  options = config["model"]["template_options"]
  encoded, described = {}, {}
  for split in ("train", "validation"):
    path = data[split]
    if not path:
      continue
    examples = read_examples(path)
    problems = template_problems(tokenizer, examples, options)
    if problems:
      raise ValueError(
        f"the chat template of {config['model']['base']} cannot express {path}: {'; '.join(problems)}. "
        f'Set model.chat_template to a Jinja file that can, or to "{BUILTIN}" for mctrain\'s plain template'
      )
    encoded[split], counts = encode_dataset(tokenizer, examples, data["max_seq_length"], options)
    described[split] = {"file": str(path), "sha256": file_sha256(path), **counts}
    tokens = counts["tokens"]
    log(
      f"{split}: {counts['used']} of {counts['examples']} examples; tokens per example: "
      f"mean {tokens['mean']}, max {tokens['max']}; "
      f"the loss is taken on {tokens['supervisedMean']} of them on average"
    )
    if counts["droppedTooLong"]:
      log(
        f"{split}: dropped {counts['droppedTooLong']} examples longer than data.max_seq_length "
        f"({data['max_seq_length']} tokens); the longest has {counts['longestDropped']}"
      )
    if counts["boundaryFallback"]:
      log(
        f"{split}: for {counts['boundaryFallback']} examples the chat template opened the reply in another "
        "way than it opens a new assistant turn; the reply was taken to start where the two differ"
      )
  if not encoded.get("train"):
    raise ValueError("no training example fits data.max_seq_length")
  return encoded, described


def say(message):
  """Prints a line at once, so that a run whose output goes to a file can be followed."""
  print(message, flush=True)


def train(config, dry_run=False, log=say):
  """Runs one fine-tuning and returns what was written to `run.json`.

  With `dry_run`, only the tokenizer is loaded: the datasets are encoded and counted, and nothing is trained
  or written.
  """
  try:
    import torch
    import transformers
    from transformers import Trainer, TrainingArguments
  except ImportError as error:
    raise ValueError(f"{INSTALL_HINT} ({error})") from None

  started = datetime.now(UTC)
  training = config["training"]
  tokenizer, template_source = load_tokenizer(config["model"])
  log(f"base model: {config['model']['base']} (chat template: {template_source})")
  encoded, described = prepare_data(config, tokenizer, log)
  report = {
    "mctrain": __version__,
    "startedAt": started.isoformat(timespec="seconds"),
    "config": config,
    "chatTemplate": template_source,
    "data": described,
    "versions": versions(),
    "platform": {"system": platform.system(), "machine": platform.machine()},
  }
  if dry_run:
    return report

  device = pick_device(config["model"]["device"], torch)
  four_bit = pick_four_bit(config["model"]["load_in_4bit"], device)
  transformers.set_seed(training["seed"])
  model = load_model(config, device, four_bit, torch)
  trainable, total = model.get_nb_trainable_parameters()
  log(f"device: {device}; 4-bit: {four_bit}; training {trainable:,} of {total:,} parameters")

  out_dir = Path(config["output"]["dir"])
  out_dir.mkdir(parents=True, exist_ok=True)
  arguments = TrainingArguments(
    output_dir=str(out_dir),
    per_device_train_batch_size=training["batch_size"],
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=training["gradient_accumulation"],
    learning_rate=training["learning_rate"],
    num_train_epochs=training["epochs"],
    max_steps=training["max_steps"] if training["max_steps"] > 0 else -1,
    warmup_steps=training["warmup"] or 0,
    lr_scheduler_type=training["scheduler"],
    weight_decay=training["weight_decay"],
    max_grad_norm=training["max_grad_norm"],
    activation_checkpointing=training["gradient_checkpointing"],
    logging_steps=training["logging_steps"],
    save_strategy="no",
    eval_strategy="no",
    report_to="none",
    label_names=["labels"],
    seed=training["seed"],
    bf16=device == "cuda",
    use_cpu=device == "cpu",
    dataloader_pin_memory=device == "cuda",
  )
  trainer = Trainer(
    model=model,
    args=arguments,
    data_collator=make_collator(tokenizer.pad_token_id, torch),
    train_dataset=as_rows(encoded["train"]),
    eval_dataset=as_rows(encoded["validation"]) if encoded.get("validation") else None,
  )

  evaluation = {}
  if encoded.get("validation"):
    evaluation["lossBefore"] = trainer.evaluate()["eval_loss"]
    log(f"validation loss before training: {evaluation['lossBefore']:.4f}")
  clock = time.monotonic()
  output = trainer.train()
  seconds = time.monotonic() - clock
  if encoded.get("validation"):
    evaluation["lossAfter"] = trainer.evaluate()["eval_loss"]
    log(f"validation loss after training: {evaluation['lossAfter']:.4f}")

  adapter_dir = out_dir / "adapter"
  model.save_pretrained(str(adapter_dir))
  # The tokenizer is saved with the adapter so that the chat template used here travels with it.
  tokenizer.save_pretrained(str(adapter_dir))

  report.update(
    {
      "finishedAt": datetime.now(UTC).isoformat(timespec="seconds"),
      "device": device,
      "fourBit": four_bit,
      "parameters": {"trainable": trainable, "total": total},
      "training": {
        "steps": output.global_step,
        "loss": _finite(output.training_loss),
        "seconds": round(seconds, 1),
        "log": [entry for entry in trainer.state.log_history if "loss" in entry],
      },
      "evaluation": {name: _finite(value) for name, value in evaluation.items()},
      "adapter": "adapter",
    }
  )
  (out_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  log(f"wrote {adapter_dir} and {out_dir / 'run.json'}")
  if report["training"]["loss"] is None:
    print(
      "warning: the training loss is not a number; lower the learning rate or try another dtype",
      file=sys.stderr,
    )
  return report


def _finite(value):
  """A float that JSON can hold, or None for NaN and infinity."""
  return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None
