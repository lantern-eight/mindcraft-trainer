"""Turns an example into token IDs and labels with a tokenizer's chat template.

The loss is taken on the final assistant message only: the label of every token before it is IGNORE. An
example longer than the limit is dropped whole and counted, never cut, because cutting would remove the
reply or the state the reply depends on.

Nothing here imports a training library. The tokenizer is anything with Hugging Face's
`apply_chat_template(messages, tools=..., tokenize=False, add_generation_prompt=...)` and
`tokenizer(text, add_special_tokens=False)`.
"""

import json
from dataclasses import dataclass

# The label PyTorch's cross-entropy loss skips.
IGNORE = -100


@dataclass
class Encoded:
  input_ids: list
  labels: list
  # True when the request's text was not the start of the whole example's text, so the boundary of the
  # reply was taken where the two texts first differ.
  boundary_fallback: bool = False

  @property
  def supervised(self):
    """How many tokens the loss is taken on."""
    return sum(1 for label in self.labels if label != IGNORE)


def template_messages(messages):
  """Messages as a Hugging Face chat template takes them.

  A dataset keeps OpenAI's shape, where a tool call's arguments are a JSON string. Chat templates expect
  an object there, and may write a string as a quoted string.
  """
  converted = []
  for message in messages:
    if message.get("tool_calls"):
      message = {
        **message,
        "tool_calls": [_object_arguments(tool_call) for tool_call in message["tool_calls"]],
      }
    converted.append(message)
  return converted


def _object_arguments(tool_call):
  function = tool_call.get("function") or {}
  arguments = function.get("arguments")
  if isinstance(arguments, str):
    try:
      arguments = json.loads(arguments)
    except ValueError:
      return tool_call
  return {**tool_call, "function": {**function, "arguments": arguments}}


def render(tokenizer, messages, tools, add_generation_prompt, options=None):
  """The chat template's text for a conversation."""
  return tokenizer.apply_chat_template(
    template_messages(messages),
    tools=tools or None,
    tokenize=False,
    add_generation_prompt=add_generation_prompt,
    **(options or {}),
  )


def template_problems(tokenizer, examples, options=None):
  """What a chat template leaves out of these examples, as a list of plain sentences.

  A template made for plain chat ignores `tools` and `tool_calls` without a word. A model trained through
  it would never see the tool list, and would be taught to answer a tool call with nothing.
  """
  problems = []
  with_tools = next((example for example in examples if example.get("tools")), None)
  if with_tools:
    request = with_tools["messages"][:-1]
    if render(tokenizer, request, with_tools["tools"], True, options) == render(
      tokenizer, request, [], True, options
    ):
      problems.append("it does not write the tool list")
  with_calls = next((example for example in examples if example["messages"][-1].get("tool_calls")), None)
  if with_calls:
    messages, tools = with_calls["messages"], with_calls.get("tools") or []
    final = {key: value for key, value in messages[-1].items() if key != "tool_calls"}
    if render(tokenizer, messages, tools, False, options) == render(
      tokenizer, [*messages[:-1], final], tools, False, options
    ):
      problems.append("it does not write an assistant message's tool calls")
  return problems


def encode_example(tokenizer, example, options=None):
  """An example as token IDs and labels, whole, however long it is.

  The request (every message but the last, with the template's opening of an assistant turn) and the reply
  are tokenized apart and joined. That is what a server does: it tokenizes the request and the model writes
  the rest, so the tokens at the boundary are the ones the model will see when it is used.
  """
  messages, tools = example["messages"], example.get("tools") or []
  if len(messages) < 2 or messages[-1].get("role") != "assistant":
    raise ValueError("an example must end with an assistant message that follows a request")
  whole = render(tokenizer, messages, tools, False, options)
  request = render(tokenizer, messages[:-1], tools, True, options)

  fallback = not whole.startswith(request)
  if fallback:
    # The template opens the reply differently when it is asked to (an empty thinking block, say). The
    # reply is then taken to start where the two texts first differ.
    request = whole[: _common_prefix(whole, request)]
  reply = whole[len(request) :]
  if not reply:
    raise ValueError("the chat template wrote nothing for the final assistant message")

  request_ids = list(tokenizer(request, add_special_tokens=False)["input_ids"])
  reply_ids = list(tokenizer(reply, add_special_tokens=False)["input_ids"])
  return Encoded(request_ids + reply_ids, [IGNORE] * len(request_ids) + reply_ids, fallback)


def _common_prefix(a, b):
  length = 0
  for x, y in zip(a, b, strict=False):
    if x != y:
      break
    length += 1
  return length


def encode_dataset(tokenizer, examples, max_length, options=None):
  """Encodes every example and drops, whole, each one longer than `max_length` tokens.

  Returns the encoded examples that are kept and the counts a run reports.
  """
  encoded, dropped = [], []
  for example in examples:
    item = encode_example(tokenizer, example, options)
    if len(item.input_ids) > max_length:
      dropped.append(len(item.input_ids))
    else:
      encoded.append(item)
  lengths = [len(item.input_ids) for item in encoded]
  supervised = [item.supervised for item in encoded]
  counts = {
    "examples": len(examples),
    "used": len(encoded),
    "droppedTooLong": len(dropped),
    "longestDropped": max(dropped, default=0),
    "boundaryFallback": sum(item.boundary_fallback for item in encoded),
    "tokens": {
      "total": sum(lengths),
      "max": max(lengths, default=0),
      "mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
      "supervisedMean": round(sum(supervised) / len(supervised), 1) if supervised else 0,
    },
  }
  return encoded, counts
