import json

import pytest

from mctrain.encode import IGNORE, encode_dataset, encode_example, template_messages, template_problems


class FakeTokenizer:
  """Stands in for a Hugging Face tokenizer: a small chat template, and one token per character."""

  def __init__(self, writes_tools=True, think_stub=False):
    self.writes_tools = writes_tools
    self.think_stub = think_stub
    self.seen = []

  def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **options):
    assert tokenize is False
    self.seen.append({"messages": messages, "tools": tools, "options": options})
    text = ""
    if tools and self.writes_tools:
      text += "[tools]" + ",".join(tool["function"]["name"] for tool in tools) + "\n"
    for message in messages:
      text += f"<{message['role']}>{message.get('content') or ''}"
      for call in message.get("tool_calls") or [] if self.writes_tools else []:
        assert isinstance(call["function"]["arguments"], dict), "templates are given arguments as objects"
        text += "<call>" + call["function"]["name"] + json.dumps(call["function"]["arguments"]) + "</call>"
      text += "<end>\n"
    if add_generation_prompt:
      text += "<assistant>" + ("<think></think>" if self.think_stub else "")
    return text

  def __call__(self, text, add_special_tokens=True):
    assert add_special_tokens is False
    return {"input_ids": [ord(character) for character in text]}


def decode(ids):
  return "".join(chr(i) for i in ids)


def example(reply="On it.", calls=(("collectBlocks", {"type": "oak_log", "num": 3}),), user="Get logs."):
  final = {"role": "assistant", "content": reply}
  if calls:
    final["tool_calls"] = [
      {"id": f"t{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
      for i, (name, args) in enumerate(calls)
    ]
  return {
    "messages": [{"role": "system", "content": "Be a bot."}, {"role": "user", "content": user}, final],
    "tools": [{"type": "function", "function": {"name": "collectBlocks", "parameters": {}}}],
    "meta": {},
  }


def test_the_loss_is_taken_on_the_final_assistant_message_only():
  encoded = encode_example(FakeTokenizer(), example())
  text = decode(encoded.input_ids)
  request = "[tools]collectBlocks\n<system>Be a bot.<end>\n<user>Get logs.<end>\n<assistant>"
  reply = 'On it.<call>collectBlocks{"type": "oak_log", "num": 3}</call><end>\n'

  assert text == request + reply
  assert encoded.labels[: len(request)] == [IGNORE] * len(request)
  assert decode(encoded.labels[len(request) :]) == reply
  assert encoded.supervised == len(reply)
  assert not encoded.boundary_fallback


def test_the_template_gets_tools_options_and_arguments_as_objects():
  tokenizer = FakeTokenizer()
  item = example()
  encode_example(tokenizer, item, {"enable_thinking": False})

  whole, request = tokenizer.seen
  assert whole["tools"] == item["tools"] and whole["options"] == {"enable_thinking": False}
  assert whole["messages"][-1]["tool_calls"][0]["function"]["arguments"] == {"type": "oak_log", "num": 3}
  assert len(request["messages"]) == 2
  # The example itself keeps OpenAI's shape.
  assert isinstance(item["messages"][-1]["tool_calls"][0]["function"]["arguments"], str)
  untouched = {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": "{not json"}}]}
  assert template_messages([untouched]) == [untouched]


def test_no_tools_means_the_template_is_given_none():
  tokenizer = FakeTokenizer()
  item = example(calls=())
  item["tools"] = []
  encode_example(tokenizer, item)
  assert tokenizer.seen[0]["tools"] is None


def test_an_example_that_is_too_long_is_dropped_whole_and_counted():
  short, long = example(), example(user="Get logs. " * 40)
  tokenizer = FakeTokenizer()
  limit = len(encode_example(tokenizer, short).input_ids)
  encoded, counts = encode_dataset(tokenizer, [short, long, short], limit)

  assert len(encoded) == 2
  assert all(len(item.input_ids) == limit for item in encoded)
  assert all(decode(item.input_ids).endswith("</call><end>\n") for item in encoded)
  assert counts["examples"] == 3 and counts["used"] == 2 and counts["droppedTooLong"] == 1
  assert counts["longestDropped"] == len(encode_example(tokenizer, long).input_ids)
  assert counts["tokens"]["max"] == limit and counts["tokens"]["total"] == 2 * limit
  assert counts["tokens"]["supervisedMean"] == encoded[0].supervised

  nothing, counts = encode_dataset(tokenizer, [short], limit - 1)
  assert nothing == [] and counts["droppedTooLong"] == 1 and counts["tokens"]["mean"] == 0


def test_a_template_that_opens_the_reply_differently_still_masks_the_request():
  encoded = encode_example(FakeTokenizer(think_stub=True), example(reply="<think>hm</think>Go."))
  boundary = encoded.labels.index(next(label for label in encoded.labels if label != IGNORE))

  assert encoded.boundary_fallback
  assert decode(encoded.input_ids[:boundary]).endswith("<assistant><think>")
  assert decode(encoded.labels[boundary:]).startswith("hm</think>Go.")


def test_an_example_must_end_with_a_reply():
  with pytest.raises(ValueError, match="assistant message"):
    encode_example(FakeTokenizer(), {"messages": [{"role": "user", "content": "hi"}]})
  with pytest.raises(ValueError, match="assistant message"):
    encode_example(FakeTokenizer(), {"messages": [{"role": "assistant", "content": "hi"}]})


def test_a_template_that_ignores_tools_is_found_out():
  assert template_problems(FakeTokenizer(), [example()]) == []
  assert template_problems(FakeTokenizer(writes_tools=False), [example()]) == [
    "it does not write the tool list",
    "it does not write an assistant message's tool calls",
  ]
  plain = example(calls=())
  plain["tools"] = []
  assert template_problems(FakeTokenizer(writes_tools=False), [plain]) == []
