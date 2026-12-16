import json
import threading

import pytest

from mctrain.client import ChatClient, EndpointError
from mctrain.serve import complete, make_server, parse_reply

MESSAGES = [{"role": "user", "content": "collect a log"}]
TOOLS = [{"type": "function", "function": {"name": "collectBlocks", "parameters": {"type": "object"}}}]


def generator(text, cut=False, seen=None):
  def generate(messages, tools, max_tokens, temperature):
    if seen is not None:
      seen.append(
        {"messages": messages, "tools": tools, "max_tokens": max_tokens, "temperature": temperature}
      )
    return {"text": text, "prompt_tokens": 40, "completion_tokens": 9, "cut": cut}

  return generate


def test_a_tool_call_block_becomes_a_tool_call_and_leaves_the_content():
  content, calls = parse_reply(
    'I will get wood.\n<tool_call>\n{"name": "collectBlocks", "arguments": {"type": "oak_log", "num": 3}}\n'
    "</tool_call>"
  )
  assert content == "I will get wood."
  assert [(call["type"], call["function"]["name"]) for call in calls] == [("function", "collectBlocks")]
  assert json.loads(calls[0]["function"]["arguments"]) == {"type": "oak_log", "num": 3}
  assert calls[0]["id"].startswith("call_")


def test_several_calls_keep_their_order_and_their_own_ids():
  _, calls = parse_reply(
    '<tool_call>{"name": "say", "arguments": {"message": "hi"}}</tool_call>'
    '<tool_call>{"name": "wait"}</tool_call>'
  )
  assert [call["function"]["name"] for call in calls] == ["say", "wait"]
  assert calls[1]["function"]["arguments"] == "{}"
  assert calls[0]["id"] != calls[1]["id"]


def test_a_block_that_cannot_be_read_stays_in_the_content():
  for broken in (
    '<tool_call>{"name": "say", </tool_call>',
    "<tool_call>[1, 2]</tool_call>",
    '<tool_call>{"args": 1}</tool_call>',
  ):
    content, calls = parse_reply(broken)
    assert calls == []
    assert content == broken


def test_thinking_text_is_left_in_the_content_as_written():
  content, calls = parse_reply("<think>\nWood first.\n</think>\n\nOn it.")
  assert content == "<think>\nWood first.\n</think>\n\nOn it."
  assert calls == []


def test_a_request_is_answered_in_the_shape_a_chat_client_expects():
  seen = []
  text = '<tool_call>{"name": "collectBlocks", "arguments": {"type": "oak_log"}}</tool_call>'
  answer = complete(
    {"messages": MESSAGES, "tools": TOOLS, "max_tokens": 64, "temperature": 0.2},
    generator(text, seen=seen),
    "my-run",
  )
  assert seen == [{"messages": MESSAGES, "tools": TOOLS, "max_tokens": 64, "temperature": 0.2}]
  assert answer["model"] == "my-run"
  choice = answer["choices"][0]
  assert choice["finish_reason"] == "tool_calls"
  assert choice["message"]["content"] == ""
  assert choice["message"]["tool_calls"][0]["function"]["name"] == "collectBlocks"
  assert answer["usage"] == {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}


def test_a_plain_reply_stops_and_a_cut_one_says_so():
  plain = complete({"messages": MESSAGES}, generator("Hello."), "m")
  assert plain["choices"][0]["finish_reason"] == "stop"
  assert "tool_calls" not in plain["choices"][0]["message"]
  cut = complete({"messages": MESSAGES}, generator("Hello and", cut=True), "m")
  assert cut["choices"][0]["finish_reason"] == "length"


def test_a_request_with_no_settings_is_generated_without_sampling():
  seen = []
  complete({"messages": MESSAGES}, generator("ok", seen=seen), "m")
  assert (seen[0]["tools"], seen[0]["max_tokens"], seen[0]["temperature"]) == ([], 1024, 0.0)


def test_a_request_it_cannot_serve_is_refused():
  with pytest.raises(ValueError, match="no messages"):
    complete({"messages": []}, generator("x"), "m")
  with pytest.raises(ValueError, match="streaming"):
    complete({"messages": MESSAGES, "stream": True}, generator("x"), "m")


def test_the_server_answers_this_projects_own_client():
  call = '{"name": "collectBlocks", "arguments": {"type": "oak_log", "num": 3}}'
  text = f"Getting wood.<tool_call>{call}</tool_call>"
  server = make_server("127.0.0.1", 0, generator(text), "my-run", log=lambda _: None)
  thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
  thread.start()
  try:
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    answer = ChatClient(url, "anything").complete(MESSAGES, TOOLS)
    assert answer.message["content"] == "Getting wood."
    call = answer.message["tool_calls"][0]["function"]
    assert (call["name"], json.loads(call["arguments"])) == ("collectBlocks", {"type": "oak_log", "num": 3})
    assert (answer.model, answer.finish_reason) == ("my-run", "tool_calls")
    assert (answer.usage["prompt_tokens"], answer.usage["completion_tokens"]) == (40, 9)
    # A request it refuses comes back as an error with the reason, not as a dropped connection.
    with pytest.raises(EndpointError, match="streaming"):
      ChatClient(url, "anything", retries=0, params={"stream": True}).complete(MESSAGES)
  finally:
    server.shutdown()
    server.server_close()
    thread.join()
