import pytest

from mctrain.client import (
  ChatClient,
  EndpointError,
  api_key_from,
  ask_all,
  completions_url,
  parse_reply,
  public_url,
)
from stubserver import StubServer, completion

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [
  {"type": "function", "function": {"name": "wave", "parameters": {"type": "object", "properties": {}}}}
]


def test_a_request_carries_the_model_messages_tools_and_parameters():
  with StubServer(lambda body: completion("hello", model="served-name")) as stub:
    client = ChatClient(stub.url, "my-model", params={"temperature": 0})
    answer = client.complete(MESSAGES, TOOLS)
    client.complete(MESSAGES, [])

  first, second = stub.requests
  assert first["path"] == "/v1/chat/completions"
  assert first["body"] == {
    "model": "my-model",
    "messages": MESSAGES,
    "stream": False,
    "temperature": 0,
    "tools": TOOLS,
  }
  assert "tools" not in second["body"]
  assert "Authorization" not in first["headers"]
  assert answer.message["content"] == "hello"
  assert answer.model == "served-name" and answer.finish_reason == "stop"
  assert answer.usage == {"prompt_tokens": 100, "completion_tokens": 10}
  assert answer.latency_ms > 0


def test_a_key_is_sent_only_when_one_is_given():
  with StubServer(lambda body: completion("ok")) as stub:
    ChatClient(stub.url, "m", api_key="made-up-key").complete(MESSAGES)
  assert stub.requests[0]["headers"]["Authorization"] == "Bearer made-up-key"

  assert api_key_from(None, {"OTHER_KEY": "x"}) is None
  assert api_key_from("TEACHER_KEY", {"TEACHER_KEY": "abc"}) == "abc"
  with pytest.raises(ValueError, match="TEACHER_KEY is not set"):
    api_key_from("TEACHER_KEY", {})


def test_a_busy_server_is_asked_again_and_a_refusal_is_not():
  answers = iter([(503, {"error": "loading"}), (429, {"error": "slow down"}), completion("third time")])
  waits = []
  with StubServer(lambda body: next(answers)) as stub:
    client = ChatClient(stub.url, "m", retries=2, sleep=waits.append)
    assert client.complete(MESSAGES).message["content"] == "third time"
  assert waits == [1, 2]

  with StubServer(lambda body: (401, {"error": "no such key"})) as stub:
    with pytest.raises(EndpointError, match="HTTP 401.*no such key"):
      ChatClient(stub.url, "m", sleep=waits.append).complete(MESSAGES)
  assert len(stub.requests) == 1

  with StubServer(lambda body: (500, {"error": "broken"})) as stub:
    with pytest.raises(EndpointError, match="HTTP 500"):
      ChatClient(stub.url, "m", retries=1, sleep=waits.append).complete(MESSAGES)
  assert len(stub.requests) == 2


def test_an_answer_that_is_not_a_completion_is_an_error():
  for body in ({"choices": []}, {"error": "x"}, b"<html>", {"choices": [{"message": "text"}]}):
    with StubServer(lambda _request, body=body: body) as stub:
      with pytest.raises(EndpointError, match="not a chat completion"):
        ChatClient(stub.url, "m").complete(MESSAGES)


def test_a_server_that_is_not_there_is_an_error():
  with StubServer(lambda body: completion("x")) as stub:
    url = stub.url
  with pytest.raises(EndpointError, match="no answer"):
    ChatClient(url, "m", retries=1, timeout=2, sleep=lambda _seconds: None).complete(MESSAGES)


def test_urls():
  assert completions_url("http://localhost:11434/v1") == "http://localhost:11434/v1/chat/completions"
  assert completions_url("http://localhost:1234/v1/") == "http://localhost:1234/v1/chat/completions"
  assert (
    completions_url("https://example.org/api/chat/completions") == "https://example.org/api/chat/completions"
  )
  for bad in ("file:///etc/hostname", "localhost:11434", ""):
    with pytest.raises(ValueError):
      completions_url(bad)
  assert public_url("https://user:secret@example.org:8443/v1/chat/completions?key=abc") == (
    "https://example.org:8443/v1/chat/completions"
  )


def test_replies_are_parsed_into_usable_and_malformed_tool_calls():
  message = completion(
    "text",
    [("wave", {"at": "Juniper"}), ("wave", "{not json"), ("wave", "[1]"), ("", {}), ("wave", "")],
    reasoning_content="thinking",
  )["choices"][0]["message"]
  message["tool_calls"].append(
    {"id": "x", "function": {"name": "wave", "arguments": {"already": "an object"}}}
  )
  reply = parse_reply(message)

  assert reply["content"] == "text" and reply["reasoning"] == "thinking"
  assert reply["tool_calls"] == [
    {"id": "stub-0", "name": "wave", "arguments": {"at": "Juniper"}},
    {"id": "stub-4", "name": "wave", "arguments": {}},
    {"id": "x", "name": "wave", "arguments": {"already": "an object"}},
  ]
  assert reply["malformed"] == [
    "wave: the arguments are not JSON",
    "wave: the arguments are not an object",
    "a tool call has no name",
  ]
  assert parse_reply({"content": None, "tool_calls": None}) == {
    "content": "",
    "reasoning": None,
    "tool_calls": [],
    "malformed": [],
  }


def test_many_requests_come_back_in_order_with_their_errors():
  def respond(body):
    text = body["messages"][0]["content"]
    return (400, {"error": "bad"}) if text == "2" else completion(text)

  requests = [([{"role": "user", "content": str(n)}], []) for n in range(6)]
  with StubServer(respond) as stub:
    client = ChatClient(stub.url, "m")
    for workers in (1, 4):
      answers = list(ask_all(client, requests, workers=workers))
      assert isinstance(answers[2], EndpointError)
      assert [a.message["content"] for a in answers if not isinstance(a, EndpointError)] == [
        "0",
        "1",
        "3",
        "4",
        "5",
      ]
