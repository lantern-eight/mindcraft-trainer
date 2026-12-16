import json

from mctrain.cli import main
from mctrain.client import ChatClient, parse_reply
from mctrain.export import export
from mctrain.score import argument_problems, compare, same_value, score
from mctrain.selection import Selection
from stubserver import StubServer, completion
from tracebuilder import TOOLS, SessionBuilder, tool_call


def example_with(calls, content="", tools=TOOLS):
  message = {"role": "assistant", "content": content}
  if calls:
    message["tool_calls"] = [
      {"id": f"r{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
      for i, (name, args) in enumerate(calls)
    ]
  return {"messages": [{"role": "user", "content": "go"}, message], "tools": tools, "meta": {}}


def reply_with(calls, content=""):
  return parse_reply(completion(content, calls)["choices"][0]["message"])


def test_the_same_call_agrees_on_everything():
  example = example_with([("collectBlocks", {"type": "oak_log", "num": 3})])
  result = compare(example, reply_with([("collectBlocks", {"num": 3.0, "type": "oak_log"})]))
  assert result["wellFormed"] and result["knownTools"] and result["validArguments"]
  assert result["sameTools"] and result["sameArguments"]
  assert result["calls"] == [
    {
      "name": "collectBlocks",
      "sameTool": True,
      "argumentsMatched": 2,
      "argumentsTotal": 2,
      "sameArguments": True,
    }
  ]


def test_arguments_are_compared_one_by_one():
  example = example_with([("collectBlocks", {"type": "oak_log", "num": 3})])
  result = compare(example, reply_with([("collectBlocks", {"type": "oak_log", "num": 5, "extra": True})]))
  assert result["sameTools"] and not result["sameArguments"]
  assert result["calls"][0]["argumentsMatched"] == 1 and result["calls"][0]["argumentsTotal"] == 3
  assert not result["validArguments"]
  assert result["argumentProblems"] == ["collectBlocks: unknown extra"]


def test_another_tool_a_made_up_tool_and_no_tool():
  example = example_with([("collectBlocks", {"type": "oak_log", "num": 3})])

  other = compare(example, reply_with([("craftRecipe", {"recipe_name": "oak_planks"})]))
  assert other["wellFormed"] and other["knownTools"] and other["validArguments"]
  assert not other["sameTools"] and not other["sameArguments"]
  assert other["calls"] == [{"name": "collectBlocks", "sameTool": False, "sameArguments": False}]

  invented = compare(example, reply_with([("mineEverything", {})]))
  assert invented["wellFormed"] and not invented["knownTools"] and not invented["validArguments"]

  text = compare(example, reply_with([], "I will collect logs."))
  assert not text["wellFormed"] and not text["sameTools"] and text["got"] == []

  broken = compare(example, reply_with([("collectBlocks", '{"type": "oak_log", "num"')]))
  assert not broken["wellFormed"] and broken["malformed"] == ["collectBlocks: the arguments are not JSON"]


def test_several_calls_are_compared_in_order():
  example = example_with([("collectBlocks", {"type": "oak_log", "num": 1}), ("taskDone", {"summary": "ok"})])
  same = compare(
    example, reply_with([("collectBlocks", {"type": "oak_log", "num": 1}), ("taskDone", {"summary": "ok"})])
  )
  assert same["sameTools"] and same["sameArguments"]
  fewer = compare(example, reply_with([("collectBlocks", {"type": "oak_log", "num": 1})]))
  assert not fewer["sameTools"] and not fewer["sameArguments"]
  assert [call["sameTool"] for call in fewer["calls"]] == [True, False]


def test_a_recorded_text_reply_only_asks_for_text():
  example = example_with([], "Hello there.", tools=[])
  assert compare(example, reply_with([], "Hi!")) == {"expected": [], "got": [], "sameKind": True}
  assert compare(example, reply_with([("wave", {})]))["sameKind"] is False


def test_values_and_schemas():
  assert same_value({"a": [1, {"b": 2.0}]}, {"a": [1.0, {"b": 2}]})
  assert not same_value(True, 1) and not same_value("1", 1) and not same_value([1], [1, 2])
  tool = TOOLS[0]
  assert argument_problems({"type": "oak_log", "num": 2}, tool) == []
  assert argument_problems({"type": 7, "num": 2.5}, tool) == ["type is not string", "num is not integer"]
  assert argument_problems({"num": True}, tool) == ["missing type", "num is not integer"]
  assert argument_problems({"anything": 1}, {"function": {"name": "free"}}) == []


def build_dataset(tmp_path):
  builder = SessionBuilder(tmp_path / "traces", "20270115-080000-aaaa")
  builder.directive("d1", steps=3)
  builder.call(
    role="task",
    reply={"content": "", "toolCalls": [tool_call("x", "craftRecipe", {"recipe_name": "torch", "num": 4})]},
    ctx={"directiveId": "d1", "step": 4},
  )
  builder.write()
  export([tmp_path / "traces"], tmp_path / "data", Selection(), validation_fraction=0)
  return tmp_path / "data" / "train.jsonl"


def respond(body):
  """Answers the first step as recorded, the second with a wrong count, the third with text, and fails
  the fourth."""
  steps = sum(1 for message in body["messages"] if message["role"] == "tool")
  if body["messages"][1]["content"] == "Do the task.":
    return 500, {"error": "out of memory"}
  if steps == 0:
    return completion("", [("collectBlocks", {"type": "oak_log", "num": 1})])
  if steps == 1:
    return completion("", [("collectBlocks", {"type": "oak_log", "num": 9})])
  return completion("All done, I think.", usage=False)


def test_scoring_sends_each_request_as_recorded_and_totals_the_agreement(tmp_path):
  dataset = build_dataset(tmp_path)
  with StubServer(respond) as stub:
    client = ChatClient(stub.url, "candidate", retries=0, params={"temperature": 0})
    report = score(client, dataset)

  examples = [json.loads(line) for line in dataset.read_text().splitlines()]
  assert [request["body"]["messages"] for request in stub.requests] == [e["messages"][:-1] for e in examples]
  assert all(request["body"]["tools"] == examples[0]["tools"] for request in stub.requests)
  assert all(request["body"]["messages"][-1]["role"] == "user" for request in stub.requests)

  summary = report["summary"]
  assert summary["examples"] == 4 and summary["errors"] == 1 and summary["expectingToolCalls"] == 3
  assert summary["wellFormed"] == round(2 / 3, 4)
  assert summary["sameTools"] == round(2 / 3, 4)
  assert summary["sameArguments"] == round(1 / 3, 4)
  assert summary["argumentAccuracy"] == 0.75
  assert summary["promptTokens"] == {"total": 200, "mean": 100.0}
  assert summary["latencyMs"]["max"] >= summary["latencyMs"]["p50"] > 0
  assert report["byTool"] == {
    "collectBlocks": {
      "calls": 2,
      "sameTool": 2,
      "sameArguments": 1,
      "argumentsMatched": 3,
      "argumentsTotal": 4,
    },
    "taskDone": {"calls": 1, "sameTool": 0, "sameArguments": 0, "argumentsMatched": 0, "argumentsTotal": 0},
  }
  assert report["results"][3]["error"].startswith("HTTP 500")
  assert report["results"][0]["callId"] == "c2"
  assert report["endpoint"] == {
    "url": stub.url + "/chat/completions",
    "model": "candidate",
    "params": {"temperature": 0},
  }
  assert report["dataset"]["file"] == "train.jsonl" and report["dataset"]["scored"] == 4


def test_the_score_command_prints_a_table_and_writes_the_report(tmp_path, capsys, monkeypatch):
  dataset = build_dataset(tmp_path)
  monkeypatch.setenv("STUB_KEY", "made-up-key")
  out = tmp_path / "reports" / "score.json"
  with StubServer(respond) as stub:
    args = [
      "score",
      str(dataset),
      "--url",
      stub.url,
      "--model",
      "candidate",
      "--limit",
      "2",
      "--workers",
      "2",
    ]
    assert main([*args, "--out", str(out), "--key-env", "STUB_KEY", "--max-tokens", "64"]) == 0
  captured = capsys.readouterr()
  assert "same tools as recorded" in captured.out and "collectBlocks" in captured.out
  assert captured.err == ""

  assert len(stub.requests) == 2
  assert stub.requests[0]["headers"]["Authorization"] == "Bearer made-up-key"
  assert stub.requests[0]["body"]["max_tokens"] == 64 and stub.requests[0]["body"]["temperature"] == 0.0
  report = json.loads(out.read_text())
  assert report["summary"]["examples"] == 2
  assert "made-up-key" not in out.read_text()


def test_the_score_command_shows_why_requests_failed(tmp_path, capsys):
  dataset = build_dataset(tmp_path)
  with StubServer(lambda body: (400, {"error": "the request exceeds the context size"})) as stub:
    assert main(["score", str(dataset), "--url", stub.url, "--model", "candidate"]) == 0
  captured = capsys.readouterr()
  assert "errors (no usable answer)" in captured.out
  assert captured.err.count("exceeds the context size") == 1


def test_scoring_without_the_named_key_stops_before_any_request(tmp_path, capsys, monkeypatch):
  dataset = build_dataset(tmp_path)
  monkeypatch.delenv("MISSING_KEY", raising=False)
  with StubServer(respond) as stub:
    code = main(["score", str(dataset), "--url", stub.url, "--model", "m", "--key-env", "MISSING_KEY"])
  assert code == 1 and stub.requests == []
  assert "MISSING_KEY is not set" in capsys.readouterr().err
