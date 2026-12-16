import json

import pytest

from mctrain.cli import main
from mctrain.examples import ExampleError, build_example, request_of, strip_think
from mctrain.export import collect_examples, export, new_counts, read_examples, split_key, split_of
from mctrain.selection import Selection, SessionFacts, rating_kind
from mctrain.traces import Session, find_sessions
from tracebuilder import TOOLS, SessionBuilder, simple_session, tool_call

SID = "20270115-080000-aaaa"


def examples_of(root, selection=None, **options):
  counts = new_counts()
  found = list(collect_examples(find_sessions([root]), selection or Selection(), counts=counts, **options))
  return [example for _session, example in found], counts


def test_an_example_is_the_request_as_sent_then_the_reply(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  builder.directive("d1", steps=2)
  builder.write()
  examples, counts = examples_of(tmp_path)

  assert counts["calls"] == {"seen": 3, "selected": 2, "kept": 2, "dropped": {}}
  second = examples[1]
  assert [m["role"] for m in second["messages"]] == [
    "system",
    "user",
    "assistant",
    "tool",
    "user",
    "assistant",
  ]
  assert second["messages"][0]["content"] == "You are the task engine for Pebble, a Minecraft bot."
  assert second["messages"][-2]["content"].startswith("CURRENT STATE (fresh")
  assert second["messages"][-1] == {
    "role": "assistant",
    "content": "Pebble is working for Juniper.",
    "tool_calls": [
      {
        "id": "call-d1-2",
        "type": "function",
        "function": {"name": "taskDone", "arguments": '{"summary":"Collected the logs."}'},
      }
    ],
  }
  assert second["tools"] == TOOLS
  assert second["meta"] == {
    "sessionId": SID,
    "callId": "c3",
    "role": "task",
    "kind": "tools",
    "provider": "ollama",
    "model": "tiny-open-model",
    "trainingUse": "allowed",
    "ctx": {"directiveId": "d1", "step": 2},
    "outcome": {
      "directive": {"id": "d1", "outcome": "done", "steps": 2},
      "tools": [{"name": "taskDone", "status": "ok"}],
    },
  }


def test_a_call_without_a_fresh_block_or_tools_still_makes_an_example(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  builder.call(role="rp", tools=None, fresh=None, reply={"content": "Hello there.", "toolCalls": []})
  builder.write()
  examples, _ = examples_of(tmp_path, Selection(roles=("rp",), outcomes=()))

  assert [m["role"] for m in examples[0]["messages"]] == ["system", "user", "assistant"]
  assert examples[0]["messages"][-1] == {"role": "assistant", "content": "Hello there."}
  assert examples[0]["tools"] == []


def test_sessions_not_allowed_for_training_are_left_out_unless_overridden(tmp_path):
  simple_session(tmp_path, SID, training_use="not_allowed")
  examples, counts = examples_of(tmp_path)
  assert examples == []
  assert counts["sessions"] == {"found": 1, "used": 0, "skipped": {"training_use_not_allowed": 1}}

  examples, _ = examples_of(tmp_path, Selection(include_not_allowed=True))
  assert len(examples) == 2
  assert examples[0]["meta"]["trainingUse"] == "not_allowed"
  assert examples[0]["meta"]["trainingUseOverridden"] is True


def test_calls_that_failed_or_were_dropped_are_never_examples(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  kept, dropped = builder.directive("d1", steps=2)
  builder.event("reply_dropped", callId=dropped, reason="interrupted")
  builder.call(status="error", ctx={"directiveId": "d1", "step": 3})
  builder.call(status="timeout", ctx={"directiveId": "d1", "step": 4})
  builder.call(reply={"content": " ", "toolCalls": []}, ctx={"directiveId": "d1", "step": 5})
  builder.write()
  examples, counts = examples_of(tmp_path)

  assert [example["meta"]["callId"] for example in examples] == [kept]
  assert counts["calls"]["dropped"] == {
    "reply_dropped": 1,
    "status_error": 1,
    "status_timeout": 1,
    "empty_reply": 1,
  }
  # Turning outcome filtering off does not bring them back.
  assert len(examples_of(tmp_path, Selection(outcomes=()))[0]) == 1


def test_the_outcome_filter_takes_done_directives_or_passed_scenarios(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  done = builder.directive("d1", steps=2, outcome="done")
  builder.directive("d2", steps=2, outcome="blocked")
  builder.directive("d3", steps=1, outcome="stopped")
  builder.write()

  examples, counts = examples_of(tmp_path)
  assert [example["meta"]["callId"] for example in examples] == done
  assert counts["calls"]["dropped"] == {"outcome": 3}
  assert len(examples_of(tmp_path, Selection(outcomes=()))[0]) == 5
  assert len(examples_of(tmp_path, Selection(outcomes=("scenario-pass",)))[0]) == 0

  builder.scenario("pass")
  builder.write()
  assert len(examples_of(tmp_path)[0]) == 5
  assert len(examples_of(tmp_path, Selection(outcomes=("directive-done",)))[0]) == 2

  builder.scenario("fail")
  builder.write()
  assert len(examples_of(tmp_path)[0]) == 2
  assert examples_of(tmp_path)[0][0]["meta"]["outcome"]["scenario"] == {
    "id": "craft-table",
    "verdict": "fail",
  }


def test_a_scenario_whose_harness_broke_is_never_used(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  builder.directive("d1")
  builder.scenario("error")
  builder.write()

  for selection in (Selection(), Selection(outcomes=()), Selection(include_not_allowed=True, outcomes=())):
    examples, counts = examples_of(tmp_path, selection)
    assert examples == []
    assert counts["sessions"]["skipped"] == {"scenario_error": 1}


def test_labels_choose_and_veto(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  first, second = builder.directive("d1", steps=2, outcome="blocked")
  third, fourth = builder.directive("d2", steps=2, outcome="done")
  builder.label({"callId": first}, "up")
  builder.label({"directiveId": "d2"}, 5)
  builder.label({"callId": fourth}, "down")
  builder.write()

  by_label, _ = examples_of(tmp_path, Selection(outcomes=("label-good",)))
  assert [example["meta"]["callId"] for example in by_label] == [first, third]
  assert by_label[0]["meta"]["outcome"]["label"] == {"rating": "up", "by": "human", "on": "call"}
  assert by_label[1]["meta"]["outcome"]["label"]["on"] == "directive"

  # A bad label on the call outweighs a done directive.
  default, counts = examples_of(tmp_path)
  assert [example["meta"]["callId"] for example in default] == [third]
  assert counts["calls"]["dropped"] == {"outcome": 2, "label_bad": 1}


def test_a_later_label_and_a_closer_label_win(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  first, second = builder.directive("d1", steps=2, outcome="blocked")
  builder.label({"session": True}, "up")
  builder.label({"callId": first}, "down")
  builder.label({"callId": first}, 4)
  builder.label({"toolCallId": "call-d1-2"}, 1)
  session = Session(builder.write())
  facts = SessionFacts(session)
  calls = {call["callId"]: call for call in session.calls}

  assert facts.label_of(calls[first])[0]["rating"] == 4
  assert facts.label_of(calls[second]) == (session.labels[3], "call")
  assert facts.label_of(calls["c1"]) == (session.labels[0], "session")
  assert rating_kind(4) == "good" and rating_kind(3) is None and rating_kind(2) == "bad"
  assert rating_kind(3, min_rating=3) == "good" and rating_kind(True) is None and rating_kind("meh") is None


def test_calls_whose_tools_all_failed_can_be_dropped(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  history = [{"role": "user", "content": "Make planks."}]
  failed = builder.call(
    messages=history,
    reply={"content": "", "toolCalls": [tool_call("t1", "craftRecipe", {"recipe_name": "oak_planks"})]},
    ctx={"directiveId": "d1", "step": 1},
  )
  builder.tool_end(failed, "t1", "craftRecipe", "failed", "No logs.")
  mixed = builder.call(
    messages=history,
    reply={
      "content": "",
      "toolCalls": [
        tool_call("t2", "collectBlocks", {"type": "oak_log", "num": 1}),
        tool_call("t3", "craftRecipe", {"recipe_name": "oak_planks"}),
        tool_call("t4", "taskDone", {"summary": "Made planks."}),
      ],
    },
    ctx={"directiveId": "d1", "step": 2},
  )
  builder.tool_end(mixed, "t2", "collectBlocks", "blocked", "Not allowed here.")
  builder.tool_end(None, "t3", "craftRecipe", "ok")
  builder.event("directive_end", directiveId="d1", outcome="done", steps=2)
  builder.write()

  kept, _ = examples_of(tmp_path)
  assert [example["meta"]["callId"] for example in kept] == [failed, mixed]
  # A tool_end that names no call is matched by its tool call ID; a tool call with no tool_end never ran.
  assert kept[1]["meta"]["outcome"]["tools"] == [
    {"name": "collectBlocks", "status": "blocked"},
    {"name": "craftRecipe", "status": "ok"},
    {"name": "taskDone", "status": None},
  ]
  strict, counts = examples_of(tmp_path, Selection(drop_failed_tools=True))
  assert [example["meta"]["callId"] for example in strict] == [mixed]
  assert counts["calls"]["dropped"] == {"tools_failed": 1}


def test_think_text_is_kept_or_stripped(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  builder.call(
    reply={
      "content": "<think>\nLogs first.\n</think>\n\nGetting logs.",
      "toolCalls": [tool_call("t1", "collectBlocks", {"type": "oak_log", "num": 3})],
      "reasoning": "The provider's own reasoning field.",
    },
  )
  builder.write()
  selection = Selection(outcomes=())

  kept = examples_of(tmp_path, selection)[0][0]
  assert kept["messages"][-1]["content"] == "<think>\nLogs first.\n</think>\n\nGetting logs."
  assert kept["messages"][-1]["reasoning_content"] == "The provider's own reasoning field."
  assert kept["meta"]["think"] == "kept"

  stripped = examples_of(tmp_path, selection, think="strip")[0][0]
  assert stripped["messages"][-1]["content"] == "\n\nGetting logs."
  assert "reasoning_content" not in stripped["messages"][-1]
  assert stripped["meta"]["think"] == "stripped"
  assert strip_think("no tags here") == "no tags here"


def test_turns_keep_only_fields_an_example_needs_and_pictures_become_markers(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  picture = builder.blob(b"\x89PNG not really", "png")
  builder.call(
    messages=[
      {
        "role": "user",
        "content": [{"type": "text", "text": "What is this?"}, {"type": "image", "blob": picture}],
      },
      {
        "role": "assistant",
        "content": None,
        "tool_calls": [
          {"id": "t0", "type": "function", "function": {"name": "taskDone", "arguments": {"summary": "x"}}}
        ],
        "provider_content": [{"type": "tool_use", "id": "t0"}],
        "attachments": [{"type": "image", "path": "somewhere/shot.png"}],
      },
      {"role": "tool", "name": "taskDone", "tool_call_id": "t0", "content": "ok", "attachments": []},
      {"role": "user", "content": [{"type": "image", "omitted": True}]},
    ],
  )
  session = Session(builder.write())
  messages, _tools, images = request_of(session, session.calls[0])

  assert images == 2
  assert messages[1] == {"role": "user", "content": "What is this?\n[image]"}
  assert messages[2] == {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {"id": "t0", "type": "function", "function": {"name": "taskDone", "arguments": '{"summary":"x"}'}}
    ],
  }
  assert messages[3] == {"role": "tool", "content": "ok", "name": "taskDone", "tool_call_id": "t0"}
  assert messages[4] == {"role": "user", "content": "[image]"}
  example = build_example(session, session.calls[0], SessionFacts(session))
  assert example["meta"]["images"] == 2


def test_a_call_whose_blob_is_missing_or_misnamed_is_counted_not_fatal(tmp_path):
  builder = SessionBuilder(tmp_path, SID)
  builder.call()
  builder.call(system="Another prompt.")
  builder.call()
  builder.calls[0]["tools"] = "../../manifest.json"
  directory = builder.write()
  (directory / "blobs" / builder.calls[1]["system"]).unlink()
  session = Session(directory)

  with pytest.raises(ExampleError):
    request_of(session, session.calls[0])
  examples, counts = examples_of(tmp_path, Selection(outcomes=()))
  assert len(examples) == 1
  assert counts["calls"]["dropped"] == {"bad_blob_name": 1, "missing_system_blob": 1}


def test_the_split_is_by_session_and_repeatable(tmp_path):
  ids = [f"202701{day:02d}-080000-{day:04x}" for day in range(1, 31)]
  for session_id in ids:
    simple_session(tmp_path / "traces", session_id)
  report = export([tmp_path / "traces"], tmp_path / "a", Selection(), validation_fraction=0.3, seed=1)
  export([tmp_path / "traces"], tmp_path / "b", Selection(), validation_fraction=0.3, seed=1)
  export([tmp_path / "traces"], tmp_path / "c", Selection(), validation_fraction=0.3, seed=2)

  train = read_examples(tmp_path / "a" / "train.jsonl")
  validation = read_examples(tmp_path / "a" / "validation.jsonl")
  train_ids = {example["meta"]["sessionId"] for example in train}
  validation_ids = {example["meta"]["sessionId"] for example in validation}
  assert train_ids and validation_ids and not train_ids & validation_ids
  assert train_ids | validation_ids == set(ids)
  assert report["examples"] == {"train": len(train), "validation": len(validation)}
  assert report["splitSessions"] == {"train": len(train_ids), "validation": len(validation_ids)}
  for name in ("train.jsonl", "validation.jsonl"):
    assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
  assert (tmp_path / "a" / "train.jsonl").read_bytes() != (tmp_path / "c" / "train.jsonl").read_bytes()

  # A session keeps its side when more sessions are exported with it.
  assert all(split_of(f"session:{i}", 1, 0.3) == "validation" for i in validation_ids)
  assert split_of("session:x", 1, 0) == "train"


def test_bots_of_one_scenario_run_share_a_split(tmp_path):
  sessions = []
  for index, bot in enumerate(("Pebble", "Moss")):
    builder = SessionBuilder(tmp_path, f"20270115-08000{index}-aaa{index}", bot=bot)
    builder.directive("d1")
    builder.scenario("pass", run_id="run-42")
    sessions.append(Session(builder.write()))
  assert split_key(sessions[0]) == split_key(sessions[1]) == "run:run-42"
  assert (
    split_key(Session(simple_session(tmp_path, "20270116-080000-bbbb").dir)) == "session:20270116-080000-bbbb"
  )


def test_the_export_command_writes_a_dataset_and_a_report(tmp_path, capsys):
  simple_session(tmp_path / "traces", SID)
  simple_session(tmp_path / "traces", "20270116-080000-bbbb", training_use="not_allowed")
  out = tmp_path / "dataset"

  assert main(["export", str(tmp_path / "traces"), "--out", str(out), "--val-fraction", "0"]) == 0
  printed = capsys.readouterr().out
  assert "training_use_not_allowed" in printed and "train: 2 examples from 1 sessions" in printed
  report = json.loads((out / "export.json").read_text())
  assert report["options"]["includeNotAllowed"] is False
  assert report["sessions"] == {"found": 2, "used": 1, "skipped": {"training_use_not_allowed": 1}}
  assert "scrubbed" not in report
  assert len(read_examples(out / "train.jsonl")) == 2
  assert (out / "validation.jsonl").read_text() == ""

  args = ["export", str(tmp_path / "traces"), "--out", str(out), "--val-fraction", "0"]
  assert (
    main(
      [*args, "--include-sessions-not-allowed-for-training", "--roles", "task,brain", "--no-outcome-filter"]
    )
    == 0
  )
  examples = read_examples(out / "train.jsonl")
  assert len(examples) == 6
  assert {example["meta"]["role"] for example in examples} == {"task", "brain"}
  assert sum(1 for example in examples if example["meta"].get("trainingUseOverridden")) == 3


def test_a_broken_dataset_line_is_an_error(tmp_path):
  path = tmp_path / "data.jsonl"
  path.write_text('{"messages": [{"role": "user", "content": "x"}]}\n{"messages": [\n')
  with pytest.raises(ValueError, match="data.jsonl:2"):
    read_examples(path)
