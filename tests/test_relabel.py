import json

import pytest

from mctrain.cli import main
from mctrain.export import read_examples
from stubserver import StubServer, completion
from tracebuilder import SessionBuilder, simple_session, tool_call

SID = "20270115-080000-aaaa"


def student_session(root, session_id=SID, **options):
  """A student's session: two steps that worked, then a failed call, a dropped reply and a repeat."""
  builder = SessionBuilder(root, session_id, model="student-v1", **options)
  first, second = builder.directive("d1", steps=2, outcome="blocked")
  history = [{"role": "user", "content": "Craft a torch."}]
  failed = builder.call(messages=history, status="error", ctx={"directiveId": "d2", "step": 1})
  retry = builder.call(messages=history, ctx={"directiveId": "d2", "step": 1}, retryOf=failed)
  dropped = builder.call(
    messages=[{"role": "user", "content": "Come back."}],
    reply={"content": "", "toolCalls": [tool_call("t9", "taskDone", {"summary": "No."})]},
    ctx={"directiveId": "d2", "step": 2},
  )
  builder.event("reply_dropped", callId=dropped, reason="interrupted")
  builder.write()
  return {"first": first, "second": second, "failed": failed, "retry": retry, "dropped": dropped}


def teacher(body):
  last = body["messages"][-2]["content"] if body["messages"][-1]["content"].startswith("CURRENT") else ""
  if last == "Come back.":
    return completion(
      "<think>Easy.</think>On my way.", [("taskDone", {"summary": "Returned."})], model="teacher-big-0101"
    )
  if any(tool["function"]["name"] == "directTask" for tool in body["tools"]):
    return completion("", [("directTask", {"objective": "Collect logs."})], model="teacher-big")
  return completion("", [("collectBlocks", {"type": "oak_log", "num": 2})], model="teacher-big")


def run(tmp_path, stub, *extra, out="teacher.jsonl"):
  args = [
    "relabel",
    str(tmp_path / "traces"),
    "--out",
    str(tmp_path / out),
    "--url",
    stub.url,
    "--model",
    "teacher-big",
  ]
  return main([*args, *extra])


def test_relabel_refuses_until_the_user_states_the_teachers_terms_allow_it(tmp_path, capsys):
  student_session(tmp_path / "traces")
  with StubServer(teacher) as stub:
    assert run(tmp_path, stub) == 2
  refusal = capsys.readouterr().err
  assert "--teacher-terms-allow-training" in refusal and "terms" in refusal and "license" in refusal
  assert stub.requests == []
  assert not (tmp_path / "teacher.jsonl").exists()


def test_relabel_sends_each_student_request_and_writes_the_teachers_reply(tmp_path, capsys):
  calls = student_session(tmp_path / "traces")
  with StubServer(teacher) as stub:
    assert run(tmp_path, stub, "--teacher-terms-allow-training") == 0
  examples = read_examples(tmp_path / "teacher.jsonl")

  # Every state the student reached is relabeled, whatever became of its own reply. The repeated request
  # is sent once.
  assert [e["meta"]["callId"] for e in examples] == [
    calls["first"],
    calls["second"],
    calls["failed"],
    calls["dropped"],
  ]
  assert len(stub.requests) == 4
  for request, example in zip(stub.requests, examples, strict=True):
    assert request["body"]["messages"] == example["messages"][:-1]
    assert request["body"]["tools"] == example["tools"]
    assert request["body"]["model"] == "teacher-big"

  second = examples[1]
  assert second["messages"][-1]["tool_calls"][0]["function"] == {
    "name": "collectBlocks",
    "arguments": '{"type":"oak_log","num":2}',
  }
  assert second["meta"] == {
    "sessionId": SID,
    "callId": calls["second"],
    "role": "task",
    "kind": "tools",
    "model": "teacher-big",
    "trainingUse": "allowed",
    "ctx": {"directiveId": "d1", "step": 2},
    "relabel": {
      "teacher": "teacher-big",
      "teacherTermsAllowTraining": True,
      "studentProvider": "ollama",
      "studentModel": "student-v1",
      "studentStatus": "ok",
    },
  }
  assert examples[2]["meta"]["relabel"]["studentStatus"] == "error"
  assert examples[3]["meta"]["relabel"]["teacherServedModel"] == "teacher-big-0101"
  assert examples[3]["messages"][-1]["content"] == "<think>Easy.</think>On my way."
  printed = capsys.readouterr().out
  assert "same_request" in printed and "wrote 4 examples" in printed


def test_teacher_answers_that_cannot_be_examples_are_counted(tmp_path, capsys):
  simple_session(tmp_path / "traces", SID, steps=5)
  answers = iter(
    [
      completion("", [("collectBlocks", '{"type": ')]),
      completion("", [("flyToTheMoon", {})]),
      completion("I would collect logs."),
      completion(""),
      (400, {"error": "context too long"}),
    ]
  )
  with StubServer(lambda body: next(answers)) as stub:
    assert run(tmp_path, stub, "--teacher-terms-allow-training") == 0
  captured = capsys.readouterr()
  assert (tmp_path / "teacher.jsonl").read_text() == ""
  for reason in (
    "teacher_malformed_tool_call",
    "teacher_unknown_tool",
    "teacher_called_no_tool",
    "teacher_empty_reply",
    "teacher_error",
  ):
    assert reason in captured.out
  assert "context too long" in captured.err

  with StubServer(lambda body: completion("I would collect logs.")) as stub:
    code = run(
      tmp_path, stub, "--teacher-terms-allow-training", "--keep-text-replies", "--limit", "1", "--overwrite"
    )
  assert code == 0
  [example] = read_examples(tmp_path / "teacher.jsonl")
  assert example["messages"][-1] == {"role": "assistant", "content": "I would collect logs."}


def test_relabel_keeps_the_session_rules_of_export(tmp_path, capsys):
  student_session(tmp_path / "traces", training_use="not_allowed")
  broken = SessionBuilder(tmp_path / "traces", "20270116-080000-bbbb")
  broken.directive("d1")
  broken.scenario("error")
  broken.write()
  with StubServer(teacher) as stub:
    assert run(tmp_path, stub, "--teacher-terms-allow-training") == 0
    assert stub.requests == []
    printed = capsys.readouterr().out
    assert "training_use_not_allowed" in printed and "scenario_error" in printed

    extra = [
      "--include-sessions-not-allowed-for-training",
      "--overwrite",
      "--roles",
      "brain",
      "--think",
      "strip",
    ]
    assert run(tmp_path, stub, "--teacher-terms-allow-training", *extra, "--keep-text-replies") == 0
  [example] = read_examples(tmp_path / "teacher.jsonl")
  assert example["meta"]["role"] == "brain" and example["meta"]["trainingUseOverridden"] is True


def test_relabel_can_stop_and_continue(tmp_path, capsys):
  student_session(tmp_path / "traces")
  with StubServer(teacher) as stub:
    assert run(tmp_path, stub, "--teacher-terms-allow-training", "--limit", "1") == 0
    assert "stopped at --limit 1" in capsys.readouterr().out
    assert run(tmp_path, stub, "--teacher-terms-allow-training") == 1
    assert "exists" in capsys.readouterr().err
    assert run(tmp_path, stub, "--teacher-terms-allow-training", "--resume") == 0
    assert len(stub.requests) == 4
  assert len(read_examples(tmp_path / "teacher.jsonl")) == 4


def test_a_dry_run_counts_without_sending(tmp_path, capsys):
  student_session(tmp_path / "traces")
  with StubServer(teacher) as stub:
    assert run(tmp_path, stub, "--dry-run") == 0
    assert stub.requests == []
  assert "4 requests would be sent" in capsys.readouterr().out
  assert not (tmp_path / "teacher.jsonl").exists()


def test_relabeled_examples_can_be_scrubbed(tmp_path, capsys):
  student_session(tmp_path / "traces", bot="Pebble", players=["Juniper"])
  with StubServer(
    lambda body: completion("Coming, Juniper.", [("taskDone", {"summary": "Pebble met Juniper."})])
  ) as stub:
    assert run(tmp_path, stub, "--teacher-terms-allow-training", "--scrub") == 0
  text = (tmp_path / "teacher.jsonl").read_text()
  assert "Juniper" not in text and "Pebble" not in text
  first = json.loads(text.splitlines()[0])
  assert first["messages"][-1]["content"] == "Coming, Player1."
  assert first["meta"]["scrubbed"] is True


@pytest.mark.parametrize("flag", ["--no-outcome-filter", "--outcome"])
def test_relabel_has_no_outcome_filter(flag):
  with pytest.raises(SystemExit):
    main(["relabel", "traces", "--out", "x.jsonl", "--url", "http://localhost:1/v1", "--model", "m", flag])
