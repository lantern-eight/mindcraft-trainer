import json

from mctrain.cli import main
from mctrain.stats import gather, render
from tracebuilder import SessionBuilder, simple_session, tool_call


def build(tmp_path):
  builder = SessionBuilder(tmp_path, "20270115-080000-aaaa")
  builder.directive("d1", steps=2, outcome="done")
  first, second = builder.directive("d2", steps=2, outcome="blocked")
  builder.event("reply_dropped", callId=second, reason="interrupted")
  builder.call(status="error")
  unfinished = builder.call(
    reply={"content": "", "toolCalls": [tool_call("t9", "craftRecipe", {"recipe_name": "torch"})]}
  )
  builder.event("directive_start", directiveId="d3", objective="Unfinished.", byCall=unfinished)
  builder.label({"callId": first}, "up")
  builder.scenario("pass")
  builder.raw_tail["events.jsonl"] = '{"seq": 99, "ty'
  builder.write()
  simple_session(tmp_path, "20270116-080000-bbbb", training_use="not_allowed")
  killed = SessionBuilder(tmp_path, "20270117-080000-cccc")
  del killed.manifest["endedAt"]
  killed.write()


def test_stats_count_what_the_traces_hold(tmp_path):
  build(tmp_path)
  stats = gather([tmp_path])

  assert stats["sessions"] == 3
  assert stats["sessionsByTrainingUse"] == {"allowed": 2, "not_allowed": 1}
  assert stats["sessionsByScenarioVerdict"] == {"pass": 1}
  assert stats["sessionsNotEnded"] == 1
  assert stats["skippedLines"] == 1
  assert stats["calls"] == [
    {"role": "brain", "kind": "tools", "ok": 3},
    {"role": "task", "kind": "tools", "ok": 7, "dropped": 1, "error": 1},
  ]
  assert stats["directives"] == {"done": 2, "blocked": 1, "(no end)": 1}
  assert stats["toolCalls"]["collectBlocks"] == {"ok": 3}
  assert stats["toolCalls"]["taskDone"] == {"ok": 3}
  assert stats["toolCalls"]["craftRecipe"] == {"(no tool_end)": 1}
  assert stats["toolCalls"]["directTask"] == {"(no tool_end)": 3}
  assert stats["labels"] == {"up": 1}
  assert stats["models"] == [{"provider": "ollama", "model": "tiny-open-model", "calls": 11}]


def test_the_stats_command_prints_tables_or_json(tmp_path, capsys):
  build(tmp_path)
  assert main(["stats", str(tmp_path)]) == 0
  printed = capsys.readouterr().out
  assert "trainingUse not_allowed" in printed
  assert "Directives by outcome" in printed and "Tool calls by status" in printed
  assert printed == render(gather([tmp_path])) + "\n"

  assert main(["stats", str(tmp_path), "--json"]) == 0
  assert json.loads(capsys.readouterr().out)["sessions"] == 3


def test_stats_of_nothing_is_a_table_of_zeros(tmp_path):
  assert gather([tmp_path])["sessions"] == 0
  assert "all              " in render(gather([tmp_path]))
