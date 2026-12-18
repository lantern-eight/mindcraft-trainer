import json

import pytest

from mctrain.traces import BlobNameError, Trace, find_traces, list_traces, read_lines
from tracebuilder import TraceBuilder, simple_trace


def test_reads_a_trace_whole(tmp_path):
  builder = TraceBuilder(tmp_path, "20270115-080000-aaaa")
  builder.directive("d1", steps=2)
  builder.label({"callId": "c2"}, "up")
  builder.scenario("pass")
  trace = Trace(builder.write())

  assert trace.run_id == "20270115-080000-aaaa"
  assert trace.manifest["botName"] == "Pebble"
  assert trace.training_use == "allowed"
  assert [call["callId"] for call in trace.calls] == ["c1", "c2", "c3"]
  assert trace.events[0]["type"] == "run_start"
  assert trace.labels[0]["rating"] == "up"
  assert trace.scenario["verdict"] == "pass"
  assert trace.decisions == []
  assert trace.skipped_lines == 0


def test_blobs_are_read_by_name(tmp_path):
  builder = TraceBuilder(tmp_path, "20270115-080000-aaaa")
  call_id = builder.call(system="Be brief.")
  trace = Trace(builder.write())
  call = next(call for call in trace.calls if call["callId"] == call_id)

  assert trace.text(call["system"]) == "Be brief."
  assert trace.json(call["tools"])[0]["function"]["name"] == "collectBlocks"
  assert trace.blob("0" * 64 + ".txt") is None
  assert trace.json(call["system"]) is None


@pytest.mark.parametrize(
  "name",
  ["../manifest.json", "blobs/x.txt", "/etc/hostname", "a" * 64, "A" * 64 + ".txt", "", None, 7],
)
def test_a_blob_name_that_is_a_path_is_refused(tmp_path, name):
  trace = Trace(simple_trace(tmp_path, "20270115-080000-aaaa").dir)
  with pytest.raises(BlobNameError):
    trace.blob(name)


def test_a_cut_off_last_line_is_skipped(tmp_path):
  builder = TraceBuilder(tmp_path, "20270115-080000-aaaa")
  builder.directive("d1", steps=2)
  builder.raw_tail["calls.jsonl"] = '{"callId":"c4","role":"task","mess'
  trace = Trace(builder.write())

  assert [call["callId"] for call in trace.calls] == ["c1", "c2", "c3"]
  assert trace.skipped_lines == 1


def test_a_line_cut_inside_a_character_is_skipped(tmp_path):
  path = tmp_path / "events.jsonl"
  path.write_bytes(b'{"seq":1}\n' + '{"seq":2,"text":"é'.encode()[:-1])
  assert read_lines(path) == ([{"seq": 1}], 1)


def test_unknown_fields_and_files_are_left_alone(tmp_path):
  builder = TraceBuilder(tmp_path, "20270115-080000-aaaa")
  builder.call(somethingNew={"a": 1})
  builder.manifest["laterField"] = True
  directory = builder.write()
  (directory / "extra.jsonl").write_text("{}\n")
  trace = Trace(directory)

  assert trace.calls[0]["somethingNew"] == {"a": 1}
  assert trace.manifest["laterField"] is True


def test_a_trace_without_a_manifest_has_no_permission(tmp_path):
  directory = simple_trace(tmp_path, "20270115-080000-aaaa").dir
  (directory / "manifest.json").write_text('{"schema": 1, "sessio')
  trace = Trace(directory)

  assert trace.manifest is None
  assert trace.run_id == "20270115-080000-aaaa"
  assert trace.training_use == "not_allowed"


def test_traces_are_found_at_any_depth_oldest_first(tmp_path):
  later = simple_trace(tmp_path / "bots" / "Pebble" / "training" / "traces", "20270116-080000-bbbb").dir
  first = simple_trace(tmp_path / "bots" / "Moss" / "training" / "traces", "20270115-080000-aaaa").dir
  (tmp_path / "bots" / "Moss" / "notes").mkdir()

  assert find_traces([tmp_path]) == [first, later]
  assert find_traces([first]) == [first]
  assert find_traces([tmp_path, later, first]) == [first, later]
  assert list_traces(later.parent) == [later]
  assert list_traces(tmp_path / "missing") == []
  with pytest.raises(FileNotFoundError, match="missing"):
    find_traces([tmp_path / "missing"])


def test_the_fixture_writes_lines_the_way_the_recorder_does(tmp_path):
  directory = simple_trace(tmp_path, "20270115-080000-aaaa").dir
  lines = (directory / "calls.jsonl").read_text().splitlines()
  assert all(json.loads(line)["callId"] for line in lines)
  assert ", " not in lines[0].split('"messages"')[0]
