"""`mctrain score`: how closely a model's replies match the recorded ones, without playing the game.

Each example's request (its messages without the final assistant message, and its tools) is sent to an
OpenAI-compatible endpoint, and the reply is compared with the recorded reply: did it call a tool in a form
the agent can run, the same tool, with the same arguments. Agreement with a recording is not the same as
playing well (another tool can be just as right), so read it as a cheap first check, not as a verdict.
"""

import hashlib
import json
import statistics
from pathlib import Path

from . import __version__
from .client import EndpointError, ask_all, parse_reply, public_url
from .export import read_examples
from .table import render_table

JSON_TYPES = {
  "string": lambda value: isinstance(value, str),
  "boolean": lambda value: isinstance(value, bool),
  "integer": lambda value: _is_number(value) and float(value).is_integer(),
  "number": lambda value: _is_number(value),
  "array": lambda value: isinstance(value, list),
  "object": lambda value: isinstance(value, dict),
  "null": lambda value: value is None,
}


def _is_number(value):
  return isinstance(value, (int, float)) and not isinstance(value, bool)


def same_value(a, b):
  """Whether two JSON values are equal. `1` equals `1.0`; `true` does not equal `1`."""
  if isinstance(a, bool) or isinstance(b, bool):
    return isinstance(a, bool) and isinstance(b, bool) and a == b
  if _is_number(a) and _is_number(b):
    return a == b
  if isinstance(a, dict) and isinstance(b, dict):
    return a.keys() == b.keys() and all(same_value(a[key], b[key]) for key in a)
  if isinstance(a, list) and isinstance(b, list):
    return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b, strict=True))
  return type(a) is type(b) and a == b


def argument_problems(arguments, tool):
  """What a tool's own schema finds wrong with a call's arguments. A light check: required names, names
  the schema does not allow, and the basic type of each value."""
  schema = ((tool or {}).get("function") or {}).get("parameters")
  if not isinstance(schema, dict):
    return []
  properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
  problems = [f"missing {name}" for name in schema.get("required") or [] if name not in arguments]
  for name, value in arguments.items():
    if name not in properties:
      if schema.get("additionalProperties") is False:
        problems.append(f"unknown {name}")
      continue
    expected = properties[name].get("type") if isinstance(properties[name], dict) else None
    kinds = expected if isinstance(expected, list) else [expected]
    checks = [JSON_TYPES[kind] for kind in kinds if kind in JSON_TYPES]
    if checks and not any(check(value) for check in checks):
      problems.append(f"{name} is not {expected}")
  return problems


def expected_calls(example):
  """The recorded reply's tool calls as `{name, arguments}`."""
  return [
    {"name": call["name"], "arguments": call["arguments"]}
    for call in parse_reply(example["messages"][-1])["tool_calls"]
  ]


def compare(example, reply):
  """One example's result: what was expected, what came back, and how they agree.

  `reply` is a parsed reply (client.parse_reply).
  """
  tools = {
    tool["function"]["name"]: tool
    for tool in example.get("tools") or []
    if isinstance(tool, dict) and isinstance(tool.get("function"), dict) and "name" in tool["function"]
  }
  expected = expected_calls(example)
  got = [{"name": call["name"], "arguments": call["arguments"]} for call in reply["tool_calls"]]
  result = {"expected": expected, "got": got}
  if reply["malformed"]:
    result["malformed"] = reply["malformed"]
  if not expected:
    # The recorded reply was text. All there is to agree on is that no tool was called.
    result["sameKind"] = not got and not reply["malformed"]
    return result

  result["wellFormed"] = bool(got) and not reply["malformed"]
  result["knownTools"] = result["wellFormed"] and all(call["name"] in tools for call in got)
  problems = [
    f"{call['name']}: {problem}"
    for call in got
    for problem in argument_problems(call["arguments"], tools.get(call["name"]))
  ]
  result["validArguments"] = result["knownTools"] and not problems
  if problems:
    result["argumentProblems"] = problems
  result["sameTools"] = [call["name"] for call in got] == [call["name"] for call in expected]

  calls = []
  for index, want in enumerate(expected):
    have = got[index] if index < len(got) else None
    paired = {"name": want["name"], "sameTool": bool(have) and have["name"] == want["name"]}
    if paired["sameTool"]:
      names = sorted(set(want["arguments"]) | set(have["arguments"]))
      right = [
        name
        for name in names
        if name in want["arguments"]
        and name in have["arguments"]
        and same_value(want["arguments"][name], have["arguments"][name])
      ]
      paired["argumentsMatched"], paired["argumentsTotal"] = len(right), len(names)
      paired["sameArguments"] = len(right) == len(names)
    else:
      paired["sameArguments"] = False
    calls.append(paired)
  result["calls"] = calls
  result["sameArguments"] = result["sameTools"] and all(call["sameArguments"] for call in calls)
  return result


def _rate(count, total):
  return round(count / total, 4) if total else None


def _spread(values):
  if not values:
    return None
  ordered = sorted(values)
  return {
    "mean": round(statistics.fmean(ordered), 1),
    "p50": round(ordered[len(ordered) // 2], 1),
    "p90": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))], 1),
    "max": round(ordered[-1], 1),
  }


def summarize(results):
  """Totals over the per-example results: the summary, and a breakdown by the recorded tool."""
  answered = [result for result in results if "error" not in result]
  with_calls = [result for result in answered if result["expected"]]
  text_only = [result for result in answered if not result["expected"]]
  total = len(with_calls)
  paired = [call for result in with_calls for call in result["calls"]]
  matched = sum(call.get("argumentsMatched", 0) for call in paired)
  compared = sum(call.get("argumentsTotal", 0) for call in paired)
  summary = {
    "examples": len(results),
    "errors": len(results) - len(answered),
    "expectingToolCalls": total,
    "wellFormed": _rate(sum(result["wellFormed"] for result in with_calls), total),
    "knownTools": _rate(sum(result["knownTools"] for result in with_calls), total),
    "validArguments": _rate(sum(result["validArguments"] for result in with_calls), total),
    "sameTools": _rate(sum(result["sameTools"] for result in with_calls), total),
    "sameArguments": _rate(sum(result["sameArguments"] for result in with_calls), total),
    # Over the calls where the tool matched: how many of their arguments had the recorded value.
    "argumentAccuracy": _rate(matched, compared),
    "expectingText": len(text_only),
    "textAgreed": _rate(sum(result["sameKind"] for result in text_only), len(text_only)),
    "latencyMs": _spread([result["latencyMs"] for result in answered]),
  }
  for field in ("promptTokens", "completionTokens"):
    values = [result[field] for result in answered if isinstance(result.get(field), (int, float))]
    summary[field] = {"total": sum(values), "mean": round(statistics.fmean(values), 1)} if values else None

  by_tool = {}
  for call in paired:
    row = by_tool.setdefault(
      call["name"],
      {"calls": 0, "sameTool": 0, "sameArguments": 0, "argumentsMatched": 0, "argumentsTotal": 0},
    )
    row["calls"] += 1
    row["sameTool"] += call["sameTool"]
    row["sameArguments"] += call["sameArguments"]
    row["argumentsMatched"] += call.get("argumentsMatched", 0)
    row["argumentsTotal"] += call.get("argumentsTotal", 0)
  return summary, dict(sorted(by_tool.items(), key=lambda item: (-item[1]["calls"], item[0])))


def score(client, dataset_path, limit=None, workers=1, progress=None):
  """Scores the endpoint's model against a dataset file and returns the report."""
  data = Path(dataset_path).read_bytes()
  examples = read_examples(dataset_path)
  if limit is not None:
    examples = examples[:limit]
  for example in examples:
    if example["messages"][-1].get("role") != "assistant":
      raise ValueError(f"{dataset_path}: an example does not end with an assistant message")
  requests = [(example["messages"][:-1], example.get("tools") or []) for example in examples]

  results = []
  for example, answer in zip(examples, ask_all(client, requests, workers), strict=True):
    meta = example.get("meta") or {}
    result = {key: meta[key] for key in ("sessionId", "callId", "role") if key in meta}
    if isinstance(answer, EndpointError):
      result["error"] = str(answer)
    else:
      result.update(compare(example, parse_reply(answer.message)))
      result["latencyMs"] = round(answer.latency_ms, 1)
      for field, key in (("promptTokens", "prompt_tokens"), ("completionTokens", "completion_tokens")):
        if isinstance(answer.usage.get(key), (int, float)):
          result[field] = answer.usage[key]
    results.append(result)
    if progress:
      progress(len(results), len(examples))

  summary, by_tool = summarize(results)
  return {
    "mctrain": __version__,
    "endpoint": {"url": public_url(client.url), "model": client.model, "params": client.params},
    "dataset": {
      "file": Path(dataset_path).name,
      "sha256": hashlib.sha256(data).hexdigest(),
      "scored": len(examples),
    },
    "summary": summary,
    "byTool": by_tool,
    "results": results,
  }


def render(report):
  """The report's summary and per-tool breakdown as text."""
  summary = report["summary"]
  rows = [
    ["examples", summary["examples"]],
    ["errors (no usable answer)", summary["errors"]],
    ["expecting tool calls", summary["expectingToolCalls"]],
    ["  well-formed tool call", summary["wellFormed"]],
    ["  tools that were offered", summary["knownTools"]],
    ["  arguments fit the schema", summary["validArguments"]],
    ["  same tools as recorded", summary["sameTools"]],
    ["  same tools and arguments", summary["sameArguments"]],
    ["  arguments right, where the tool matched", summary["argumentAccuracy"]],
  ]
  if summary["expectingText"]:
    rows += [["expecting text", summary["expectingText"]], ["  answered with text", summary["textAgreed"]]]
  if summary["latencyMs"]:
    latency = summary["latencyMs"]
    rows.append(["latency ms (mean / p50 / p90)", f"{latency['mean']} / {latency['p50']} / {latency['p90']}"])
  for field, label in (("promptTokens", "prompt tokens"), ("completionTokens", "completion tokens")):
    if summary[field]:
      rows.append([f"{label} (total / mean)", f"{summary[field]['total']} / {summary[field]['mean']}"])
  parts = [
    render_table(
      [f"{report['endpoint']['model']}", "value"], [[label, _show(value)] for label, value in rows]
    )
  ]
  if report["byTool"]:
    parts.append(
      render_table(
        ["recorded tool", "calls", "same tool", "same arguments", "arguments right"],
        [
          [
            name,
            row["calls"],
            _rate(row["sameTool"], row["calls"]),
            _rate(row["sameArguments"], row["calls"]),
            _rate(row["argumentsMatched"], row["argumentsTotal"]),
          ]
          for name, row in report["byTool"].items()
        ],
      )
    )
  return "\n\n".join(parts)


def _show(value):
  if value is None:
    return "-"
  return f"{value:.3f}" if isinstance(value, float) else str(value)


def write_report(report, path):
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  Path(path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
