"""`mctrain stats`: what a set of traces holds, before anything is exported."""

from .selection import TraceFacts
from .table import render_table
from .traces import Trace, find_traces

STATUSES = ("ok", "error", "timeout", "cancelled")
TOOL_STATUSES = ("ok", "partial", "failed", "blocked", "cancelled")
NO_END = "(no end)"
NEVER_RAN = "(no tool_end)"


def gather(paths):
  """Counts over every trace at or under `paths`."""
  stats = {
    "traces": 0,
    "tracesByTrainingUse": {},
    "tracesByScenarioVerdict": {},
    "tracesNotEnded": 0,
    "tracesTruncated": 0,
    "skippedLines": 0,
    "calls": {},
    "directives": {},
    "toolCalls": {},
    "labels": {},
    "models": {},
  }
  for directory in find_traces(paths):
    trace = Trace(directory)
    facts = TraceFacts(trace)
    manifest = trace.manifest or {}
    stats["traces"] += 1
    _add(stats["tracesByTrainingUse"], trace.training_use if trace.manifest else "(no manifest)")
    if trace.scenario:
      _add(stats["tracesByScenarioVerdict"], str(trace.scenario.get("verdict")))
    stats["tracesNotEnded"] += 0 if manifest.get("endedAt") else 1
    stats["tracesTruncated"] += 1 if manifest.get("truncated") else 0
    stats["skippedLines"] += trace.skipped_lines

    for call in trace.calls:
      row = stats["calls"].setdefault((str(call.get("role")), str(call.get("kind"))), {})
      _add(row, str(call.get("status")))
      if call.get("callId") in facts.dropped:
        _add(row, "dropped")
      _add(stats["models"], (str(call.get("provider")), str(call.get("model"))))
      for tool in facts.tool_statuses(call):
        _add(stats["toolCalls"].setdefault(str(tool["name"]), {}), tool["status"] or NEVER_RAN)

    started = {event.get("directiveId") for event in trace.events if event.get("type") == "directive_start"}
    for directive_id in started | set(facts.directive_ends):
      end = facts.directive_ends.get(directive_id)
      _add(stats["directives"], str(end.get("outcome")) if end else NO_END)

    for label in trace.labels:
      _add(stats["labels"], str(label.get("rating")))

  # JSON has no tuple keys.
  stats["calls"] = [
    {"role": role, "kind": kind, **counts} for (role, kind), counts in sorted(stats["calls"].items())
  ]
  stats["models"] = [
    {"provider": provider, "model": model, "calls": count}
    for (provider, model), count in sorted(stats["models"].items(), key=lambda item: (-item[1], item[0]))
  ]
  return stats


def _add(table, key):
  table[key] = table.get(key, 0) + 1


def render(stats):
  """The counts as text tables."""
  parts = []
  parts.append(
    render_table(
      ["traces", "count"],
      [["all", stats["traces"]]]
      + [[f"trainingUse {use}", count] for use, count in sorted(stats["tracesByTrainingUse"].items())]
      + [
        [f"scenario {verdict}", count] for verdict, count in sorted(stats["tracesByScenarioVerdict"].items())
      ]
      + [["not ended (process killed)", stats["tracesNotEnded"]]]
      + [["stopped at the size cap", stats["tracesTruncated"]]]
      + [["log lines skipped (cut off)", stats["skippedLines"]]],
    )
  )
  other = sorted({key for row in stats["calls"] for key in row} - {"role", "kind", "dropped", *STATUSES})
  columns = [*STATUSES, *other, "dropped"]
  parts.append(
    render_table(
      ["role", "kind", *columns],
      [[row["role"], row["kind"], *(row.get(column, 0) for column in columns)] for row in stats["calls"]],
      title="Model calls by status (dropped: the reply came back and the game did not use it)",
    )
  )
  parts.append(
    render_table(
      ["outcome", "count"],
      sorted(stats["directives"].items(), key=lambda item: (-item[1], item[0])),
      title="Directives by outcome",
    )
  )
  extra = sorted({key for row in stats["toolCalls"].values() for key in row} - {*TOOL_STATUSES, NEVER_RAN})
  columns = [*TOOL_STATUSES, *extra, NEVER_RAN]
  parts.append(
    render_table(
      ["tool", *columns],
      [
        [name, *(row.get(column, 0) for column in columns)]
        for name, row in sorted(
          stats["toolCalls"].items(), key=lambda item: (-sum(item[1].values()), item[0])
        )
      ],
      title="Tool calls by status",
    )
  )
  parts.append(
    render_table(
      ["provider", "model", "calls"],
      [[row["provider"], row["model"], row["calls"]] for row in stats["models"]],
      title="Model calls by model",
    )
  )
  if stats["labels"]:
    parts.append(render_table(["rating", "count"], sorted(stats["labels"].items()), title="Labels by rating"))
  return "\n\n".join(parts)
