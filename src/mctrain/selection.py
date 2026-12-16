"""Which calls of a session may become examples, and what happened around each one.

A call's line holds the request and the reply. Whether the reply was used, whether its tools worked and how
the work came out are in other records that name the call: `reply_dropped` and `tool_end` events, the
`directive_end` of the directive it worked on, the session's `scenario.json`, and `labels.jsonl`.
"""

from dataclasses import dataclass

# What `--outcome` accepts. A call passes the outcome filter when any chosen criterion holds.
OUTCOMES = ("directive-done", "scenario-pass", "label-good")

# `tool_end` statuses that mean the tool call itself went wrong. `cancelled` is the game stopping the work,
# and `partial` did part of what was asked.
FAILED_TOOL_STATUSES = ("failed", "blocked")

# A number rating at or below this is a bad label.
BAD_RATING_MAX = 2


@dataclass(frozen=True)
class Selection:
  """The filters a command applies. The defaults are `mctrain export`'s."""

  roles: tuple = ("task",)
  kinds: tuple = ("tools",)
  # Take sessions whose manifest does not say `trainingUse: allowed`. For private experiments only.
  include_not_allowed: bool = False
  # Keep only calls that ended `ok` with a reply the game used. Relabeling turns this off: it needs the
  # request, whatever became of the student's reply.
  require_used_reply: bool = True
  # Criteria from OUTCOMES. Empty turns outcome filtering off.
  outcomes: tuple = ("directive-done", "scenario-pass")
  # A number rating at or above this is a good label.
  min_rating: int = 4
  drop_failed_tools: bool = False


def rating_kind(rating, min_rating=4):
  """`good`, `bad` or None for a label's rating: `up`, `down` or a number from 1 to 5."""
  if rating == "up":
    return "good"
  if rating == "down":
    return "bad"
  if isinstance(rating, bool) or not isinstance(rating, (int, float)):
    return None
  if rating >= min_rating:
    return "good"
  return "bad" if rating <= BAD_RATING_MAX else None


def session_skip_reason(session, selection):
  """Why a whole session is left out, or None when it may be used."""
  if session.manifest is None:
    return "no_manifest"
  # A harness that broke says nothing about the model. Such a run is never used.
  if (session.scenario or {}).get("verdict") == "error":
    return "scenario_error"
  if session.training_use != "allowed" and not selection.include_not_allowed:
    return "training_use_not_allowed"
  return None


class SessionFacts:
  """One session's events, scenario and labels, indexed by the call they are about."""

  def __init__(self, session):
    self.session = session
    self.dropped = {}
    self.directive_ends = {}
    self.started_by = {}
    self.tool_ends = {}
    self.labels = {}

    # Tool call IDs come from the provider, and some providers reuse them within a session. An ID names a
    # call only when one call made it.
    owners = {}
    for call in session.calls:
      for tool_call in _tool_calls(call):
        owners.setdefault(tool_call.get("id"), set()).add(call.get("callId"))
    self.tool_call_owner = {tool_id: next(iter(ids)) for tool_id, ids in owners.items() if len(ids) == 1}

    for event in session.events:
      kind = event.get("type")
      if kind == "reply_dropped" and event.get("callId"):
        self.dropped.setdefault(event["callId"], event.get("reason") or "")
      elif kind == "directive_end" and event.get("directiveId"):
        self.directive_ends[event["directiveId"]] = event
      elif kind == "directive_start" and event.get("byCall"):
        self.started_by.setdefault(event["byCall"], []).append(event.get("directiveId"))
      elif kind == "tool_end":
        call_id = event.get("callId") or self.tool_call_owner.get(event.get("toolCallId"))
        if call_id:
          self.tool_ends.setdefault(call_id, []).append(event)

    for label in session.labels:
      target = label.get("target")
      if not isinstance(target, dict):
        continue
      if target.get("callId"):
        key = ("call", target["callId"])
      elif target.get("toolCallId"):
        # A rating of a tool call is a rating of the reply that made it.
        owner = self.tool_call_owner.get(target["toolCallId"])
        key = ("call", owner) if owner else None
      elif target.get("directiveId"):
        key = ("directive", target["directiveId"])
      elif target.get("session"):
        key = ("session", None)
      else:
        key = None
      if key:
        self.labels.setdefault(key, []).append(label)

  def label_of(self, call):
    """The label that decides for a call, as `(label, level)`, or `(None, None)`.

    A label on the call counts before one on its directive, which counts before one on the session. Among
    labels at one level the latest wins.
    """
    directive_id = (call.get("ctx") or {}).get("directiveId")
    for level, key in (("call", call.get("callId")), ("directive", directive_id), ("session", None)):
      if level != "session" and not key:
        continue
      labels = self.labels.get((level, key))
      if labels:
        return sorted(labels, key=lambda label: _number(label.get("ts")))[-1], level
    return None, None

  def tool_statuses(self, call):
    """`{name, status}` for each tool call of the reply, in order. `status` is None for one that never ran."""
    ends = {}
    for event in self.tool_ends.get(call.get("callId"), []):
      ends.setdefault(event.get("toolCallId"), event)
    return [
      {"name": tool_call.get("name"), "status": (ends.get(tool_call.get("id")) or {}).get("status")}
      for tool_call in _tool_calls(call)
    ]

  def outcome_of(self, call):
    """The outcome facts recorded for a call, as an example's `meta.outcome` carries them."""
    facts = {}
    directive_id = (call.get("ctx") or {}).get("directiveId")
    if directive_id:
      end = self.directive_ends.get(directive_id) or {}
      facts["directive"] = {"id": directive_id, "outcome": end.get("outcome"), "steps": end.get("steps")}
    started = self.started_by.get(call.get("callId"))
    if started:
      facts["started"] = [
        {"id": started_id, "outcome": (self.directive_ends.get(started_id) or {}).get("outcome")}
        for started_id in started
      ]
    scenario = self.session.scenario
    if scenario:
      facts["scenario"] = {"id": scenario.get("scenarioId"), "verdict": scenario.get("verdict")}
    tools = self.tool_statuses(call)
    if tools:
      facts["tools"] = tools
    label, level = self.label_of(call)
    if label:
      facts["label"] = {"rating": label.get("rating"), "by": label.get("by"), "on": level}
    return facts

  def drop_reason(self, call, selection):
    """Why a call of a selected role and kind is not an example, or None when it is one."""
    if selection.require_used_reply:
      status = call.get("status")
      if status != "ok":
        return f"status_{status}"
      if call.get("callId") in self.dropped:
        return "reply_dropped"
      reply = call.get("reply")
      if not isinstance(reply, dict) or not (str(reply.get("content") or "").strip() or _tool_calls(call)):
        return "empty_reply"
    if selection.outcomes:
      label, _level = self.label_of(call)
      kind = rating_kind(label.get("rating"), selection.min_rating) if label else None
      if kind == "bad":
        return "label_bad"
      directive_id = (call.get("ctx") or {}).get("directiveId")
      passed = {
        "directive-done": (self.directive_ends.get(directive_id) or {}).get("outcome") == "done",
        "scenario-pass": (self.session.scenario or {}).get("verdict") == "pass",
        "label-good": kind == "good",
      }
      if not any(passed[name] for name in selection.outcomes):
        return "outcome"
    if selection.drop_failed_tools:
      statuses = [tool["status"] for tool in self.tool_statuses(call) if tool["status"]]
      if statuses and all(status in FAILED_TOOL_STATUSES for status in statuses):
        return "tools_failed"
    return None


def is_selected(call, selection):
  """Whether a call is of a role and kind the selection asks for."""
  return call.get("role") in selection.roles and call.get("kind") in selection.kinds


def _tool_calls(call):
  reply = call.get("reply")
  calls = reply.get("toolCalls") if isinstance(reply, dict) else None
  return [tool_call for tool_call in calls or [] if isinstance(tool_call, dict)]


def _number(value):
  return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0
