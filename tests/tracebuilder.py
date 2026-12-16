"""Builds made-up session folders in the training-trace format, for tests.

Nothing here comes from a recorded session: the names, the chat and the tools are invented.
"""

import hashlib
import json
from pathlib import Path

TOOLS = [
  {
    "type": "function",
    "function": {
      "name": "collectBlocks",
      "description": "Collect blocks of one type.",
      "parameters": {
        "type": "object",
        "properties": {"type": {"type": "string"}, "num": {"type": "integer"}},
        "required": ["type", "num"],
        "additionalProperties": False,
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "craftRecipe",
      "description": "Craft an item.",
      "parameters": {
        "type": "object",
        "properties": {"recipe_name": {"type": "string"}, "num": {"type": "integer"}},
        "required": ["recipe_name"],
        "additionalProperties": False,
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "taskDone",
      "description": "Report that the task is finished.",
      "parameters": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
      },
    },
  },
]

BRAIN_TOOLS = [
  {
    "type": "function",
    "function": {
      "name": "directTask",
      "description": "Give the Task work.",
      "parameters": {
        "type": "object",
        "properties": {"objective": {"type": "string"}},
        "required": ["objective"],
      },
    },
  },
]


def dumps(value):
  """JSON as JavaScript's JSON.stringify writes it, which is how the recorder writes."""
  return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def tool_call(call_id, name, arguments):
  """A tool call as a reply holds it."""
  return {"id": call_id, "name": name, "arguments": arguments}


def assistant_turn(content, calls):
  """A past assistant turn as the conversation holds it, in OpenAI's shape."""
  turn = {"role": "assistant", "content": content}
  if calls:
    turn["tool_calls"] = [
      {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": dumps(c["arguments"])}}
      for c in calls
    ]
  return turn


class SessionBuilder:
  """Collects one session's records and writes its folder."""

  def __init__(
    self,
    root,
    session_id,
    bot="Pebble",
    players=("Juniper",),
    training_use="allowed",
    model="tiny-open-model",
    provider="ollama",
  ):
    self.dir = Path(root) / session_id
    self.session_id = session_id
    self.bot = bot
    self.model = model
    self.provider = provider
    self.calls = []
    self.events = []
    self.labels = []
    self.scenario_record = None
    self.blobs = {}
    self.ts = 1_800_000_000_000
    self.raw_tail = {}
    self.manifest = {
      "schema": 1,
      "sessionId": session_id,
      "botName": bot,
      "startedAt": "2027-01-15T08:00:00.000Z",
      "endedAt": "2027-01-15T08:10:00.000Z",
      "endpoints": [
        {
          "role": "task",
          "provider": provider,
          "model": model,
          "host": "local",
          "trainingUse": training_use if training_use == "allowed" else "unknown",
          "rule": "my-local-model" if training_use == "allowed" else None,
        }
      ],
      "trainingUse": training_use,
      "players": list(players),
      "edition": "java",
      "minecraftVersion": "1.21.1",
      "mode": {"brain": True, "rp": False, "functionCalling": True},
      "truncated": False,
    }
    self.event("session_start")

  def tick(self):
    self.ts += 1000
    return self.ts

  def blob(self, content, ext=None):
    """Stores a blob and returns its name."""
    if isinstance(content, bytes):
      data, ext = content, ext or "bin"
    elif isinstance(content, str):
      data, ext = content.encode("utf-8"), ext or "txt"
    else:
      data, ext = dumps(content).encode("utf-8"), ext or "json"
    name = f"{hashlib.sha256(data).hexdigest()}.{ext}"
    self.blobs[name] = data
    return name

  def event(self, type, **fields):
    record = {"seq": len(self.events) + 1, "ts": self.tick(), "type": type, **fields}
    self.events.append(record)
    return record["seq"]

  def call(
    self,
    role="task",
    messages=None,
    reply=None,
    tools=TOOLS,
    system=None,
    fresh="CURRENT STATE (fresh, takes precedence over older observations):\nSTATS\n- Health: 20 / 20",
    status="ok",
    kind="tools",
    ctx=None,
    **extra,
  ):
    """Adds one model call and returns its ID."""
    call_id = f"c{len(self.calls) + 1}"
    system = system if system is not None else f"You are the {role} engine for {self.bot}, a Minecraft bot."
    record = {
      "callId": call_id,
      "ts": self.tick(),
      "latencyMs": 420,
      "role": role,
      "kind": kind,
      "provider": self.provider,
      "model": self.model,
      "params": {},
      "system": self.blob(system),
      "messages": messages if messages is not None else [{"role": "user", "content": "Do the task."}],
      "status": status,
      "seq": {"before": len(self.events), "after": len(self.events)},
    }
    if tools:
      record["tools"] = self.blob(tools)
    if fresh:
      record["fresh"] = {"text": fresh, "parts": {"$STATS": fresh}}
    if status == "ok":
      record["reply"] = reply if reply is not None else {"content": "On it.", "toolCalls": []}
    else:
      record["error"] = "The provider failed."
    if ctx:
      record["ctx"] = ctx
    record.update(extra)
    self.calls.append(record)
    return call_id

  def tool_end(self, call_id, tool_call_id, name, status="ok", text="Done."):
    return self.event(
      "tool_end", callId=call_id, toolCallId=tool_call_id, name=name, status=status, text=text, durationMs=12
    )

  def label(self, target, rating, by="human"):
    self.labels.append({"ts": self.tick(), "target": target, "rating": rating, "by": by})

  def scenario(self, verdict, run_id="run-1", scenario_id="craft-table"):
    self.scenario_record = {
      "schema": 1,
      "scenarioId": scenario_id,
      "runId": run_id,
      "seed": 7,
      "verdict": verdict,
      "checks": [{"name": "has_table", "passed": verdict == "pass"}],
    }

  def directive(self, directive_id, objective="Collect three logs.", steps=2, outcome="done", player=None):
    """Adds a Brain call that gives the Task work, the Task's calls for it, and how it ended.

    Each Task step calls `collectBlocks` and the tool call succeeds; the last step calls `taskDone`.
    Returns the IDs of the Task's calls.
    """
    player = player or (self.manifest["players"] or ["Juniper"])[0]
    self.event("chat_in", **{"from": player, "text": objective, "kind": "player"})
    brain_call = tool_call(f"call-{directive_id}-b", "directTask", {"objective": objective})
    brain = self.call(
      role="brain",
      tools=BRAIN_TOOLS,
      messages=[{"role": "user", "content": f"{player}: {objective}"}],
      reply={"content": "", "toolCalls": [brain_call]},
      ctx={"wake": "player_message"},
    )
    self.event("directive_start", directiveId=directive_id, objective=objective, source=player, byCall=brain)
    history = [{"role": "user", "content": objective}]
    made = []
    for step in range(1, steps + 1):
      last = step == steps
      name = "taskDone" if last else "collectBlocks"
      arguments = {"summary": "Collected the logs."} if last else {"type": "oak_log", "num": step}
      call = tool_call(f"call-{directive_id}-{step}", name, arguments)
      text = f"{self.bot} is working for {player}."
      call_id = self.call(
        messages=list(history),
        reply={"content": text, "toolCalls": [call]},
        ctx={"directiveId": directive_id, "step": step},
      )
      made.append(call_id)
      result = "Task completion handed to Brain." if last else f"Collected {step} oak_log for {player}."
      self.tool_end(call_id, call["id"], name, "ok", result)
      history.append(assistant_turn(text, [call]))
      history.append({"role": "tool", "name": name, "tool_call_id": call["id"], "content": result})
    self.event("directive_end", directiveId=directive_id, outcome=outcome, steps=steps, summary="")
    return made

  def write(self):
    """Writes the session's folder and returns its path."""
    self.event("session_end", reason="Stopped.")
    (self.dir / "blobs").mkdir(parents=True, exist_ok=True)
    manifest = {**self.manifest, "calls": len(self.calls), "events": len(self.events), "decisions": 0}
    (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logs = {"calls.jsonl": self.calls, "events.jsonl": self.events, "labels.jsonl": self.labels}
    for name, records in logs.items():
      if not records and name == "labels.jsonl":
        continue
      text = "".join(dumps(record) + "\n" for record in records) + self.raw_tail.get(name, "")
      (self.dir / name).write_text(text, encoding="utf-8")
    for name, data in self.blobs.items():
      (self.dir / "blobs" / name).write_bytes(data)
    if self.scenario_record:
      (self.dir / "scenario.json").write_text(
        json.dumps(self.scenario_record, indent=2) + "\n", encoding="utf-8"
      )
    return self.dir


def simple_session(root, session_id, outcome="done", steps=2, **options):
  """One session with one directive, written. Returns the builder."""
  builder = SessionBuilder(root, session_id, **options)
  builder.directive("d-" + session_id[-4:], steps=steps, outcome=outcome)
  builder.write()
  return builder
