"""`mctrain relabel`: asks a teacher what it would have said where a student was.

A student model that plays reaches situations the teacher's own sessions never show, most of all after its
own mistakes. Each call of the student's sessions holds the request exactly as it was sent, so the same
request can be sent to a teacher, and the teacher's reply becomes an example for that situation. Training on
those examples and playing again is the loop known as DAgger.
"""

import hashlib
import json
from pathlib import Path

from .client import EndpointError, ask_all, parse_reply
from .examples import ExampleError, assistant_message, base_meta, dumps, request_of
from .export import write_jsonl_line
from .scrub import Scrubber
from .selection import is_selected, session_skip_reason
from .traces import Session, find_sessions

PERMISSION_FLAG = "--teacher-terms-allow-training"

REFUSAL = f"""mctrain relabel writes a teacher model's replies as training examples.
A model's replies may only be used to train another model when the terms of whoever serves the teacher and
the license of the teacher model both allow it. Several hosted APIs do not.
Read the teacher's terms. If they allow it, run the command again with {PERMISSION_FLAG}."""


class PermissionNotStated(Exception):
  """The user has not said that the teacher's terms allow training on its output."""


def pending_requests(session_dirs, selection, counts, done=()):
  """Yields `(session, call, messages, tools)` for each selected call whose request can be rebuilt.

  A request that says exactly what an earlier one of the same session said is sent once. `done` holds the
  `(sessionId, callId)` pairs an earlier run already answered.
  """
  for directory in session_dirs:
    session = Session(directory)
    counts["sessions"] += 1
    reason = session_skip_reason(session, selection)
    if reason:
      _add(counts["sessionsSkipped"], reason)
      continue
    seen = set()
    for call in session.calls:
      if not is_selected(call, selection):
        continue
      counts["selected"] += 1
      if (session.session_id, call.get("callId")) in done:
        _add(counts["skipped"], "already_done")
        continue
      try:
        messages, tools, _images = request_of(session, call)
      except ExampleError as error:
        _add(counts["skipped"], error.reason)
        continue
      digest = hashlib.sha256(dumps([messages, tools]).encode("utf-8")).hexdigest()
      if digest in seen:
        _add(counts["skipped"], "same_request")
        continue
      seen.add(digest)
      yield session, call, messages, tools


def teacher_example(session, call, messages, tools, completion, teacher_model, think, keep_text):
  """The example for one teacher answer, or the reason the answer cannot be used."""
  reply = parse_reply(completion.message)
  if reply["malformed"]:
    return None, "teacher_malformed_tool_call"
  offered = {tool.get("function", {}).get("name") for tool in tools if isinstance(tool, dict)}
  if any(tool_call["name"] not in offered for tool_call in reply["tool_calls"]):
    return None, "teacher_unknown_tool"
  if not reply["tool_calls"]:
    if not reply["content"].strip():
      return None, "teacher_empty_reply"
    if tools and not keep_text:
      return None, "teacher_called_no_tool"

  meta = base_meta(session, call)
  # `model` names who wrote the final message, as it does in an exported example.
  meta.pop("provider", None)
  meta.pop("servedModel", None)
  meta["model"] = teacher_model
  meta["relabel"] = {
    "teacher": teacher_model,
    "teacherTermsAllowTraining": True,
    "studentProvider": call.get("provider"),
    "studentModel": call.get("model"),
    "studentStatus": call.get("status"),
  }
  if completion.model and completion.model != teacher_model:
    meta["relabel"]["teacherServedModel"] = completion.model
  final = assistant_message(reply["content"], reply["tool_calls"], reply["reasoning"], think)
  return {"messages": [*messages, final], "tools": tools, "meta": meta}, None


def done_pairs(path):
  """The `(sessionId, callId)` pairs of the examples already in an output file."""
  pairs = set()
  with Path(path).open(encoding="utf-8") as handle:
    for line in handle:
      try:
        meta = json.loads(line).get("meta") or {}
      except (ValueError, AttributeError):
        continue
      pairs.add((meta.get("sessionId"), meta.get("callId")))
  return pairs


def relabel(
  client,
  paths,
  out_path,
  selection,
  *,
  terms_allow_training=False,
  think="keep",
  scrub=False,
  keep_text=False,
  limit=None,
  workers=1,
  resume=False,
  dry_run=False,
  progress=None,
):
  """Relabels the selected calls of the sessions at or under `paths` and returns the counts.

  With `dry_run`, nothing is sent or written: the counts say how many requests there would be.
  """
  if not dry_run and not terms_allow_training:
    raise PermissionNotStated(REFUSAL)
  out_path = Path(out_path)
  done = done_pairs(out_path) if resume and out_path.exists() else set()
  counts = {
    "sessions": 0,
    "sessionsSkipped": {},
    "selected": 0,
    "skipped": {},
    "sent": 0,
    "written": 0,
    "unusable": {},
  }

  pending = pending_requests(find_sessions(paths), selection, counts, done)
  items = []
  for item in pending:
    if limit is not None and len(items) >= limit:
      counts["stoppedAtLimit"] = True
      break
    items.append(item)
  if dry_run:
    counts["sent"] = len(items)
    return counts

  scrubbers = {}
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with out_path.open("a" if resume else "w", encoding="utf-8") as handle:
    answers = ask_all(client, [(messages, tools) for _session, _call, messages, tools in items], workers)
    for (session, call, messages, tools), answer in zip(items, answers, strict=True):
      counts["sent"] += 1
      if isinstance(answer, EndpointError):
        _add(counts["unusable"], "teacher_error")
        # A few of the errors are kept, enough to see what is wrong with the endpoint.
        errors = counts.setdefault("errors", [])
        if len(errors) < 5:
          errors.append(str(answer))
      else:
        example, reason = teacher_example(
          session, call, messages, tools, answer, client.model, think, keep_text
        )
        if reason:
          _add(counts["unusable"], reason)
        else:
          if scrub:
            scrubber = scrubbers.setdefault(session.session_id, Scrubber.for_session(session))
            example = scrubber.example(example)
          write_jsonl_line(handle, example)
          handle.flush()
          counts["written"] += 1
      if progress:
        progress(counts["sent"], len(items))
  return counts


def _add(table, key):
  table[key] = table.get(key, 0) + 1
