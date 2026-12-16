"""`mctrain export`: traces in, a dataset out.

The dataset is a folder with `train.jsonl`, `validation.jsonl` and `export.json`. Each line of a `.jsonl`
file is one example (see examples.py). `export.json` says which filters made the dataset and what they
left out.
"""

import hashlib
import json
from pathlib import Path

from . import __version__
from .examples import ExampleError, build_example, dumps
from .scrub import Scrubber
from .selection import SessionFacts, is_selected, session_skip_reason
from .traces import Session, find_sessions


def split_key(session):
  """What a session is assigned to a split by: its scenario run when it has one, or else its own ID.

  Bots that played one run together saw the same game, so their sessions stay on one side of the split.
  """
  run_id = (session.scenario or {}).get("runId") or ((session.manifest or {}).get("scenario") or {}).get(
    "runId"
  )
  return f"run:{run_id}" if run_id else f"session:{session.session_id}"


def split_of(key, seed, validation_fraction):
  """`train` or `validation` for a split key.

  The answer depends only on the key, the seed and the fraction: adding sessions to a later export never
  moves an earlier session from one split to the other.
  """
  if validation_fraction <= 0:
    return "train"
  digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
  return "validation" if int.from_bytes(digest[:8], "big") / 2**64 < validation_fraction else "train"


def collect_examples(session_dirs, selection, think="keep", scrub=False, counts=None):
  """Yields `(session, example)` for every call that passes the selection, session by session.

  `counts` is filled in with what was seen and why calls and sessions were left out.
  """
  counts = counts if counts is not None else new_counts()
  for directory in session_dirs:
    session = Session(directory)
    counts["sessions"]["found"] += 1
    reason = session_skip_reason(session, selection)
    if reason:
      _add(counts["sessions"]["skipped"], reason)
      continue
    counts["sessions"]["used"] += 1
    facts = SessionFacts(session)
    scrubber = Scrubber.for_session(session) if scrub else None
    for call in session.calls:
      counts["calls"]["seen"] += 1
      if not is_selected(call, selection):
        continue
      counts["calls"]["selected"] += 1
      reason = facts.drop_reason(call, selection)
      if not reason:
        try:
          example = build_example(session, call, facts, think)
        except ExampleError as error:
          reason = error.reason
      if reason:
        _add(counts["calls"]["dropped"], reason)
        continue
      counts["calls"]["kept"] += 1
      _add(counts["byRole"], str(call.get("role")))
      if scrubber:
        example = scrubber.example(example)
      yield session, example
    if scrubber:
      for kind, count in scrubber.counts.items():
        counts["scrubbed"][kind] = counts["scrubbed"].get(kind, 0) + count


def new_counts():
  return {
    "sessions": {"found": 0, "used": 0, "skipped": {}},
    "calls": {"seen": 0, "selected": 0, "kept": 0, "dropped": {}},
    "byRole": {},
    "scrubbed": {},
  }


def _add(table, key):
  table[key] = table.get(key, 0) + 1


def write_jsonl_line(handle, value):
  handle.write(dumps(value) + "\n")


def export(paths, out_dir, selection, think="keep", scrub=False, validation_fraction=0.1, seed=0):
  """Writes a dataset folder from the sessions at or under `paths` and returns the report."""
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  counts = new_counts()
  examples = {"train": 0, "validation": 0}
  sessions = {"train": set(), "validation": set()}
  files = {"train": out_dir / "train.jsonl", "validation": out_dir / "validation.jsonl"}
  with (
    files["train"].open("w", encoding="utf-8") as train,
    files["validation"].open("w", encoding="utf-8") as val,
  ):
    handles = {"train": train, "validation": val}
    for session, example in collect_examples(find_sessions(paths), selection, think, scrub, counts):
      split = split_of(split_key(session), seed, validation_fraction)
      write_jsonl_line(handles[split], example)
      examples[split] += 1
      sessions[split].add(session.session_id)

  report = {
    "mctrain": __version__,
    "options": {
      "roles": list(selection.roles),
      "kinds": list(selection.kinds),
      "includeNotAllowed": selection.include_not_allowed,
      "outcomes": list(selection.outcomes),
      "minRating": selection.min_rating,
      "dropFailedTools": selection.drop_failed_tools,
      "think": think,
      "scrub": scrub,
      "validationFraction": validation_fraction,
      "seed": seed,
    },
    **counts,
    "examples": examples,
    "splitSessions": {split: len(ids) for split, ids in sessions.items()},
  }
  if not scrub:
    del report["scrubbed"]
  (out_dir / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  return report


def read_examples(path):
  """The examples of a dataset file. A line that is not a whole example is an error, not skipped."""
  examples = []
  with Path(path).open(encoding="utf-8") as handle:
    for number, line in enumerate(handle, 1):
      if not line.strip():
        continue
      try:
        example = json.loads(line)
      except ValueError as error:
        raise ValueError(f"{path}:{number}: not JSON ({error})") from None
      if (
        not isinstance(example, dict)
        or not isinstance(example.get("messages"), list)
        or not example["messages"]
      ):
        raise ValueError(f"{path}:{number}: not an example (no messages)")
      examples.append(example)
  return examples
