"""Reads training traces: one session's folder as plain data, and the sessions under a folder.

A session folder holds `manifest.json`, the logs `calls.jsonl`, `events.jsonl`, `decisions.jsonl` and
`labels.jsonl`, an optional `scenario.json`, and `blobs/`. The reader keeps the format's rules: a log's last
line may be cut off and is skipped, and a field the reader does not know is left alone.
"""

import json
import os
import re
from pathlib import Path

# A session's folder is named for when it started: `YYYYMMDD-HHMMSS-xxxx`.
SESSION_NAME = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")

# A blob's name is the SHA-256 of its bytes and an extension. It is never a path.
BLOB_NAME = re.compile(r"^[0-9a-f]{64}\.[a-z0-9]+$")


class BlobNameError(ValueError):
  """A record named a blob by something other than `<sha256>.<ext>`."""


def read_lines(path):
  """The records of a `.jsonl` file and the number of lines skipped.

  A line that is not one whole JSON object is skipped. Only the last can be, when the process died while
  writing it. A file that is not there reads as empty.
  """
  try:
    data = Path(path).read_bytes()
  except OSError:
    return [], 0
  records, skipped = [], 0
  for line in data.split(b"\n"):
    if not line.strip():
      continue
    try:
      record = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
      skipped += 1
      continue
    if isinstance(record, dict):
      records.append(record)
    else:
      skipped += 1
  return records, skipped


def read_json(path):
  """A JSON file's object, or None when the file is missing or is not a whole JSON object."""
  try:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
  except (OSError, UnicodeDecodeError, ValueError):
    return None
  return value if isinstance(value, dict) else None


class Session:
  """One session, read whole.

  `manifest` and `scenario` are None when their file is missing or unreadable. `skipped_lines` counts the
  log lines that were not whole JSON objects.
  """

  def __init__(self, directory):
    self.dir = Path(directory)
    self.manifest = read_json(self.dir / "manifest.json")
    self.scenario = read_json(self.dir / "scenario.json")
    self.skipped_lines = 0
    self.calls = self._log("calls.jsonl")
    self.events = self._log("events.jsonl")
    self.decisions = self._log("decisions.jsonl")
    self.labels = self._log("labels.jsonl")

  def _log(self, name):
    records, skipped = read_lines(self.dir / name)
    self.skipped_lines += skipped
    return records

  @property
  def session_id(self):
    """The manifest's `sessionId`, or the folder's name when there is no manifest."""
    value = (self.manifest or {}).get("sessionId")
    return value if isinstance(value, str) and value else self.dir.name

  @property
  def training_use(self):
    """`allowed` or `not_allowed`. A session with no manifest carries no permission."""
    return "allowed" if (self.manifest or {}).get("trainingUse") == "allowed" else "not_allowed"

  def blob(self, name):
    """A blob's bytes by the name a record refers to it by, or None when the blob is not there.

    Raises BlobNameError for a name that is not `<sha256>.<ext>`, so that a record can never make the
    reader open a file outside `blobs/`.
    """
    if not isinstance(name, str) or not BLOB_NAME.match(name):
      raise BlobNameError(f"not a blob name: {name!r}")
    try:
      return (self.dir / "blobs" / name).read_bytes()
    except OSError:
      return None

  def text(self, name):
    """A blob as text, or None."""
    data = self.blob(name)
    return None if data is None else data.decode("utf-8", errors="replace")

  def json(self, name):
    """A blob as a JSON value, or None when it is missing or is not JSON."""
    text = self.text(name)
    if text is None:
      return None
    try:
      return json.loads(text)
    except ValueError:
      return None


def is_session_dir(path):
  """Whether a folder is a session: named like one, or holding a manifest."""
  path = Path(path)
  return path.is_dir() and (bool(SESSION_NAME.match(path.name)) or (path / "manifest.json").is_file())


def list_sessions(root):
  """The session folders directly under a traces folder, oldest first."""
  root = Path(root)
  if not root.is_dir():
    return []
  return sorted(
    (entry for entry in root.iterdir() if entry.is_dir() and SESSION_NAME.match(entry.name)),
    key=lambda entry: entry.name,
  )


def find_sessions(paths):
  """The session folders at or anywhere under each path, oldest first, each once.

  A path may be one session's folder, a `traces` folder, or a folder above several bots' traces.
  Symbolic links are not followed.
  """
  found = {}
  for path in paths:
    path = Path(path)
    if not path.is_dir():
      raise FileNotFoundError(f"no such folder: {path}")
    if is_session_dir(path):
      found.setdefault(path.resolve(), path)
      continue
    for current, folders, _files in os.walk(path):
      folders.sort()
      sessions = [name for name in folders if SESSION_NAME.match(name)]
      for name in sessions:
        session = Path(current) / name
        found.setdefault(session.resolve(), session)
      # A session's own folders hold nothing to look for.
      folders[:] = [name for name in folders if name not in sessions]
  return sorted(found.values(), key=lambda session: (session.name, str(session)))


def read_sessions(paths):
  """Reads every session found at or under the paths."""
  return [Session(directory) for directory in find_sessions(paths)]
