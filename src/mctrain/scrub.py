"""Takes names and machine details out of examples that will be published.

A trace is raw: it holds the bot's name, players' names, and whatever paths and addresses turned up in chat
or tool results. Scrubbing replaces the names the session's manifest lists with placeholders and takes out
text that looks like a home-directory path, an e-mail address, an IP address or an API key.

It is best-effort. A nickname the manifest does not list, a name spelled differently in chat, a street
address or a base's coordinates all pass through. Read a sample before publishing.
"""

import json
import re

from .examples import dumps

BOT_PLACEHOLDER = "Bot"
PLAYER_PLACEHOLDER = "Player"

# A shorter name would match ordinary words and letters.
MIN_NAME_LENGTH = 3

WORD = "A-Za-z0-9_"

PATH = re.compile(
  r"""(?<![\w/])/(?:home|Users|root)/[^\s"'`<>|;,)\]}\\]+"""
  r"""|\b[A-Za-z]:\\+Users\\+[^\s"'`<>|;,)\]}]+"""
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IPV4 = re.compile(rf"(?<!\d)(?<!\d\.)(?:{OCTET}\.){{3}}{OCTET}(?!\d|\.\d)")
HEX4 = r"[0-9A-Fa-f]{1,4}"
IPV6 = re.compile(
  rf"(?<![\w:])(?:(?:{HEX4}:){{7}}{HEX4}|(?:{HEX4}(?::{HEX4})*)?::(?:{HEX4}(?::{HEX4})*)?)(?![\w:])"
)

# Keys with a known prefix, then an authorization header's token.
KNOWN_KEY = re.compile(
  r"\b(?:sk-[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{30,}"
  r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xai-[A-Za-z0-9]{16,}|r8_[A-Za-z0-9]{16,}"
  r"|AKIA[0-9A-Z]{16}|xox[abpr]-[A-Za-z0-9-]{10,})"
)
BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{16,}")
# Any long run of key-like characters. Whether it is replaced is decided by looks_like_key.
LONG_TOKEN = re.compile(rf"(?<![{WORD}-])[{WORD}-]{{32,}}(?![{WORD}-])")
UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
HEX = re.compile(r"[0-9a-fA-F]+")

# Fields whose values pair one message with another. They are made by the provider and name nobody.
ID_FIELDS = ("id", "tool_call_id")


def looks_like_key(token):
  """Whether a long token is random enough to be a credential: all hex, or digits with both letter cases."""
  if UUID.fullmatch(token):
    return False
  if HEX.fullmatch(token):
    return True
  has_digit = any(c.isdigit() for c in token)
  return has_digit and any(c.islower() for c in token) and any(c.isupper() for c in token)


class Scrubber:
  """Scrubs the text of one session's examples. `counts` adds up what was replaced, by kind."""

  def __init__(self, bot_name=None, players=()):
    self.counts = {"names": 0, "paths": 0, "emails": 0, "ips": 0, "keys": 0}
    self.placeholders = {}
    if isinstance(bot_name, str) and len(bot_name) >= MIN_NAME_LENGTH:
      self.placeholders[bot_name.lower()] = BOT_PLACEHOLDER
    number = 0
    for player in players or ():
      if not isinstance(player, str) or len(player) < MIN_NAME_LENGTH or player.lower() in self.placeholders:
        continue
      number += 1
      self.placeholders[player.lower()] = f"{PLAYER_PLACEHOLDER}{number}"
    # One pattern for every name, longest first, so that a placeholder is never itself replaced and a name
    # that contains another is matched whole.
    names = sorted(self.placeholders, key=len, reverse=True)
    alternatives = "|".join(re.escape(name) for name in names)
    self.names = re.compile(rf"(?i)(?<![{WORD}])(?:{alternatives})(?![{WORD}])") if names else None

  @classmethod
  def for_session(cls, session):
    manifest = session.manifest or {}
    players = manifest.get("players")
    return cls(manifest.get("botName"), players if isinstance(players, list) else ())

  def _count(self, kind, replacement):
    def replace(match):
      self.counts[kind] += 1
      return match.expand(replacement) if "\\" in replacement else replacement

    return replace

  def _name(self, match):
    self.counts["names"] += 1
    return self.placeholders[match.group(0).lower()]

  def _ipv6(self, match):
    text = match.group(0)
    # `::` with fewer than three groups round it is more often punctuation (`a::b`) than an address.
    if "::" in text and len([group for group in text.split(":") if group]) < 3:
      return text
    self.counts["ips"] += 1
    return "[ip]"

  def _long_token(self, match):
    if not looks_like_key(match.group(0)):
      return match.group(0)
    self.counts["keys"] += 1
    return "[key]"

  def text(self, text):
    """One string, scrubbed."""
    if not text:
      return text
    text = PATH.sub(self._count("paths", "[path]"), text)
    text = EMAIL.sub(self._count("emails", "[email]"), text)
    text = KNOWN_KEY.sub(self._count("keys", "[key]"), text)
    text = BEARER.sub(self._count("keys", r"\1[key]"), text)
    text = LONG_TOKEN.sub(self._long_token, text)
    text = IPV4.sub(self._count("ips", "[ip]"), text)
    text = IPV6.sub(self._ipv6, text)
    if self.names:
      text = self.names.sub(self._name, text)
    return text

  def value(self, value):
    """A JSON value with every string in it scrubbed. Object keys are left as they are."""
    if isinstance(value, str):
      return self.text(value)
    if isinstance(value, list):
      return [self.value(item) for item in value]
    if isinstance(value, dict):
      return {key: self.value(item) for key, item in value.items()}
    return value

  def _arguments(self, arguments):
    # Tool call arguments are JSON inside a string. They are scrubbed as the values they hold, so that a
    # name next to an escape such as `\n` is still found.
    try:
      return dumps(self.value(json.loads(arguments)))
    except (TypeError, ValueError):
      return self.text(arguments) if isinstance(arguments, str) else arguments

  def message(self, message):
    scrubbed = {}
    for field, value in message.items():
      if field in ID_FIELDS:
        scrubbed[field] = value
      elif field == "tool_calls" and isinstance(value, list):
        scrubbed[field] = [self._tool_call(tool_call) for tool_call in value]
      else:
        scrubbed[field] = self.value(value)
    return scrubbed

  def _tool_call(self, tool_call):
    function = tool_call.get("function") or {}
    return {
      **tool_call,
      "function": {
        **function,
        "name": self.value(function.get("name")),
        "arguments": self._arguments(function.get("arguments")),
      },
    }

  def example(self, example):
    """A scrubbed copy of an example. `meta.scrubbed` says it was done."""
    meta = self.value(example.get("meta") or {})
    meta["scrubbed"] = True
    return {
      "messages": [self.message(message) for message in example.get("messages") or []],
      "tools": self.value(example.get("tools") or []),
      "meta": meta,
    }
