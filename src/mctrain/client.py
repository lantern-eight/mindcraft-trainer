"""A small client for OpenAI-compatible chat-completions endpoints.

It speaks the request shape that Ollama, llama.cpp, LM Studio, vLLM and hosted APIs share, with the standard
library only, so scoring and relabeling need nothing installed.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

# HTTP statuses worth asking again for: rate limits and a server that is busy or restarting.
RETRY_STATUSES = (408, 429, 500, 502, 503, 504)


class EndpointError(Exception):
  """A request that got no usable answer."""


def completions_url(url):
  """The chat-completions address for a base URL such as `http://localhost:11434/v1`."""
  parts = urllib.parse.urlsplit(url)
  if parts.scheme not in ("http", "https") or not parts.netloc:
    raise ValueError(f"not an http(s) URL: {url!r}")
  url = url.rstrip("/")
  return url if url.endswith("/chat/completions") else url + "/chat/completions"


def public_url(url):
  """A URL without any user name, password or query, for writing into a report."""
  parts = urllib.parse.urlsplit(url)
  host = parts.hostname or ""
  if ":" in host:
    host = f"[{host}]"
  netloc = f"{host}:{parts.port}" if parts.port else host
  return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


@dataclass
class Completion:
  """One answer: the assistant message as the endpoint gave it, and what it reported."""

  message: dict
  latency_ms: float
  usage: dict = field(default_factory=dict)
  model: str | None = None
  finish_reason: str | None = None


class ChatClient:
  """Sends chat-completions requests to one endpoint and one model."""

  def __init__(self, url, model, api_key=None, timeout=120.0, retries=2, params=None, sleep=time.sleep):
    self.url = completions_url(url)
    self.model = model
    self.api_key = api_key
    self.timeout = timeout
    self.retries = retries
    self.params = dict(params or {})
    self.sleep = sleep

  def complete(self, messages, tools=None):
    """Asks for one completion. Raises EndpointError when no usable answer came back."""
    body = {"model": self.model, "messages": messages, "stream": False, **self.params}
    if tools:
      body["tools"] = tools
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if self.api_key:
      headers["Authorization"] = f"Bearer {self.api_key}"

    for attempt in range(self.retries + 1):
      last = attempt == self.retries
      request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
      started = time.monotonic()
      try:
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
          raw = response.read()
        latency_ms = (time.monotonic() - started) * 1000
      except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:300].strip()
        if error.code in RETRY_STATUSES and not last:
          self.sleep(2**attempt)
          continue
        raise EndpointError(f"HTTP {error.code}: {detail}") from None
      except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        if not last:
          self.sleep(2**attempt)
          continue
        raise EndpointError(f"no answer: {getattr(error, 'reason', error)}") from None
      return self._completion(raw, latency_ms)
    raise EndpointError("no answer")

  @staticmethod
  def _completion(raw, latency_ms):
    try:
      payload = json.loads(raw)
      choice = payload["choices"][0]
      message = choice["message"]
    except (ValueError, KeyError, IndexError, TypeError):
      raise EndpointError(f"not a chat completion: {raw[:200]!r}") from None
    if not isinstance(message, dict):
      raise EndpointError("not a chat completion: the message is not an object")
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    return Completion(
      message=message,
      latency_ms=latency_ms,
      usage=usage,
      model=payload.get("model") if isinstance(payload.get("model"), str) else None,
      finish_reason=choice.get("finish_reason") if isinstance(choice, dict) else None,
    )


def parse_reply(message):
  """An assistant message as `{content, reasoning, tool_calls, malformed}`.

  `tool_calls` holds `{id, name, arguments}` for each call that has a name and whose arguments are a JSON
  object. `malformed` says what was wrong with each of the others.
  """
  content = message.get("content")
  if isinstance(content, list):
    content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
  reasoning = message.get("reasoning_content") or message.get("reasoning")
  tool_calls, malformed = [], []
  raw_calls = message.get("tool_calls")
  for raw in raw_calls if isinstance(raw_calls, list) else []:
    function = raw.get("function") if isinstance(raw, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not name.strip():
      malformed.append("a tool call has no name")
      continue
    arguments = function.get("arguments")
    if isinstance(arguments, str):
      try:
        arguments = json.loads(arguments) if arguments.strip() else {}
      except ValueError:
        malformed.append(f"{name}: the arguments are not JSON")
        continue
    elif arguments is None:
      arguments = {}
    if not isinstance(arguments, dict):
      malformed.append(f"{name}: the arguments are not an object")
      continue
    tool_calls.append({"id": str(raw.get("id") or ""), "name": name, "arguments": arguments})
  return {
    "content": content if isinstance(content, str) else "",
    "reasoning": reasoning if isinstance(reasoning, str) and reasoning else None,
    "tool_calls": tool_calls,
    "malformed": malformed,
  }


def ask_all(client, requests, workers=1):
  """Sends each `(messages, tools)` request and yields, in order, a Completion or the EndpointError it met."""

  def ask(request):
    try:
      return client.complete(*request)
    except EndpointError as error:
      return error

  if workers <= 1:
    for request in requests:
      yield ask(request)
    return
  with ThreadPoolExecutor(max_workers=workers) as pool:
    yield from pool.map(ask, requests)


def api_key_from(env_name, environ):
  """The key in the named environment variable, or None when no variable was named."""
  if not env_name:
    return None
  key = environ.get(env_name)
  if not key:
    raise ValueError(f"the environment variable {env_name} is not set")
  return key
