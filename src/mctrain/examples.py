"""Turns one recorded call into one training example.

An example is `{"messages": [...], "tools": [...], "meta": {...}}`. `messages` is the request as the model
was given it (the system prompt, the conversation, then the fresh block as a last user message) followed by
the reply as a final assistant message. Messages keep OpenAI's shape, so the same lines can be sent to a
chat-completions endpoint or given to a Hugging Face chat template. No base model is assumed.
"""

import json

from .traces import BlobNameError

# The message fields an example keeps. Anything else on a recorded turn belongs to one provider's API
# (its raw content blocks) or to the machine that recorded it (paths of attached files).
MESSAGE_FIELDS = ("role", "content", "name", "tool_calls", "tool_call_id", "reasoning_content")

# What stands where a picture was. Examples are text only.
IMAGE_MARKER = "[image]"

THINK_END = "</think>"


class ExampleError(Exception):
  """A call that cannot be made into an example. `reason` is a short name for counting."""

  def __init__(self, reason):
    super().__init__(reason)
    self.reason = reason


def dumps(value):
  """Compact JSON with non-ASCII text left as it is, the way the agent writes tool call arguments."""
  return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def strip_think(text):
  """The text after the last `</think>`, which is what the agent keeps of a reply."""
  return text.split(THINK_END)[-1] if THINK_END in text else text


def clean_message(message):
  """A recorded turn with only the fields an example keeps, and the number of pictures it held."""
  if not isinstance(message, dict) or not isinstance(message.get("role"), str):
    raise ExampleError("bad_message")
  images = 0
  content = message.get("content")
  if isinstance(content, list):
    parts = []
    for part in content:
      if isinstance(part, dict) and part.get("type") in ("image", "image_url"):
        images += 1
        parts.append(IMAGE_MARKER)
      elif isinstance(part, dict) and isinstance(part.get("text"), str):
        parts.append(part["text"])
      elif isinstance(part, str):
        parts.append(part)
    content = "\n".join(parts)
  elif content is None:
    content = ""
  elif not isinstance(content, str):
    content = dumps(content)
  cleaned = {"role": message["role"], "content": content}
  for field in MESSAGE_FIELDS[2:]:
    value = message.get(field)
    if field == "tool_calls":
      if isinstance(value, list) and value:
        cleaned[field] = [_clean_tool_call(tool_call) for tool_call in value]
    elif isinstance(value, str):
      cleaned[field] = value
  return cleaned, images


def _clean_tool_call(tool_call):
  function = tool_call.get("function") if isinstance(tool_call, dict) else None
  if not isinstance(function, dict) or not isinstance(function.get("name"), str):
    raise ExampleError("bad_message")
  arguments = function.get("arguments")
  if not isinstance(arguments, str):
    arguments = dumps(arguments if arguments is not None else {})
  return {
    "id": str(tool_call.get("id") or ""),
    "type": "function",
    "function": {"name": function["name"], "arguments": arguments},
  }


def request_of(session, call):
  """The request of a call as `(messages, tools, images)`: what to send to ask the same question again.

  `images` is how many pictures were replaced by a marker.
  """
  try:
    system = session.text(call["system"]) if call.get("system") else ""
    tools = session.json(call["tools"]) if call.get("tools") else []
  except BlobNameError:
    raise ExampleError("bad_blob_name") from None
  if system is None:
    raise ExampleError("missing_system_blob")
  if not isinstance(tools, list):
    raise ExampleError("missing_tools_blob")
  recorded = call.get("messages")
  if not isinstance(recorded, list):
    raise ExampleError("bad_message")

  messages, images = [], 0
  if system:
    messages.append({"role": "system", "content": system})
  for message in recorded:
    cleaned, count = clean_message(message)
    messages.append(cleaned)
    images += count
  fresh = call.get("fresh")
  if isinstance(fresh, dict) and isinstance(fresh.get("text"), str) and fresh["text"]:
    # The fresh block was sent as the request's last message. A trace stores it apart.
    messages.append({"role": "user", "content": fresh["text"]})
  return messages, tools, images


def assistant_message(content, tool_calls, reasoning=None, think="keep"):
  """A reply as a final assistant message in OpenAI's shape.

  `tool_calls` is a list of `{id, name, arguments}` with `arguments` as an object. With `think` set to
  `strip`, text up to the last `</think>` is taken out, as the agent does before it stores a turn, and
  separately reported reasoning is left out.
  """
  content = content if isinstance(content, str) else ""
  message = {"role": "assistant", "content": strip_think(content) if think == "strip" else content}
  if reasoning and think != "strip":
    message["reasoning_content"] = reasoning
  if tool_calls:
    message["tool_calls"] = [
      {
        "id": str(tool_call.get("id") or ""),
        "type": "function",
        "function": {"name": tool_call.get("name"), "arguments": dumps(tool_call.get("arguments") or {})},
      }
      for tool_call in tool_calls
    ]
  return message


def build_example(session, call, facts, think="keep"):
  """One example from one call. Raises ExampleError when the call's request cannot be put together."""
  messages, tools, images = request_of(session, call)
  reply = call.get("reply") or {}
  content = reply.get("content") if isinstance(reply.get("content"), str) else ""
  tool_calls = [tool_call for tool_call in reply.get("toolCalls") or [] if isinstance(tool_call, dict)]
  if any(not isinstance(tool_call.get("name"), str) for tool_call in tool_calls):
    raise ExampleError("bad_reply")
  reasoning = reply.get("reasoning") if isinstance(reply.get("reasoning"), str) else None
  messages.append(assistant_message(content, tool_calls, reasoning, think))

  meta = base_meta(session, call)
  meta["outcome"] = facts.outcome_of(call)
  if THINK_END in content or reasoning:
    meta["think"] = "stripped" if think == "strip" else "kept"
  if images:
    meta["images"] = images
  return {"messages": messages, "tools": tools, "meta": meta}


def base_meta(session, call):
  """Where an example came from: the session, the call, and the model that was asked."""
  meta = {
    "sessionId": session.session_id,
    "callId": call.get("callId"),
    "role": call.get("role"),
    "kind": call.get("kind"),
    "provider": call.get("provider"),
    "model": call.get("model"),
  }
  if call.get("servedModel"):
    meta["servedModel"] = call["servedModel"]
  meta["trainingUse"] = session.training_use
  if session.training_use != "allowed":
    # The session was taken by an explicit override. Its replies carry no permission to be trained on.
    meta["trainingUseOverridden"] = True
  if isinstance(call.get("ctx"), dict):
    meta["ctx"] = call["ctx"]
  return meta
