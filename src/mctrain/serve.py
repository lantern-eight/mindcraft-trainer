"""`mctrain serve`: a base model, with or without a trained adapter, as a chat-completions endpoint.

For trying a model right after training it, with no conversion in between: `mctrain score`, `mctrain relabel`
and the agent itself can all be pointed at it. It answers one request at a time, without streaming, and is
slower than llama.cpp, Ollama or vLLM. Serve a model you mean to play with through one of those.

The request and the reply keep OpenAI's shape. The prompt is written by the same chat template training used
(the adapter's folder holds it), so the model sees at serving time what it saw at training time. Tool calls
are read back from the text: `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, which is what Qwen's
template, Hermes-style templates and mctrain's built-in one all have a model write.

The training libraries are imported only by `load_generator`.
"""

import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .encode import render

INSTALL_HINT = "mctrain serve needs the training libraries: pip install 'mindcraft-trainer[train]'"

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_reply(text):
  """A model's text as an assistant message: `(content, tool_calls)`.

  Each `<tool_call>` block that holds a JSON object with a name becomes a tool call, with its arguments as a
  JSON string, and leaves the content. A block that cannot be read stays in the content as the model wrote
  it, so a malformed call is seen for what it is and not lost.
  """
  calls = []

  def take(match):
    try:
      call = json.loads(match.group(1))
    except ValueError:
      return match.group(0)
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
      return match.group(0)
    arguments = call.get("arguments", {})
    calls.append(
      {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
          "name": call["name"],
          "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
      }
    )
    return ""

  content = TOOL_CALL.sub(take, text).strip()
  return content, calls


def complete(body, generate, model_name):
  """Answers one chat-completions request body with a response body.

  `generate(messages, tools, max_tokens, temperature)` returns
  `{"text", "prompt_tokens", "completion_tokens", "cut"}`; `cut` is true when the reply ran into the limit.
  """
  messages = body.get("messages")
  if not isinstance(messages, list) or not messages:
    raise ValueError("the request has no messages")
  if body.get("stream"):
    raise ValueError("streaming is not supported: send stream false")
  limit = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
  temperature = body.get("temperature")
  made = generate(
    messages, body.get("tools") or [], int(limit), 0.0 if temperature is None else float(temperature)
  )
  content, calls = parse_reply(made["text"])
  message = {"role": "assistant", "content": content}
  if calls:
    message["tool_calls"] = calls
  finish = "length" if made.get("cut") else "tool_calls" if calls else "stop"
  return {
    "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
    "object": "chat.completion",
    "created": int(time.time()),
    "model": model_name,
    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
    "usage": {
      "prompt_tokens": made["prompt_tokens"],
      "completion_tokens": made["completion_tokens"],
      "total_tokens": made["prompt_tokens"] + made["completion_tokens"],
    },
  }


def load_generator(base, adapter=None, device="auto", dtype="auto", template_options=None, log=print):
  """Loads the model and returns the `generate` function `complete` takes.

  With an adapter folder, the tokenizer saved beside it is used, which carries the chat template of the run
  that trained it.
  """
  try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
  except ImportError as error:
    raise ValueError(INSTALL_HINT) from error
  from .train import FALLBACK_TEMPLATE, pick_device, pick_dtype

  device = pick_device(device, torch)
  has_tokenizer = adapter and (Path(adapter) / "tokenizer_config.json").exists()
  tokenizer = AutoTokenizer.from_pretrained(adapter if has_tokenizer else base)
  if not tokenizer.chat_template:
    tokenizer.chat_template = FALLBACK_TEMPLATE
  log(f"loading {base} on {device}")
  model = AutoModelForCausalLM.from_pretrained(base, dtype=pick_dtype(dtype, device, torch))
  if adapter:
    from peft import PeftModel

    log(f"with the adapter in {adapter}")
    # Merged into the base model's weights: the same model, and faster to run.
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
  model.to(device)
  model.eval()

  def generate(messages, tools, max_tokens, temperature):
    text = render(tokenizer, messages, tools, True, template_options)
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    with torch.no_grad():
      output = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        **sampling,
      )
    new = output[0][inputs["input_ids"].shape[1] :]
    ended = len(new) > 0 and new[-1].item() in set(tokenizer.all_special_ids)
    return {
      "text": tokenizer.decode(new, skip_special_tokens=True),
      "prompt_tokens": inputs["input_ids"].shape[1],
      "completion_tokens": len(new),
      "cut": len(new) >= max_tokens and not ended,
    }

  return generate


def make_server(host, port, generate, model_name, log=print):
  """An HTTP server for `POST /v1/chat/completions` and `GET /v1/models`. Requests are answered in turn."""
  turn = threading.Lock()

  class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
      data = json.dumps(payload).encode()
      self.send_response(status)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
      self.wfile.write(data)

    def do_GET(self):
      if self.path.rstrip("/").endswith("/models"):
        self.send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
      else:
        self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
      if not self.path.rstrip("/").endswith("/chat/completions"):
        self.send_json(404, {"error": {"message": "only /v1/chat/completions is served"}})
        return
      try:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        started = time.monotonic()
        with turn:
          answer = complete(body, generate, model_name)
        usage = answer["usage"]
        log(
          f"{usage['prompt_tokens']} tokens in, {usage['completion_tokens']} out, "
          f"{time.monotonic() - started:.1f} s, {answer['choices'][0]['finish_reason']}"
        )
        self.send_json(200, answer)
      except ValueError as error:
        self.send_json(400, {"error": {"message": str(error)}})
      except BrokenPipeError:
        # The asker gave up waiting. There is nobody to answer.
        pass

    def log_message(self, *_):
      pass

  return ThreadingHTTPServer((host, port), Handler)
