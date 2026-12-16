"""A chat-completions endpoint on a local port, for tests. It answers with whatever the test tells it to."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def completion(content="", tool_calls=None, model="stub-model", usage=True, **message_fields):
  """A chat-completions response body. `tool_calls` is a list of `(name, arguments)`; arguments that are
  not a string are written as JSON, the way OpenAI's API does."""
  message = {"role": "assistant", "content": content, **message_fields}
  if tool_calls:
    message["tool_calls"] = [
      {
        "id": f"stub-{index}",
        "type": "function",
        "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
      }
      for index, (name, args) in enumerate(tool_calls)
    ]
  body = {"model": model, "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
  if usage:
    body["usage"] = {"prompt_tokens": 100, "completion_tokens": 10}
  return body


class StubServer:
  """Serves `POST <any path>` with `respond(request_body)`, which returns a body or `(status, body)`.

  `requests` keeps what was received: `{path, headers, body}`.
  """

  def __init__(self, respond):
    self.respond = respond
    self.requests = []
    stub = self

    class Handler(BaseHTTPRequestHandler):
      def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with stub.lock:
          stub.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        answer = stub.respond(body)
        status, payload = answer if isinstance(answer, tuple) else (200, answer)
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

      def log_message(self, *args):
        pass

    self.lock = threading.Lock()
    self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
    self.thread = threading.Thread(
      target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )

  def __enter__(self):
    self.thread.start()
    return self

  def __exit__(self, *exc):
    self.server.shutdown()
    self.server.server_close()
    self.thread.join()
