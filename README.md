# mindcraft-trainer

Turns the training traces of a Mindcraft agent into datasets and fine-tuned models.

A Mindcraft-CE fork can record a *training trace* of every run of a bot: each model request as it was sent,
each reply as it came back, and what happened in the game around them. This project reads those traces and
does the rest:

| Command | What it does |
|---|---|
| `mctrain stats` | Shows what a set of traces holds: runs, calls, outcomes, tool calls |
| `mctrain export` | Writes a dataset of chat examples from traces, filtered by permission and outcome |
| `mctrain train` | Fine-tunes a LoRA adapter on a dataset (QLoRA on a GPU, plain LoRA on CPU or Apple MPS) |
| `mctrain score` | Sends held-out requests to any OpenAI-compatible endpoint and compares the replies with the recorded ones |
| `mctrain relabel` | Sends a student model's recorded requests to a teacher and keeps the teacher's replies as examples |
| `mctrain serve` | Serves a base model, with or without a trained adapter, as a chat endpoint, to try it at once |

The aim is a local open-weights model that plays in the agent, starting with the **Task** role (the model that
picks the next tool call). Nothing in the code is tied to one role: `--roles` chooses which calls to take.

The trace format is specified in the agent's `docs/training-traces.md`. This project follows that document
and reads schema `1`.

## Install

Python 3.11 or later.

```sh
pip install .            # stats, export, score, relabel: standard library only
pip install '.[train]'   # adds torch, transformers, peft, accelerate (and bitsandbytes outside macOS)
```

`pip install '.[train]'` takes whatever torch build pip picks for the platform. For a CUDA build on Windows
or Linux, or a CPU-only build, install torch first from the index PyTorch names for it, for example
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Every command is also `python -m mctrain <command>`, and `mctrain <command> --help` lists its options.

## The traces

A trace is the record of one run of a bot. Traces live in `training/<bot>/<runId>/` in the folder the agent is
run from. Every command that reads traces takes one trace's folder, a bot's folder of them, or any folder
above, and finds the traces under it.

```sh
mctrain stats path/to/training
```

prints traces by `trainingUse`, model calls by role and status, directives by outcome, and tool calls by
name and status. Run it before exporting: it shows why an export will be smaller than the call count.

A trace is raw. It holds chat, player names and positions. Keep traces private; share only an export made
with `--scrub`, and read it first.

## Export

```sh
mctrain export path/to/training --out out/dataset
```

writes `train.jsonl`, `validation.jsonl` and `export.json` (the filters used and what each left out). Each
line of a `.jsonl` file is one example:

```json
{"messages": [...], "tools": [...], "meta": {...}}
```

- `messages` is the request as the model was given it, then the reply: the system prompt, the conversation,
  the fresh block (the changing game state, which the agent sends as a last user message), and the model's
  reply as the final assistant message. Messages keep OpenAI's shape: a tool call is
  `{"id", "type": "function", "function": {"name", "arguments"}}` with `arguments` as a JSON string.
- `tools` is the tool list that was offered at that call.
- `meta` says where the example came from: `runId`, `callId`, `role`, `kind`, `provider`, `model`,
  `trainingUse`, the call's `ctx`, and `outcome` (how its directive ended, the scenario verdict, the status
  of each of its tool calls, and its label, when there are any).

No base model is baked in. The same file goes to a Hugging Face chat template at training time
(`tokenizer.apply_chat_template(messages, tools=tools)`) and to a chat-completions endpoint at scoring time.

Examples are text only. A picture in a conversation becomes the marker `[image]`, and `meta.images` counts
them.

### What is left out

| Filter | Default | Flag |
|---|---|---|
| Role | `task` | `--roles task,brain` |
| Kind of call | `tools` (the native tool path) | `--kinds tools,text` |
| Permission | The trace's manifest must say `trainingUse: allowed` | `--include-traces-not-allowed-for-training` |
| Used reply | The call ended `ok`, has a reply, and no `reply_dropped` event names it | always on |
| Broken harness | A trace whose `scenario.json` verdict is `error` is never used | always on |
| Outcome | The call's directive ended `done`, or the trace's scenario verdict is `pass` | `--outcome`, `--no-outcome-filter` |
| Failed tools | off | `--drop-failed-tools` |

**Permission.** A trace is usable whole or not at all. The agent marks a trace `allowed` only when a rule
in its settings allows every model endpoint that answered in it. `--include-traces-not-allowed-for-training`
overrides that for private experiments; each such example then has `"trainingUseOverridden": true` in its
`meta`, and `export.json` records the flag. Do not publish such a dataset or train a model you will share on
it unless you have checked the terms yourself.

**Outcome.** `--outcome` takes any of `directive-done`, `scenario-pass` and `label-good`, separated by commas;
a call is kept when any of them holds. A directive's `done` is the Task model's own report (it called
`taskDone`), not a check by the game; a scenario verdict and a label are checks from outside. Labels come from `labels.jsonl`: `up` or a number at or above
`--min-rating` (default 4) is good, `down` or 2 and below is bad. A label on the call counts before one on
its directive, which counts before one on the trace, and among labels at one level the latest wins. A label
on a tool call counts as a label on the call that made it. While outcome filtering is on, a call with a bad
label is left out even when its directive ended `done`. Only Task calls belong to a directive, so with the
default outcome a Brain call is kept only in a trace whose scenario passed; use `--outcome label-good` or
`--no-outcome-filter` for other roles.

**Failed tools.** `--drop-failed-tools` leaves out a call when every one of its tool calls that ran ended
`failed` or `blocked`.

**Thinking.** `--think keep` (the default) keeps the reply's content as the model wrote it, `<think>` text
included, and puts separately reported reasoning in the final message's `reasoning_content`. `--think strip`
keeps only the text after the last `</think>`, which is what the agent itself stores of a reply, and leaves
the reported reasoning out.

### The split

A trace goes to `train.jsonl` or `validation.jsonl` whole, never call by call: the calls of one trace
share most of their context, so splitting by call would put near-copies of training examples in validation.
Traces of bots that played a scenario together (they share a `playId`) stay together for the same reason.

The side is a hash of the trace's ID and `--seed`, compared with `--val-fraction` (default 0.1). A trace
therefore keeps its side when more traces are exported later, and a model trained on an earlier export is
never scored on traces it saw. With few traces the validation file can be empty; `--val-fraction 0`
turns the split off.

### Scrubbing

`--scrub` is for anything that will be published. It replaces the bot's name with `Bot` and each name in the
manifest's `players` with `Player1`, `Player2`, … (whole names only, in any letter case), and replaces
home-directory paths, e-mail addresses, IP addresses and text that looks like an API key with `[path]`,
`[email]`, `[ip]` and `[key]`.

**Scrubbing is best-effort.** It only knows the names the manifest lists. A nickname, a name spelled another
way, a real name said in chat, a base's coordinates or the name of a server all pass through, and names
shorter than three characters are left alone. Read a sample of the scrubbed file yourself before publishing
it.

## Train

```sh
pip install '.[train]'
cp configs/train.example.toml my-run.toml     # set model.base and the data paths
mctrain train --config my-run.toml --dry-run  # token counts only; loads just the tokenizer
mctrain train --config my-run.toml
```

One TOML file holds the run: the base model, the LoRA rank, alpha, dropout and target modules, learning
rate, epochs, batch size, gradient accumulation, the longest example in tokens, the seed and the output
folder. `configs/train.example.toml` lists every setting with its default. Changing `model.base` is all it
takes to try another base model.

What a run does:

1. Applies the base model's chat template to each example. Tool call arguments are given to the template as
   objects, which is what Hugging Face templates expect.
2. Takes the loss on the final assistant message only. Every token before it is masked.
3. Drops, whole, any example longer than `data.max_seq_length` tokens, and reports how many and how long the
   longest was. An example is never cut: cutting would remove the reply or the state it answers.
4. Loads the base model in 4-bit (QLoRA) when there is a CUDA GPU and bitsandbytes is installed, or else
   whole, and trains a LoRA adapter with the `transformers` trainer.
5. With a validation file, measures the loss on it before and after training.
6. Writes `adapter/` (the adapter, and the tokenizer with the chat template that was used) and `run.json`
   (the configuration, each dataset's SHA-256 and counts, the losses, and library versions).

A chat template made for plain chat ignores `tools` and `tool_calls` without saying so. `mctrain train`
checks for that and stops. Use a base model whose template writes tools, give your own Jinja file in
`model.chat_template`, or set it to `"builtin"` for a plain template that ships with this project. A model
that has no chat template gets the built-in one. Whatever template was used is saved in `adapter/`, and the
model has to be served with the same one. The built-in template writes a tool call as
`<tool_call>{"name": ..., "arguments": ...}</tool_call>`; whether a server turns that text back into a tool
call depends on the server, and has not been tried.

### Hardware

The defaults aim at a GPU with 10 GB of memory: 4-bit weights, batch size 1 with the gradient added up over
16 examples, and activation checkpointing. Memory use grows with `data.max_seq_length`, and most of a Task
request is its tool list. Measured with Qwen3's tokenizer on traces from the agent's gym: about 4,400
tokens when the Brain named the tools the Task may use, and 11,500 to 11,900 when it named none and the Task
was offered all 88. The default `max_seq_length` of 8192 leaves the second kind out, every one of them, and
says so. Check the token counts with `--dry-run` first; then raise `max_seq_length` if the memory is there,
or pick a smaller base model, or export only the traces with short tool lists.

| Machine | What happens | Status |
|---|---|---|
| CUDA GPU with bitsandbytes | 4-bit base model, bfloat16 compute | Not tested here |
| CUDA GPU without bitsandbytes | Whole model in bfloat16 | Not tested here |
| Apple MPS | Whole model in float32 (`model.dtype` can set `float16` or `bfloat16`) | Not tested here |
| CPU | Whole model in float32 | Tested with small models |

bitsandbytes needs CUDA, so there is no 4-bit loading on a Mac: there the whole model has to fit in memory.

One reference point, from the Mindcraft-CE project's own model card: QLoRA on a 9B Qwen base with 2,748
examples, learning rate 2e-5, one epoch, on a 24 GB card. This project's default learning rate (1e-4) is a
common LoRA starting value, not a tuned one. No setting here has been tuned on real traces yet.

Written against torch 2.16, transformers 5.27, peft 0.22 and accelerate 1.16. The `train` extra asks for
transformers 5.23 or later because the code uses that version's names (`activation_checkpointing`, `dtype`).

## Score

```sh
mctrain score out/dataset/validation.jsonl --url http://localhost:11434/v1 --model my-model --out out/score.json
```

For each example it sends the same `messages` (without the final assistant message) and `tools` to
`<url>/chat/completions` and compares the reply with the recorded one. It prints a table and, with `--out`,
writes a JSON report with every example's result.

| Measure | Meaning |
|---|---|
| well-formed tool call | The reply has at least one tool call, and each has a name and arguments that parse as a JSON object |
| tools that were offered | Every tool it called is in the example's tool list |
| arguments fit the schema | Required arguments present, none the schema forbids, basic types right |
| same tools as recorded | The same tool names in the same order |
| same tools and arguments | And every argument equal (`1` equals `1.0`) |
| arguments right, where the tool matched | Of the arguments of calls whose tool matched, the share with the recorded value |

It also gives the same counts per recorded tool, the latency of each request, and token counts when the
endpoint reports them. An example whose recorded reply is text is only checked for answering with text.

The endpoint can be anything that speaks OpenAI's chat-completions API: Ollama, llama.cpp's server, LM
Studio, vLLM or a hosted API. `--key-env NAME` sends the key in that environment variable; without the flag
no key is sent, so a key meant for one service never goes to another. `--temperature` defaults to 0.
`--limit` and `--workers` bound the number of requests and how many run at once.

Agreement with a recording is not the same as playing well: another tool can be just as right. Use the score
to compare models cheaply and to catch a model that cannot form tool calls, then play.

## Relabel

```sh
mctrain relabel path/to/student/training --out out/teacher.jsonl \
  --url https://teacher.example/v1 --model teacher-model --key-env TEACHER_API_KEY \
  --teacher-terms-allow-training
```

A student model that plays reaches situations the teacher's own traces never show, most of all after its
own mistakes. `relabel` takes each selected call of the student's traces, sends the request exactly as it
was recorded to a teacher, and writes an example whose final assistant message is the teacher's reply. Train
on the first dataset plus these, play again, and repeat: that loop is DAgger. `mctrain train --train-file`
takes one file, so join datasets first (`cat a.jsonl b.jsonl > both.jsonl`).

- **The flag is required.** Whether a teacher's replies may train another model depends on its provider's
  terms and the model's license. Without `--teacher-terms-allow-training` the command explains this and exits
  without sending anything. Several hosted APIs do not allow it.
- Every state the student reached is relabeled, whatever became of the student's own reply (an error, a
  dropped reply, a failed directive). There is no outcome filter. A request that repeats an earlier one of
  the same trace is sent once.
- The student's traces follow the same permission rule as export, because the student's earlier replies are
  part of each request.
- A teacher reply is not used when a tool call in it is malformed, when it calls a tool that was not offered,
  when it is empty, or when it calls no tool although tools were offered (`--keep-text-replies` keeps those).
- `meta` names the trace and call that were relabeled, and `meta.relabel` the teacher, the student's model
  and the student's status. `meta.model` is the teacher, since it wrote the final message.
- `--dry-run` counts the requests without sending any. `--resume` continues a file, skipping the calls
  it already holds. `--scrub` and `--think` work as in export.

## Trying a model at once

```sh
mctrain serve --base Qwen/Qwen3-4B --adapter out/run/adapter --port 8000
```

loads the base model, merges the adapter into it when one is given, and answers
`POST /v1/chat/completions` in OpenAI's shape. `mctrain score` and `mctrain relabel` can be pointed at it
(`--url http://127.0.0.1:8000/v1`), and so can the agent (step 5 below), which is the short way from a
finished run to seeing the model play. Without `--adapter` it serves the base model as it is, for a "before"
to compare with.

The prompt is written with the chat template saved in the adapter's folder, the one training used. Tool
calls are read back from `<tool_call>{"name": ..., "arguments": ...}</tool_call>` in the model's text, which
is what Qwen's template, Hermes-style templates and the built-in one have a model write; a model that writes
its calls another way gets them back as plain text. `--no-thinking` gives the template
`enable_thinking=false`.

It answers one request at a time, does not stream, and keeps nothing between requests, so every request
pays for its whole prompt again. It is for trying a model, not for playing with one: on a CPU a Task request
of 4,400 tokens took 30 to 50 seconds with a 0.6B model. Serve a model you mean to keep through the route
below.

## Serving a trained adapter

The agent talks to a model server, so the adapter has to become a model a server can load. The route is:
merge the adapter into the base model, convert the result to GGUF, load it in a server, and point the
agent's profile at it. Steps 1 to 4 were run with llama.cpp for this version; what was not run is marked.

**1. Merge.** Load the base model whole (not in 4-bit), apply the adapter, and save the merged weights.
Then put the base model's own tokenizer files next to them:

```python
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = "Qwen/Qwen3-4B"
model = AutoModelForCausalLM.from_pretrained(base, dtype="auto")
PeftModel.from_pretrained(model, "out/run/adapter").merge_and_unload().save_pretrained("out/merged")
snapshot_download(
  base,
  local_dir="out/merged",
  allow_patterns=[
    "tokenizer*",
    "vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
  ],
)
```

The tokenizer files come from the base model, not from `out/run/adapter`, because llama.cpp's conversion
script runs an older transformers that cannot read a tokenizer saved by transformers 5 (it stops with
`'list' object has no attribute 'keys'`). Training does not change the tokenizer, so the base model's files
are the right ones.

**2. Convert to GGUF** with llama.cpp. Its conversion script pins its own versions of torch and
transformers, so give it a Python environment of its own:

```sh
git clone https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python llama.cpp/convert_hf_to_gguf.py out/merged --outfile out/model-bf16.gguf --outtype bf16

cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama-server llama-quantize
llama.cpp/build/bin/llama-quantize out/model-bf16.gguf out/model-Q4_K_M.gguf Q4_K_M
```

**3. Load it in a server.** Give the server a context window larger than the agent's requests. A Task
request with its tool list is several thousand tokens; a server with a smaller window refuses it or cuts
it.

- llama.cpp:
  `llama.cpp/build/bin/llama-server -m out/model-Q4_K_M.gguf --alias my-task-model -c 8192 --port 8080`.
  The server builds prompts with the chat template stored in the GGUF, which tool calling needs (`--jinja`,
  on by default in current builds). If the adapter was trained with another template (`model.chat_template`
  in the configuration), pass the one saved with it: `--chat-template-file out/run/adapter/chat_template.jinja`.
- Ollama (not run): write a `Modelfile` with the line `FROM /absolute/path/model-Q4_K_M.gguf`, then run
  `ollama create my-task-model` in that folder. Ollama's own templates are written in Go's template syntax,
  not Jinja. If the model does not call tools through Ollama, copy the `TEMPLATE` block of the base model's
  library entry (`ollama show --modelfile <base>`) into the Modelfile and create the model again, and set
  the context window with `PARAMETER num_ctx 8192`.
- LM Studio (not run): `lms import out/model-Q4_K_M.gguf`, then load the model and start the local server.

**4. Check it before playing.**

```sh
mctrain score out/dataset/validation.jsonl --url http://127.0.0.1:8080/v1 --model my-task-model
```

shows at once whether the served model forms tool calls. A model that learned well in training and returns
no tool calls here is most likely being served with a different chat template than it was trained with.

**5. Point the agent at it.** In the bot's profile, set the Task role's model. For any OpenAI-compatible
server such as `llama-server` or `mctrain serve`:

```json
{ "task_model": { "api": "lmstudio", "model": "my-task-model", "url": "http://127.0.0.1:8080/v1" } }
```

`lmstudio` is the agent's client for a local OpenAI-compatible server at an address; it was run this way
against `mctrain serve`. A local model is slow to answer long prompts on modest hardware, so raise
`request_timeout_seconds` in the profile if requests time out.

or for Ollama:

```json
{ "task_model": "ollama/my-task-model" }
```

The agent's `docs/agent-system.md` describes `brain_model`, `task_model` and `rp_model`. To have the new
model's own traces marked `trainingUse: allowed`, which `export` and `relabel` ask for, add a rule for it
to `training.rules` in the agent's settings, as `docs/training-traces.md` describes.

## What has and has not been run

Run for real while writing this version, all on one Linux machine with no GPU:

- The reader, `stats` and `export` on one recorded trace (Brain mode, 10 calls) and on made-up traces.
- `mctrain train` on the CPU, twice. The slow test trains 3 steps on a tiny model with random weights. A
  longer run trained `Qwen/Qwen3-0.6B` for 30 steps on 15 examples from made-up traces: the validation
  loss went from 1.72 to 0.003.
- The serving route, steps 1 to 4, with that adapter: merged, converted to GGUF, quantized to Q4_K_M and
  served by `llama-server`. `mctrain score` against it matched the recorded tool and arguments in 9 of 9
  held-out examples from the made-up traces, and `mctrain relabel` wrote examples from its replies.
- `mctrain score` against the same server with the recorded trace's five Task requests (about 4,600
  tokens each, 30 tools): all five answers were well-formed tool calls, one named the recorded tool.

- `mctrain serve` with stock `Qwen/Qwen3-0.6B` on the CPU, and the agent playing two scenarios of its gym
  against it (profile api `lmstudio`): requests, tool calls and token counts went through and were recorded
  in the traces. It passed neither scenario, as expected of a model that size.
- `stats` and `export` on 31 traces recorded by the agent's gym from recorded replies, and
  `train --dry-run` on the 61 examples they gave (which is where the token counts under "Hardware" come
  from).

The made-up traces are nearly identical to each other, so those numbers show that the pieces work
together. They say nothing about how well a model will play.

Not run, and so untested:

- Training on a CUDA GPU, with or without bitsandbytes 4-bit, and on Apple MPS.
- Training on a dataset from real play. The one recorded trace at hand does not carry permission to be
  trained on.
- `score` and `relabel` against Ollama, LM Studio, vLLM or a hosted API.
- The Ollama and LM Studio steps of "Serving a trained adapter", and playing in the agent with a model
  served by them or by `llama-server`.
- `mctrain serve` on a GPU, and with an adapter of any real size (a slow test serves the tiny model's).
- Serving a model trained with the built-in chat template. Training with it is covered by the slow tests.

## Tests

```sh
pip install -e '.[dev]'
pytest                 # fast: no network, no training libraries needed
pytest --run-slow      # also trains a few steps on the CPU with a tiny model from the Hugging Face hub
ruff check . && ruff format --check .
```

The tests build made-up traces with `tests/tracebuilder.py`. No recorded trace is in this repository,
and none should be added: put traces under `local/`, which git ignores.

The slow tests need the `train` extra and, the first time, a network connection to download
`trl-internal-testing/tiny-Qwen3ForCausalLM` (a model with random weights and Qwen3's chat template).

Python code here is indented with 2 spaces; `ruff format` is configured for it.

## License

CC0 1.0. See `LICENSE`.
