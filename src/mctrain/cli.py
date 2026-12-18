"""The `mctrain` command line."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .selection import OUTCOMES, Selection
from .table import render_table


def comma_list(text):
  return tuple(part.strip() for part in text.split(",") if part.strip())


def outcome_list(text):
  names = comma_list(text)
  unknown = [name for name in names if name not in OUTCOMES]
  if unknown or not names:
    raise argparse.ArgumentTypeError(f"choose from {', '.join(OUTCOMES)}")
  return names


def fraction(text):
  value = float(text)
  if not 0 <= value < 1:
    raise argparse.ArgumentTypeError("must be at least 0 and below 1")
  return value


def add_selection_arguments(parser, outcome=True):
  parser.add_argument(
    "--roles", type=comma_list, default=("task",), metavar="ROLE[,ROLE]", help="roles to take (default: task)"
  )
  parser.add_argument(
    "--kinds",
    type=comma_list,
    default=("tools",),
    metavar="KIND[,KIND]",
    help="call kinds to take: tools, text (default: tools)",
  )
  parser.add_argument(
    "--include-traces-not-allowed-for-training",
    dest="include_not_allowed",
    action="store_true",
    help="also take traces whose manifest does not say trainingUse: allowed. For private experiments "
    "only: nothing says those replies may be trained on. Each such example's meta says so",
  )
  if not outcome:
    return
  parser.add_argument(
    "--outcome",
    type=outcome_list,
    default=("directive-done", "scenario-pass"),
    metavar="NAME[,NAME]",
    help=f"keep a call when any of these holds: {', '.join(OUTCOMES)} "
    "(default: directive-done,scenario-pass). A call with a bad label is left out",
  )
  parser.add_argument("--no-outcome-filter", action="store_true", help="keep calls however the work came out")
  parser.add_argument(
    "--min-rating",
    type=int,
    default=4,
    choices=range(1, 6),
    metavar="N",
    help="a number rating at or above N is a good label; 2 and below is always bad (default: 4)",
  )
  parser.add_argument(
    "--drop-failed-tools",
    action="store_true",
    help="leave out calls whose own tool calls all ended failed or blocked",
  )


def add_think_argument(parser):
  parser.add_argument(
    "--think",
    choices=("keep", "strip"),
    default="keep",
    help="what to do with the reply's <think>...</think> text and reported reasoning (default: keep)",
  )


def add_scrub_argument(parser):
  parser.add_argument(
    "--scrub",
    action="store_true",
    help="replace the bot's and players' names with placeholders and take out home paths, e-mail "
    "addresses, IP addresses and anything that looks like an API key. Best-effort",
  )


def selection_from(args, **overrides):
  fields = {"roles": args.roles, "kinds": args.kinds, "include_not_allowed": args.include_not_allowed}
  if hasattr(args, "outcome"):
    fields["outcomes"] = () if args.no_outcome_filter else args.outcome
    fields["min_rating"] = args.min_rating
    fields["drop_failed_tools"] = args.drop_failed_tools
  return Selection(**{**fields, **overrides})


def counts_table(title, counts):
  rows = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
  return render_table(["reason", "count"], rows, title=title)


def run_stats(args):
  from .stats import gather, render

  stats = gather(args.traces)
  print(json.dumps(stats, indent=2) if args.json else render(stats))
  return 0


def run_export(args):
  from .export import export

  report = export(
    args.traces,
    args.out,
    selection_from(args),
    think=args.think,
    scrub=args.scrub,
    validation_fraction=args.val_fraction,
    seed=args.seed,
  )
  traces, calls = report["traces"], report["calls"]
  print(f"traces: {traces['found']} found, {traces['used']} used")
  if traces["skipped"]:
    print(counts_table("Traces left out", traces["skipped"]))
  print(
    f"calls: {calls['seen']} seen, {calls['selected']} of the chosen roles and kinds, {calls['kept']} kept"
  )
  if calls["dropped"]:
    print(counts_table("Calls left out", calls["dropped"]))
  for split in ("train", "validation"):
    print(f"{split}: {report['examples'][split]} examples from {report['splitTraces'][split]} traces")
  if args.val_fraction > 0 and calls["kept"] and not report["examples"]["validation"]:
    print("note: no trace fell in the validation split; with few traces that is chance. Try another --seed.")
  if args.scrub:
    replaced = ", ".join(f"{count} {kind}" for kind, count in report["scrubbed"].items())
    print(f"scrubbed: {replaced}. Scrubbing is best-effort: read a sample before publishing.")
  print(f"wrote {args.out}")
  return 0


def add_endpoint_arguments(parser, who):
  parser.add_argument(
    "--url", required=True, help=f"the {who}'s OpenAI-compatible base URL, such as http://localhost:11434/v1"
  )
  parser.add_argument("--model", required=True, help=f"the {who}'s model name as the endpoint knows it")
  parser.add_argument(
    "--key-env",
    metavar="NAME",
    help="the environment variable that holds the API key; no key is sent without it",
  )
  parser.add_argument(
    "--timeout", type=float, default=120.0, help="seconds to wait for one answer (default: 120)"
  )
  parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default: 0)")
  parser.add_argument(
    "--max-tokens", type=int, help="the most tokens one answer may have (default: the endpoint's)"
  )
  parser.add_argument("--workers", type=int, default=1, help="requests sent at the same time (default: 1)")
  parser.add_argument("--limit", type=int, help="stop after this many requests")


def client_from(args):
  from .client import ChatClient, api_key_from

  params = {"temperature": args.temperature}
  if args.max_tokens:
    params["max_tokens"] = args.max_tokens
  key = api_key_from(args.key_env, os.environ)
  return ChatClient(args.url, args.model, api_key=key, timeout=args.timeout, params=params)


def progress_printer():
  """Shows `done/total` on a terminal and stays quiet when the output is a file."""
  if not sys.stderr.isatty():
    return None

  def show(done, total):
    print(f"\r{done}/{total}", end="\n" if done == total else "", file=sys.stderr, flush=True)

  return show


def run_score(args):
  from .score import render, score, write_report

  report = score(
    client_from(args), args.dataset, limit=args.limit, workers=args.workers, progress=progress_printer()
  )
  print(render(report))
  # A few of the errors, enough to see what is wrong with the endpoint.
  errors = sorted({result["error"] for result in report["results"] if "error" in result})
  for error in errors[:3]:
    print(f"  {error}", file=sys.stderr)
  if args.out:
    write_report(report, args.out)
    print(f"wrote {args.out}")
  return 0


def run_relabel(args):
  from .relabel import PermissionNotStated, relabel

  out = Path(args.out)
  if out.exists() and not (args.resume or args.overwrite or args.dry_run):
    raise ValueError(f"{out} exists; add --resume to continue it or --overwrite to replace it")
  selection = selection_from(args, require_used_reply=False, outcomes=())
  try:
    counts = relabel(
      client_from(args),
      args.traces,
      out,
      selection,
      terms_allow_training=args.teacher_terms_allow_training,
      think=args.think,
      scrub=args.scrub,
      keep_text=args.keep_text_replies,
      limit=args.limit,
      workers=args.workers,
      resume=args.resume,
      dry_run=args.dry_run,
      progress=progress_printer(),
    )
  except PermissionNotStated as refusal:
    print(refusal, file=sys.stderr)
    return 2
  print(f"traces: {counts['traces']} found; calls of the chosen roles and kinds: {counts['selected']}")
  if counts.get("stoppedAtLimit"):
    print(f"stopped at --limit {args.limit}; the counts cover the traces read up to there")
  if counts["tracesSkipped"]:
    print(counts_table("Traces left out", counts["tracesSkipped"]))
  if counts["skipped"]:
    print(counts_table("Calls not sent", counts["skipped"]))
  if args.dry_run:
    print(f"dry run: {counts['sent']} requests would be sent to {args.model}; nothing was sent or written")
    return 0
  print(f"sent {counts['sent']} requests to {args.model}; wrote {counts['written']} examples to {out}")
  if counts["unusable"]:
    print(counts_table("Teacher answers not used", counts["unusable"]))
  for error in counts.get("errors", []):
    print(f"  {error}", file=sys.stderr)
  if args.scrub and counts["written"]:
    print("Scrubbing is best-effort: read a sample before publishing.")
  return 0


def run_train(args):
  from .train import train
  from .trainconfig import load_config

  overrides = {
    ("data", "train"): args.train_file,
    ("data", "validation"): args.validation_file,
    ("output", "dir"): args.out,
    ("training", "max_steps"): args.max_steps,
  }
  config = load_config(args.config, overrides)
  report = train(config, dry_run=args.dry_run)
  if args.dry_run:
    print("dry run: the datasets were encoded and counted; nothing was trained or written")
  elif report["data"]["train"]["droppedTooLong"]:
    print(f"{report['data']['train']['droppedTooLong']} training examples were too long and were left out")
  return 0


def run_serve(args):
  from .serve import load_generator, make_server
  from .train import say

  options = {}
  if args.no_thinking:
    options["enable_thinking"] = False
  name = args.name or (Path(args.adapter).resolve().parent.name if args.adapter else args.base)
  generate = load_generator(args.base, args.adapter, args.device, args.dtype, options, log=say)
  server = make_server(args.host, args.port, generate, name, log=say)
  say(f"serving {name} at http://{args.host}:{args.port}/v1 (Ctrl-C stops it)")
  try:
    server.serve_forever()
  finally:
    server.server_close()
  return 0


def build_parser():
  parser = argparse.ArgumentParser(
    prog="mctrain", description="Turns Mindcraft training traces into datasets and fine-tuned models."
  )
  parser.add_argument("--version", action="version", version=f"mctrain {__version__}")
  commands = parser.add_subparsers(dest="command", required=True, metavar="command")

  stats = commands.add_parser("stats", help="show what a set of traces holds")
  stats.add_argument(
    "traces",
    nargs="+",
    help="one trace's folder, a bot's folder of them (training/<bot>), or any folder above",
  )
  stats.add_argument("--json", action="store_true", help="print the counts as JSON")
  stats.set_defaults(run=run_stats)

  export = commands.add_parser("export", help="write a dataset from traces")
  export.add_argument(
    "traces",
    nargs="+",
    help="one trace's folder, a bot's folder of them (training/<bot>), or any folder above",
  )
  export.add_argument("--out", required=True, help="the dataset folder to write")
  add_selection_arguments(export)
  add_think_argument(export)
  export.add_argument(
    "--val-fraction",
    type=fraction,
    default=0.1,
    help="share of traces that go to validation.jsonl; a trace is never split (default: 0.1)",
  )
  export.add_argument("--seed", type=int, default=0, help="seed of the train/validation split (default: 0)")
  add_scrub_argument(export)
  export.set_defaults(run=run_export)

  score = commands.add_parser("score", help="compare a model's replies with the recorded ones")
  score.add_argument("dataset", help="a dataset file, such as validation.jsonl")
  add_endpoint_arguments(score, "model")
  score.add_argument("--out", help="write the full report as JSON to this file")
  score.set_defaults(run=run_score)

  relabel = commands.add_parser("relabel", help="have a teacher answer a student's recorded requests")
  relabel.add_argument("traces", nargs="+", help="the student's traces: a trace folder or any folder above")
  relabel.add_argument("--out", required=True, help="the dataset file to write")
  add_endpoint_arguments(relabel, "teacher")
  relabel.add_argument(
    "--teacher-terms-allow-training",
    action="store_true",
    help="state that the teacher's terms of service and license allow training another model on its "
    "replies. Without it the command refuses to run",
  )
  add_selection_arguments(relabel, outcome=False)
  add_think_argument(relabel)
  add_scrub_argument(relabel)
  relabel.add_argument(
    "--keep-text-replies",
    action="store_true",
    help="keep a teacher reply that calls no tool although tools were offered",
  )
  relabel.add_argument(
    "--resume", action="store_true", help="add to the output file, skipping calls it already holds"
  )
  relabel.add_argument("--overwrite", action="store_true", help="replace the output file")
  relabel.add_argument("--dry-run", action="store_true", help="count the requests without sending any")
  relabel.set_defaults(run=run_relabel)

  train = commands.add_parser("train", help="fine-tune a LoRA adapter on a dataset (needs the train extra)")
  train.add_argument("--config", required=True, help="the training configuration, a TOML file")
  train.add_argument("--train-file", help="the training examples, in place of data.train")
  train.add_argument("--validation-file", help="the held-out examples, in place of data.validation")
  train.add_argument("--out", help="the run's folder, in place of output.dir")
  train.add_argument("--max-steps", type=int, help="stop after this many optimizer steps")
  train.add_argument(
    "--dry-run",
    action="store_true",
    help="encode the datasets with the base model's tokenizer and report their lengths, without training",
  )
  train.set_defaults(run=run_train)

  serve = commands.add_parser(
    "serve", help="serve a base model, with or without an adapter, as a chat endpoint (needs the train extra)"
  )
  serve.add_argument(
    "--base", required=True, help="the base model: a Hugging Face model ID or a local folder"
  )
  serve.add_argument("--adapter", help="a trained adapter's folder, such as out/run/adapter")
  serve.add_argument("--host", default="127.0.0.1", help="the address to listen on (default: 127.0.0.1)")
  serve.add_argument("--port", type=int, default=8000, help="the port to listen on (default: 8000)")
  serve.add_argument("--name", help="the model name to answer with (default: the run's folder, or the base)")
  serve.add_argument("--device", default="auto", choices=["auto", "cpu"], help="where to run the model")
  serve.add_argument(
    "--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"], help="the weights' type"
  )
  serve.add_argument(
    "--no-thinking",
    action="store_true",
    help="give the chat template enable_thinking=false, for a base model whose template takes it",
  )
  serve.set_defaults(run=run_serve)

  return parser


def main(argv=None):
  args = build_parser().parse_args(argv)
  try:
    return args.run(args)
  except (OSError, ValueError) as error:
    print(f"mctrain: {error}", file=sys.stderr)
    return 1
  except KeyboardInterrupt:
    return 130
