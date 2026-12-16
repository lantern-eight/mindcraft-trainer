"""The `mctrain` command line."""

import argparse
import json
import sys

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
    "--include-sessions-not-allowed-for-training",
    dest="include_not_allowed",
    action="store_true",
    help="also take sessions whose manifest does not say trainingUse: allowed. For private experiments "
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
  sessions, calls = report["sessions"], report["calls"]
  print(f"sessions: {sessions['found']} found, {sessions['used']} used")
  if sessions["skipped"]:
    print(counts_table("Sessions left out", sessions["skipped"]))
  print(
    f"calls: {calls['seen']} seen, {calls['selected']} of the chosen roles and kinds, {calls['kept']} kept"
  )
  if calls["dropped"]:
    print(counts_table("Calls left out", calls["dropped"]))
  for split in ("train", "validation"):
    print(f"{split}: {report['examples'][split]} examples from {report['splitSessions'][split]} sessions")
  if args.val_fraction > 0 and calls["kept"] and not report["examples"]["validation"]:
    print(
      "note: no session fell in the validation split; with few sessions that is chance. Try another --seed."
    )
  if args.scrub:
    replaced = ", ".join(f"{count} {kind}" for kind, count in report["scrubbed"].items())
    print(f"scrubbed: {replaced}. Scrubbing is best-effort: read a sample before publishing.")
  print(f"wrote {args.out}")
  return 0


def build_parser():
  parser = argparse.ArgumentParser(
    prog="mctrain", description="Turns Mindcraft training traces into datasets and fine-tuned models."
  )
  parser.add_argument("--version", action="version", version=f"mctrain {__version__}")
  commands = parser.add_subparsers(dest="command", required=True, metavar="command")

  stats = commands.add_parser("stats", help="show what a set of traces holds")
  stats.add_argument("traces", nargs="+", help="a session folder, a traces folder, or any folder above them")
  stats.add_argument("--json", action="store_true", help="print the counts as JSON")
  stats.set_defaults(run=run_stats)

  export = commands.add_parser("export", help="write a dataset from traces")
  export.add_argument("traces", nargs="+", help="a session folder, a traces folder, or any folder above them")
  export.add_argument("--out", required=True, help="the dataset folder to write")
  add_selection_arguments(export)
  export.add_argument(
    "--think",
    choices=("keep", "strip"),
    default="keep",
    help="what to do with the reply's <think>...</think> text and reported reasoning (default: keep)",
  )
  export.add_argument(
    "--val-fraction",
    type=fraction,
    default=0.1,
    help="share of sessions that go to validation.jsonl; a session is never split (default: 0.1)",
  )
  export.add_argument("--seed", type=int, default=0, help="seed of the train/validation split (default: 0)")
  export.add_argument(
    "--scrub",
    action="store_true",
    help="replace the bot's and players' names with placeholders and take out home paths, e-mail "
    "addresses, IP addresses and anything that looks like an API key. Best-effort",
  )
  export.set_defaults(run=run_export)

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
