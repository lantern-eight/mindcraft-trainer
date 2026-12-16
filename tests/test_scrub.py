import json

from mctrain.export import collect_examples
from mctrain.scrub import Scrubber, looks_like_key
from mctrain.selection import Selection
from mctrain.traces import find_sessions
from tracebuilder import SessionBuilder, tool_call


def test_names_become_stable_placeholders():
  scrubber = Scrubber("Pebble", ["Juniper", "Moss_2", "Moss", "Pebble", "Al"])
  text = "Pebble follows juniper. MOSS waits, Moss_2 digs. Mossy stone and pebbles stay. Al too."
  assert (
    scrubber.text(text)
    == "Bot follows Player1. Player3 waits, Player2 digs. Mossy stone and pebbles stay. Al too."
  )
  assert scrubber.counts["names"] == 4


def test_a_placeholder_is_never_replaced_again():
  scrubber = Scrubber("Player1", ["Bot", "Player2"])
  assert scrubber.text("Player1 greets Bot and Player2.") == "Bot greets Player1 and Player2."


def test_a_name_with_a_space_is_matched_whole():
  scrubber = Scrubber("Pebble", ["Fern Hollow 7"])
  assert scrubber.text("<Fern Hollow 7> hi Pebble") == "<Player1> hi Bot"


def test_paths_addresses_and_keys_are_taken_out():
  scrubber = Scrubber()
  cases = {
    "saved to /home/fernhollow/worlds/base.json.": "saved to [path]",
    "open /Users/fern/Library/x and C:\\Users\\fern\\notes.txt now": "open [path] and [path] now",
    "mail fern.hollow+mc@example.org please": "mail [email] please",
    "server 203.0.113.7:25565 or 198.51.100.24.": "server [ip]:25565 or [ip].",
    "v6 2001:db8::8a2e:370:7334 and fe80:0:0:0:1:2:3:4": "v6 [ip] and [ip]",
    "key sk-abcDEF1234567890abcdEF12 here": "key [key] here",
    "Authorization: Bearer abcdef.ghijkl-123456789": "Authorization: Bearer [key]",
    "token 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08": "token [key]",
    "mixed aB3dE6gH9jK2mN5pQ8sT1vW4yZ7bC0eF end": "mixed [key] end",
  }
  for text, expected in cases.items():
    assert scrubber.text(text) == expected
  assert scrubber.counts == {"names": 0, "paths": 3, "emails": 1, "ips": 4, "keys": 4}


def test_ordinary_game_text_is_left_alone():
  scrubber = Scrubber("Pebble", ["Juniper"])
  for text in (
    "Position: x: 2.40, y: -60.00, z: 0.50",
    "Minecraft 1.21.1, fork 1.52.1-bedrock.1.54.1",
    "waxed_weathered_cut_copper_stairs_and_some_more_words",
    "directive ce6860e3-8356-41e5-93a9-592bd8310706 ended at 12:30:45",
    "call-699d2acc0a8ee std::vector a::b ::",
    "~/notes and /tmp/run-1/replies.json and /homework",
    "[secret]",
  ):
    assert scrubber.text(text) == text
  assert not looks_like_key("a" * 40 + "Z" * 3)
  assert looks_like_key("0123456789abcdef" * 2)


def test_an_exported_example_is_scrubbed_everywhere(tmp_path):
  builder = SessionBuilder(tmp_path, "20270115-080000-aaaa", bot="Pebble", players=["Juniper"])
  call = tool_call("call-1", "taskDone", {"summary": "Told\nJuniper where\tPebble is: 203.0.113.7"})
  earlier = tool_call("call-0", "collectBlocks", {"type": "oak_log", "num": 2})
  builder.call(
    system="You are Pebble. Never reveal /home/juniper/keys.txt.",
    messages=[
      {"role": "user", "content": "Juniper: come here, pebble"},
      {
        "role": "assistant",
        "content": "Coming, Juniper.",
        "tool_calls": [
          {
            "id": "call-0",
            "type": "function",
            "function": {"name": "collectBlocks", "arguments": json.dumps(earlier["arguments"])},
          }
        ],
      },
      {
        "role": "tool",
        "name": "collectBlocks",
        "tool_call_id": "call-0",
        "content": "Gave 2 oak_log to Juniper.",
      },
    ],
    fresh="Nearby players: Juniper",
    reply={"content": "Done, Juniper.", "toolCalls": [call]},
    model="/home/juniper/models/tiny.gguf",
  )
  builder.write()
  [(_, example)] = list(collect_examples(find_sessions([tmp_path]), Selection(outcomes=()), scrub=True))
  text = json.dumps(example)

  assert "Juniper" not in text and "juniper" not in text and "Pebble" not in text and "pebble" not in text
  assert "203.0.113.7" not in text and "/home/" not in text
  assert example["messages"][0]["content"] == "You are Bot. Never reveal [path]"
  assert example["messages"][1]["content"] == "Player1: come here, Bot"
  assert example["messages"][3]["tool_call_id"] == "call-0"
  assert example["messages"][2]["tool_calls"][0]["id"] == "call-0"
  final = example["messages"][-1]
  assert json.loads(final["tool_calls"][0]["function"]["arguments"]) == {
    "summary": "Told\nPlayer1 where\tBot is: [ip]"
  }
  assert example["meta"]["model"] == "[path]"
  assert example["meta"]["scrubbed"] is True
  assert example["meta"]["sessionId"] == "20270115-080000-aaaa"
