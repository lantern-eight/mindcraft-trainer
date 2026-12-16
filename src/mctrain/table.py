"""Plain text tables for the terminal."""


def render_table(headers, rows, title=None):
  """A table as text: columns padded to their widest cell, numbers right-aligned."""
  cells = [[_cell(value) for value in row] for row in rows]
  widths = [max([len(str(header))] + [len(row[i]) for row in cells]) for i, header in enumerate(headers)]
  numeric = [bool(rows) and all(_is_number(row[i]) for row in rows) for i in range(len(headers))]

  def line(values):
    padded = [
      value.rjust(widths[i]) if numeric[i] else value.ljust(widths[i]) for i, value in enumerate(values)
    ]
    return "  ".join(padded).rstrip()

  lines = [title] if title else []
  lines.append(line([str(header) for header in headers]))
  lines.append(line(["-" * width for width in widths]))
  lines.extend(line(row) for row in cells)
  return "\n".join(lines)


def _is_number(value):
  return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _cell(value):
  if value is None:
    return "-"
  if isinstance(value, float):
    return f"{value:.3f}"
  return str(value)
