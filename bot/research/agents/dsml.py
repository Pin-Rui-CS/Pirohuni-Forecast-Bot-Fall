"""Decode a single DeepSeek tool call when the model switches out of JSON."""
from __future__ import annotations

import json
import re

PREFIX = "<｜DSML｜ calls>"
_START = re.compile(r'<｜DSML｜ calls>\s*<｜DSML｜ invoke name=')
_END = re.compile(r'</｜DSML｜ invoke>\s*</｜DSML｜ calls>$')
_PARAM = re.compile(r'<｜DSML｜ parameter name="(\w+)" string="(true|false)">')
_CLOSE = "</｜DSML｜ parameter>"


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field in tool call")
    return result


def decode(text: str) -> dict:
    """Accept tagged parameters or a JSON action with a DSML opening."""
    start = _START.match(text)
    if not start or text.count("<｜DSML｜ invoke") != 1:
        raise ValueError("expected one tool call")
    body = text[start.end():].strip()
    end = _END.search(body)
    if end:
        body = body[:end.start()].rstrip()

    # Some replies switch back to JSON right after 'invoke name='.
    if re.match(r'"\w+"\s*[:,}]', body):
        if end:
            body = body.removesuffix(_CLOSE)
        prefix = "{" if re.match(r'"action"\s*:', body) else '{"action":'
        return json.loads(prefix + body, object_pairs_hook=_unique)

    if not end:
        raise ValueError("unfinished tool call")
    name = re.match(r'"(\w+)">', body)
    if name:
        action = {"action": name[1]}
        body = body[name.end():].lstrip()
    elif body.startswith('"action" string="true">'):
        # The invoke tag itself holds the first parameter.
        action = {}
        body = "<｜DSML｜ parameter name=" + body
    else:
        raise ValueError("missing tool name")

    while body:
        param = _PARAM.match(body)
        if not param or param[1] in action:
            raise ValueError("invalid or duplicate tool parameter")
        key, string = param.groups()
        value, close, rest = body[param.end():].partition(_CLOSE)
        if not close or "<｜DSML｜" in value:
            raise ValueError("unfinished tool parameter")
        body = rest.lstrip()
        if key in {"urls", "queries", "rows"} and value.lstrip().startswith("["):
            # A list can be marked as a string or end with a stray JSON
            # object closer. Require a complete array in either case.
            value = json.loads(value.rstrip().removesuffix("}"), object_pairs_hook=_unique)
        elif string == "false":
            value = json.loads(value, object_pairs_hook=_unique)
        action[key] = value
    return action
