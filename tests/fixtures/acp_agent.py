"""Protocol peer for fault injection. It never calls a model or executes agent tools."""

import json
import os
import sys
from pathlib import Path

scenario = sys.argv[1]
log = Path(sys.argv[2])
session = str(os.getpid())
prompt_id = None


def send(**body):
    print(json.dumps(dict(jsonrpc="2.0", **body)), flush=True)


def update(event, **data):
    send(method="session/update", params=dict(sessionId=session, update=dict(sessionUpdate=event, **data)))


def message(text, identity="answer"):
    update("agent_message_chunk", messageId=identity, content=dict(type="text", text=text))


def options():
    return [
        dict(
            id=name,
            name=name,
            category=category,
            type="select",
            currentValue=values[0],
            options=[dict(value=value, name=value) for value in values],
        )
        for name, category, values in [
            ("backend", "model", ["default", "vision"]),
            ("thinking", "thought_level", ["default", "high"]),
            ("fast-mode", "speed", ["off", "fast"]),
            ("mode", "mode", ["default", "read-only", "workspace-write"]),
        ]
    ]


def success():
    message('{"label":')
    message('"chair"}')
    result = dict(stopReason="end_turn")
    if scenario != "unmetered":
        result["usage"] = dict(inputTokens=8, cachedReadTokens=2, outputTokens=3, totalTokens=13)
    send(id=prompt_id, result=result)


for line in sys.stdin:
    req = json.loads(line)
    with log.open("a") as stream:
        print(line.rstrip(), file=stream)
    method = req.get("method")
    params = req.get("params", {})
    if not method:
        if req["result"]["outcome"]["outcome"] == "selected":
            success()
        else:
            send(id=prompt_id, result=dict(stopReason="cancelled"))
        continue

    if method == "initialize":
        if scenario == "startup":
            sys.exit(1)
        caps = dict(
            promptCapabilities={"image": scenario != "text"},
            loadSession=scenario in ("load", "lost", "resume"),
            sessionCapabilities={"resume": {}} if scenario == "resume" else {},
        )
        result = dict(protocolVersion=1, agentCapabilities=caps)
    elif method == "session/new":
        if scenario == "auth":
            send(id=req["id"], error=dict(code=-32000, message="Authentication required"))
            continue
        result = dict(sessionId=session, configOptions=options())
    elif method in ("session/load", "session/resume"):
        if scenario == "lost":
            send(id=req["id"], error=dict(code=-32002, message="Not found"))
            continue
        session = params["sessionId"]
        message("history from the previous session")
        result = dict(configOptions=options())
    elif method == "session/set_config_option":
        opts = options()
        for opt in opts:
            if opt["id"] == params["configId"]:
                opt["currentValue"] = params["value"]
        result = dict(configOptions=opts)
    elif method == "session/prompt":
        prompt_id = req["id"]
        if scenario == "extension":
            send(method="quota/status_update", params={})
        if scenario in ("busy", "rate"):
            send(id=prompt_id, error=dict(code=-32001, message="Rate limit exceeded"))
            if scenario == "busy":
                scenario = "ok"
            continue
        if scenario == "crash":
            message('{"label":"chair"}')
            sys.exit(2)
        if scenario == "wait":
            continue
        if scenario == "guard":
            message(" " * 2500)
            continue
        if scenario in ("cancel", "max_tokens", "refusal"):
            result = dict(stopReason="cancelled" if scenario == "cancel" else scenario)
        elif scenario in ("permission", "escape"):
            target = "../escape" if scenario == "escape" else "edit.py"
            call = dict(toolCallId="call", kind="edit", title="edit", locations=[dict(path=target)])
            choices = [dict(optionId="once", kind="allow_once", name="Allow once")]
            send(
                id="check",
                method="session/request_permission",
                params=dict(sessionId=session, toolCall=call, options=choices),
            )
            continue
        else:
            update("agent_thought_chunk", content=dict(type="text", text="excluded"))
            message("Checking the evidence", "intro")
            update("tool_call", toolCallId="a", title="Read", kind="read", status="in_progress")
            update("tool_call_update", toolCallId="a", status="completed")
            update("usage_update", used=772, size=2048)
            success()
            continue
    elif method == "session/cancel":
        send(id=prompt_id, result=dict(stopReason="cancelled"))
        continue
    else:
        raise AssertionError(method)
    send(id=req["id"], result=result)
