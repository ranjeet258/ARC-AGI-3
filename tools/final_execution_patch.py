"""Build a small on-disk patch for the frozen v24 extraction, without serving changes."""

from __future__ import annotations

import inspect
import textwrap


RUNTIME_SOURCE = '''"""Fresh framework timing appended to each model request, preserving old prefixes."""
import json
import math


def _seconds(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0.0, number) if math.isfinite(number) else None


def append_request_clock(agent, messages):
    # step_env is the framework session's bound method, installed before analyze.
    session = getattr(getattr(agent, "_step_env_callback", None), "__self__", None)
    if session is None:
        return False
    try:
        timing = session.timing_payload()
        candidates = [_seconds(timing.get("time_remaining_seconds"))]
        solver = getattr(session, "solver", None)
        soft_clock = getattr(solver, "soft_time_remaining_seconds", None)
        if callable(soft_clock):
            candidates.append(_seconds(soft_clock()))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False
    finite = [value for value in candidates if value is not None]
    if not finite:
        return False
    remaining = min(finite)
    line = ("Runtime budget now: about %.0f seconds of wall time remain. "
            "This is the run deadline, separate from the game's action bar." % remaining)
    if remaining <= 120.0:
        line += (" Time is short. If you already have an evidence-supported short plan, "
                 "execute it and inspect the result; avoid optional diagnostics. "
                 "Do not invent or repeat unsupported actions just to act.")
    # Persist in the caller's growing history: never rewrite a previous message
    # or the shared system prompt, and never insert a changing clock in the prefix.
    messages.append({"role": "user", "content": line})
    count = getattr(agent, "_final_execution_clock_requests", 0) + 1
    agent._final_execution_clock_requests = count
    late = remaining <= 120.0
    if count == 1 or (late and not getattr(agent, "_final_execution_late_seen", False)):
        game = getattr(session, "game", None)
        run = getattr(game, "game_run", None)
        print("FINAL_EXECUTION " + json.dumps({
            "event": "clock_late" if late else "clock_first",
            "game_id": str(getattr(run, "game_id", "unknown")),
            "remaining_s": round(remaining, 3), "request": count,
        }), flush=True)
    if late:
        agent._final_execution_late_seen = True
    return True
'''


def patch_sources(sandbox_source: str, agent_source: str) -> tuple[str, str]:
    """Apply strict, idempotent source edits to the *already v24-patched* bundle."""
    old_builtin = '        "getattr",\n        "hasattr",'
    new_builtin = ('        "getattr",\n'
                   '        "globals",  # FINAL_EXECUTION_SANDBOX_GLOBALS\n'
                   '        "hasattr",')
    old_request = ('                self._maybe_handover()\n'
                   '                latest_request_messages = json.loads(json.dumps(messages))')
    new_request = ('                self._maybe_handover()\n'
                   '                # FINAL_EXECUTION_REQUEST_CLOCK\n'
                   '                from .final_execution_clock import append_request_clock\n'
                   '                append_request_clock(self, messages)\n'
                   '                latest_request_messages = json.loads(json.dumps(messages))')
    if 'FINAL_EXECUTION_SANDBOX_GLOBALS' in sandbox_source:
        if sandbox_source.count(new_builtin) != 1:
            raise RuntimeError('Unexpected prior sandbox compatibility patch')
    else:
        if sandbox_source.count(old_builtin) != 1:
            raise RuntimeError('Frozen v24 sandbox builtin anchor changed')
        sandbox_source = sandbox_source.replace(old_builtin, new_builtin, 1)
    if 'FINAL_EXECUTION_REQUEST_CLOCK' in agent_source:
        if agent_source.count(new_request) != 1:
            raise RuntimeError('Unexpected prior request clock patch')
    else:
        if agent_source.count(old_request) != 1:
            raise RuntimeError('Frozen v24 main request anchor changed')
        agent_source = agent_source.replace(old_request, new_request, 1)
    # No unrestricted builtin mapping or host globals are exposed: the existing
    # sandbox comprehension resolves builtins.globals in the model's exec frame.
    # The main request clock is sampled after scheduling and before snapshots;
    # summary-only requests keep their original, ephemeral history contract.
    compile(sandbox_source, 'python_tool_sandbox.py', 'exec')
    compile(agent_source, 'tool_agent.py', 'exec')
    return sandbox_source, agent_source


def make_install_cell() -> str:
    """Self-contained notebook code; run after source setup, before unpickling bm."""
    transform = inspect.getsource(patch_sources)
    return textwrap.dedent('''\
        # Install two execution fixes in the extracted sources, including subprocess imports.
        from pathlib import Path as _FinalPath
        import json as _final_json
        import sys as _final_sys
        _final_runtime_source = RUNTIME_LITERAL
        TRANSFORM_FUNCTION
        _final_agent_dir = _FinalPath(BUNDLE_DIR) / 'src' / 'ARC3-Inference' / 'inference' / 'agent'
        _final_sandbox_path = _final_agent_dir / 'python_tool_sandbox.py'
        _final_tool_path = _final_agent_dir / 'tool_agent.py'
        _final_clock_path = _final_agent_dir / 'final_execution_clock.py'
        _final_sandbox_old = _final_sandbox_path.read_text(encoding='utf-8')
        _final_tool_old = _final_tool_path.read_text(encoding='utf-8')
        _final_sandbox_new, _final_tool_new = patch_sources(_final_sandbox_old, _final_tool_old)
        compile(_final_runtime_source, str(_final_clock_path), 'exec')
        _final_changed = (_final_sandbox_old != _final_sandbox_new or _final_tool_old != _final_tool_new
                          or not _final_clock_path.exists()
                          or _final_clock_path.read_text(encoding='utf-8') != _final_runtime_source)
        if _final_changed:
            _final_cached = [name for name in ('inference.agent.python_tool_sandbox',
                                              'inference.agent.tool_agent',
                                              'inference.agent.final_execution_clock')
                             if name in _final_sys.modules]
            if _final_cached:
                raise RuntimeError('Execution fixes must install before runtime imports: ' + repr(_final_cached))
            _final_clock_path.write_text(_final_runtime_source, encoding='utf-8')
            _final_sandbox_path.write_text(_final_sandbox_new, encoding='utf-8')
            _final_tool_path.write_text(_final_tool_new, encoding='utf-8')
        print('FINAL_EXECUTION ' + _final_json.dumps({'event': 'installed',
              'changed': _final_changed, 'globals': 'sandbox_only', 'clock': 'fresh_per_request'}))
        ''').replace('RUNTIME_LITERAL', repr(RUNTIME_SOURCE)).replace('        TRANSFORM_FUNCTION\n', transform + '\n').replace('TRANSFORM_FUNCTION\n', transform + '\n')
