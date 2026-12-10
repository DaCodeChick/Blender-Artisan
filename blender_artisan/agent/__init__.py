"""Agent harness: prompts, generic tool schemas, session state machine.

The session is pure python and injectable — the Blender bridge drives it
from a timer, tests drive it with fake LLM/tool runners. The agent-facing
tool surface is intentionally tiny and generic:

  discover / describe / execute / inspect / evaluate / checkpoint / finish

Everything else in the modeling engine is reached through `execute`.
"""