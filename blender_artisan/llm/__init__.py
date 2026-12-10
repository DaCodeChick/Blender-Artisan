"""Model integration: OpenAI-compatible chat completions.

- config:   explicit, model-agnostic endpoint capabilities
- parsing:  response normalization + recovery from malformed JSON output
- client:   stdlib-urllib blocking client + threaded background worker

No third-party dependencies: Blender's bundled Python has no requests.
"""