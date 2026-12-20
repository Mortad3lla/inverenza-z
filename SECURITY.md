# Security

## Reporting a problem

Please **do not open a public issue** for security problems. Use GitHub's private
[security advisory](../../security/advisories/new) form ("Report a vulnerability") instead.
You will get an answer as soon as possible; please give a way to reproduce the problem.

## What to keep in mind when using inverenza-z

- **GgufServer** listens only on `127.0.0.1` by default. With `--rete` it accepts requests from the whole network:
  **always add `--chiave SECRET`** in that case, otherwise anyone on the network can use the model.
- **GgufWeb** listens only on the same PC and its API only answers the page it served (random token at every start).
  To reach it from another PC use an SSH tunnel, not a public port.
- Model files are data, but a malformed GGUF can still make a reader misbehave: only load models from sources you trust.

## Supported versions

Only the latest release gets fixes.
