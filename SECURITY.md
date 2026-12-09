# Security Policy

## Supported versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a vulnerability

Please report security issues privately through GitHub's
[security advisory flow](https://github.com/Harishwaran18/CSI-Codec/security/advisories/new)
rather than opening a public issue.

Please include:

- The affected version / commit SHA
- A minimal reproduction (code snippet or command)
- Impact assessment (for example: malformed bitstream triggers excessive memory use)

You can expect an acknowledgement within 72 hours and a remediation plan within 7 days.

## Scope

`csicodec` parses untrusted bitstreams (`CSICodec.decompress_bits`). Deserialisation is
limited to a fixed binary header plus an arithmetic-coded symbol stream; the package never
uses `pickle` for user-supplied data. Reports about decompression bombs, integer overflow in
the range coder or path traversal in the CLI export command are in scope.

Model checkpoints are loaded with `torch.load(..., weights_only=True)`; anything that
requires arbitrary Python object deserialisation is out of scope by design.
