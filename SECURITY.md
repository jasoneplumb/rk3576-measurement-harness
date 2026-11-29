# Security

## Reporting a vulnerability

Report it privately through GitHub: the repository's **Security** tab, then
**Report a vulnerability**. Please do not open a public issue for it. Expect a
first reply within a week.

## Scope

The harness runs model builds and benchmarks inside a pinned Ubuntu 22.04
container, and drives a development board over SSH on a local network. In
scope: anything in this repository that could run code you did not intend,
leak credentials, or damage a board (for example, a script that writes clock,
governor or regulator settings outside the documented range). Out of scope:
the vendor runtimes it pins (RKNN Toolkit 2, ONNX Runtime, TensorFlow) and the
board's own OS image; report those to their maintainers.

The scripts assume a board you own on a trusted network, with passwordless
`sudo` for the clock and governor pins. Do not point them at a shared or
exposed host.
