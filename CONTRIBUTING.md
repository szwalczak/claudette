# Contributing

Thank you for your interest in Tolk.

**Issues and [Discussions](https://github.com/szwalczak/tolk/discussions) are welcome.** Open
one for a bug, a derivation that looks wrong, a number that does not reproduce on your machine,
or a question about how something works. For a bug, say what you ran, on which machine and Go
version, and what you saw.

**Pull requests are not accepted for now.** Each step of Tolk is derived on paper, reviewed, and
checked by a gradient check or a measurement before it is written. That method does not take
outside patches well. If you have found a fix, describe it in an issue. It will be credited when
it lands.

The rules for the code are in [CLAUDE.md](CLAUDE.md): Go's standard library only, no cgo, a
contract comment on every op, and a gradient check for every backward pass.
