# Command line

barnet installs one command, `barnet`, with a subcommand per task. Every subcommand
first imports the plugins of the project in `--repo` (default: the current directory),
from its `[tool.barnet]` settings, so a project's own studies and components are
available to it.

Exit codes:

- **0:** success;
- **1:** the run cannot start (`--require-clean` outside a clean git checkout of
  barnet, or a stored table it would change without `--replace`), the analysis cannot
  be made (no stored results, no study, mixed code), the project's settings or plugins
  are invalid, or a store command fails;
- **2:** the configuration file is unreadable or invalid, or `analyze --pgf` is given
  without `--figures` (argparse also exits with 2 on a bad command line);
- **3:** a cross-check failed; the results are still written.

```{argparse}
:module: barnet.experiments.cli
:func: build_parser
:prog: barnet
```
