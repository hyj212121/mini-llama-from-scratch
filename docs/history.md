# Project history

The repository originally combined a small C++20 decoder-only inference engine with a separate personal model-adaptation experiment. The original README explicitly described AI pair programming: the author directed the requirements and technical decisions, and AI assistants contributed to implementation and scripting.

The current focus is a lightweight, readable CPU inference engine with reproducible tests. The earlier model-adaptation workflow is historical context rather than a capability of this C++ engine. It is not part of its supported inference formats, test inputs, continuous integration, or distribution instructions.

The revision history and pre-existing project files remain intact. This document deliberately does not republish personal conversations, training examples, private identifiers, external model weights, or other sensitive material. Their presence in an earlier checkout or elsewhere does not imply permission to reuse or redistribute them.

The original inference engine and its build/test/benchmark/documentation files are licensed under the MIT License (see [LICENSE](../LICENSE) and the scope in the [README](../README.md)). This does not grant new rights to unchanged historical `scripts/` or `weights/`; earlier applicable rights and obligations are not changed. External models, adapters, tokenizers, datasets, and any third-party software retain their applicable licenses and permissions. New contributions should be reviewable, tested and clear about AI assistance as appropriate.
