# core/

Shared pieces every backend uses.

- [`tiered/`](tiered/): the four-tier memory system (HDD → SSD → RAM → VRAM). Every backend loads model data through it.
- [`residual/`](residual/): residual self-speculation (RSS). Weights are split into resident coarse bits (the draft) and streamable fine bits (the residual), with fast AVX2/VNNI kernels and reference kernels. The fine tiles flow through `tiered/`.
- *(next)* the backend interface, request/response types, scheduling and batching, and the OpenAI-compatible server.

A backend plugs in by implementing the interface. Adding a new model shouldn't need changes in `core/`.
