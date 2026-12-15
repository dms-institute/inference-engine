# core/

Shared pieces every backend uses: the backend interface, request/response types, scheduling and batching,
memory and device management, and the OpenAI-compatible server for models that fit that shape.

A backend plugs in by implementing the interface. It should not need changes in `core/` to add a new model.
