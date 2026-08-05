# Docs

- [`approach.md`](approach.md) — the problem framing, why synthetic tampering instead of a real fraud dataset, why FastAI/ResNet, and what's worth improving next.
- [`architecture.md`](architecture.md) — system diagrams: training vs. serving split, component map, request flow, deployment shape.
- [`learnings.md`](learnings.md) — a real engineering log of every bug hit getting this to actually run end-to-end across local CPU, Kaggle GPU, and Docker (dependency pinning gaps, cross-platform pickling, native crashes, and the debugging process behind each one).
