# Legacy Expert Activity–Momentum Diagnostics

This document describes the earlier, activity-only diagnostic prototype. It has been superseded by the multi-granularity diagnostic system.

Use the current documentation instead:

- `docs/expert_training_diagnostics.md`
- `scripts/run_expert_activity_diagnostics.sh`
- `scripts/analyze_expert_training_diagnostics.py`

The current system records client-level expert updates, routing exposure, gate mass, CLS/Patch dispatches, gradient norms, router statistics, client data profiles, global momentum relationships, and client-update conflict. The training algorithm remains unchanged.

The established participation setting is preserved: `trainer.num_clients=100` and `trainer.participation_rate=0.05`, i.e. five participating clients per round.
