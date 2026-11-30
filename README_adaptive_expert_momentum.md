# Adaptive Expert Momentum — FedACG

Base commit: `4cc808c3bb76f165de2e81b52972cb814d27852d`

## Changed files
- `servers/base.py`: adaptive momentum for Experts only.
- `configs/server/FedACG.yaml`: adds Expert-specific momentum settings.

`clients/base_client.py` and `trainers/base_trainer.py` are unchanged from the base commit. The base commit already returns active Expert IDs, passes them to the server, and logs Expert activation/optimization statistics. The existing client Prox term already includes Expert parameters.

## Algorithm

Backbone and Router remain on original FedACG:
- Lookahead and momentum coefficient: `server.momentum` (0.85).
- Original momentum update and all-selected-client equal averaging.

Each Expert maintains an independent momentum and coefficient `beta[e,t]`.

At the beginning of round t:
`theta_tilde[e,t] = theta[e,t] + beta[e,t] * m[e,t-1]`

After local training, compute the equal mean update only over clients that activated Expert e:
`Delta[e,t] = mean_{i in A[e,t]} (theta_local[i,e] - theta_tilde[e,t])`

Update using the SAME coefficient used by this round's Lookahead:
`m[e,t] = beta[e,t] * m[e,t-1] + Delta[e,t]`
`theta[e,t+1] = theta[e,t] + m[e,t]`

Compute:
`c[e,t] = cosine(Delta[e,t], m[e,t-1])`

Select the coefficient for the NEXT round:
- if `c < -threshold`: `beta[e,t+1] = beta_low`
- if `c > +threshold`: `beta[e,t+1] = beta_high`
- otherwise retain `beta[e,t]` (dead zone).

This one-round-lag is necessary: current-round Delta is unavailable when current-round Lookahead is created. If the next round's direction realigns, the coefficient is restored to high after that round's observation.

If an Expert is inactive:
- freeze its global parameter at the pre-Lookahead value;
- decay momentum with the beta used this round;
- retain beta because no direction observation exists.

If Delta or previous momentum has near-zero norm, cosine is NA and beta is retained.

## Initial configuration
- `momentum: 0.85` — Backbone/Router original FedACG coefficient.
- `expert_momentum_high: 0.85`
- `expert_momentum_low: 0.30`
- `expert_momentum_threshold: 0.20`
- `expert_momentum_eps: 1e-12`

These are initial experimental values, not claimed optimal values.

## Logs
- `[ExpertMomentumAdapt]`: whenever an Expert changes beta.
- `[ExpertAdaptiveMomentum]`: every 10 communication rounds; includes active clients, beta used/next, cosine, delta norm, old/new momentum norms, and update/effective-history ratio.
- Existing `[ExpertStats]` and `[ExpertOptimization]` from the base trainer remain unchanged.
