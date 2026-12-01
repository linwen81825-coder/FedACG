# Adaptive Expert Momentum — Scheme A

Base commit: `ee0e19e2bdbff82e9e0ed07a61093a89174fb3a4`

## Scope

Only Expert momentum adaptation is changed. Backbone and Router continue to use the original FedACG lookahead, momentum coefficient (`server.momentum`), and all-selected-client equal averaging. Expert aggregation remains an equal mean over only the clients that actually activated that Expert. Client training and the existing Prox term are unchanged.

## Scheme A: EMA-smoothed cosine + hysteresis

For each Expert, compute the raw direction cosine after aggregation:

`c[e,t] = cosine(Delta[e,t], m[e,t-1])`

Smooth valid observations with an exponential moving average:

`c_ema[e,t] = rho * c_ema[e,t-1] + (1-rho) * c[e,t]`

For the first valid observation, initialize `c_ema[e,t] = c[e,t]`. If the Expert is inactive or either vector has near-zero norm (cosine is unavailable), retain the previous EMA and do not change beta.

Use state-dependent hysteresis to select beta for the NEXT round:

- If the current beta is high and `c_ema < down_threshold`, switch to `beta_low`.
- If the current beta is low and `c_ema > up_threshold`, restore `beta_high`.
- Otherwise keep the current beta.

The gap between the negative down-threshold and positive up-threshold prevents small sign changes around zero from immediately reversing the previous decision.

The EMA affects only the decision signal. The current round's lookahead and momentum update continue to use the same `beta_used`, preserving the one-round-lag design:

`theta_tilde[e,t] = theta[e,t] + beta_used[e,t] * m[e,t-1]`

`m[e,t] = beta_used[e,t] * m[e,t-1] + Delta[e,t]`

`theta[e,t+1] = theta[e,t] + m[e,t]`

## Initial configuration

- `momentum: 0.85` — Backbone/Router original FedACG coefficient.
- `expert_momentum_high: 0.85`
- `expert_momentum_low: 0.30`
- `expert_momentum_cosine_ema_decay: 0.80`
- `expert_momentum_down_threshold: -0.20`
- `expert_momentum_up_threshold: 0.20`
- `expert_momentum_eps: 1e-12`

These are starting values for an experiment, not claimed optimal hyperparameters. The EMA decay of 0.80 gives recent cosine observations weight while reducing one-round noise.

## Diagnostics

- `[ExpertMomentumAdapt]`: emitted only when an Expert changes beta; records raw cosine, EMA cosine, and beta transition.
- `[ExpertAdaptiveMomentum]`: every 10 communication rounds; records active clients, beta used/next, raw cosine, EMA cosine, delta norm, old/new momentum norms, and update/effective-history ratio.
- Existing `[ExpertStats]` and `[ExpertOptimization]` logs remain unchanged.
