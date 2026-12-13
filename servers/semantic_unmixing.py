"""Historical-prior semantic update unmixing (NumPy, no model dependencies).

Rows of P are expert-specific, gate-weighted class exposure profiles. Rows of
Y are local parameter deltas from the broadcast FedACG lookahead. The model
is an approximate linear explanation of deltas, not class-gradient recovery.
"""
import math

import numpy as np


class SemanticUnmixing:
    def __init__(self, ridge=.1, warmup=10, strength=1., max_ratio=.5):
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("unmix_ridge must be finite and positive")
        if warmup < 0 or not math.isfinite(strength) or strength < 0 or not math.isfinite(max_ratio) or max_ratio < 0:
            raise ValueError("Invalid unmix warmup, strength or maximum correction ratio")
        self.ridge = ridge
        self.warmup = warmup
        self.strength = strength
        self.max_ratio = max_ratio
        self.memory = None
        self.reference_sum = None
        self.reference_rounds = 0
        self.informative_rounds = 0
        self.seen = None

    def step(self, profiles, updates, raw_delta, cohort_size, diagnose=False):
        """Return bias to subtract from raw_delta, plus scalar diagnostics.

        Fit class directions using a proximal ridge update around last round's
        memory. Use the prior-round running reference profile (no current-round
        label leakage when defining the target). Preserve the original raw
        aggregate residual, correcting only the profile mismatch.
        """
        p = np.asarray(profiles, dtype=np.float32)
        y = np.asarray(updates, dtype=np.float32)
        raw = np.asarray(raw_delta, dtype=np.float32)
        if p.ndim != 2 or y.ndim != 2 or raw.ndim != 1 or len(p) != len(y) or y.shape[1] != len(raw) or not 0 < len(p) <= cohort_size:
            raise ValueError("Incompatible semantic unmix arrays")
        if not np.isfinite(p).all() or not np.isfinite(y).all() or not np.isfinite(raw).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-5):
            raise ValueError("Unmix profiles must be normalized and all inputs finite")
        k, classes = p.shape
        if self.memory is None:
            self.memory = np.zeros((classes, y.shape[1]), dtype=np.float32)
            self.reference_sum = np.zeros(classes, dtype=np.float64)
            self.seen = np.zeros(classes, dtype=bool)
        elif self.memory.shape != (classes, y.shape[1]):
            raise ValueError("Semantic memory shape changed")

        pmean = p.mean(0)
        ref = (self.reference_sum / self.reference_rounds
               if self.reference_rounds else pmean.astype(np.float64))
        ref = ref / ref.sum()
        prior_rounds = self.informative_rounds
        new_classes = (pmean > 1e-8) & ~self.seen
        design = p.astype(np.float64)
        kernel = design @ design.T
        # Solve only the K x K system; use FP32 for large parameter matrices.
        inv = np.linalg.solve(kernel + self.ridge * np.eye(k), np.eye(k))
        residual = y - p @ self.memory
        next_memory = self.memory + p.T @ (inv.astype(np.float32) @ residual)
        if not np.isfinite(next_memory).all():
            raise FloatingPointError("Nonfinite class history estimate")

        rank = int(np.linalg.matrix_rank(design - design.mean(0), tol=1e-5))
        # A correction is enabled only after prior informative rounds; do not
        # suppress a newly observed class before it has any history.
        ready = (self.reference_rounds > 0 and prior_rounds >= self.warmup
                 and not new_classes.any())
        bias = np.zeros_like(raw)
        clipped = False
        raw_norm = float(np.linalg.norm(raw.astype(np.float64)))
        if ready and self.strength > 0 and raw_norm > 1e-12:
            # Preserve the residual of the actual baseline delta, including
            # zero-exposure clients; compensate only the observed fraction.
            bias = ((pmean - ref).astype(np.float32) @ next_memory) * (k / cohort_size) * self.strength
            norm = float(np.linalg.norm(bias.astype(np.float64)))
            limit = self.max_ratio * raw_norm
            if norm > limit:
                bias *= limit / norm
                clipped = True

        self.memory = next_memory
        # Only use this round's profiles as a target starting next round.
        self.reference_sum += pmean
        self.reference_rounds += 1
        self.informative_rounds += int(rank > 0)
        self.seen |= pmean > 1e-8
        info = dict(ready=int(ready), history=prior_rounds, rank=rank,
                    seen=int(self.seen.sum()), valid=k,
                    drift=.5 * float(np.abs(pmean - ref).sum()),
                    clipped=int(clipped), raw_norm=raw_norm)
        if diagnose:
            # LOO prediction uses the same prior and ridge, with each row
            # omitted analytically. Training fit alone is not validation.
            fitted_residual = y - p @ next_memory
            hat_diag = np.diag(kernel @ inv)
            scale = max(float(np.linalg.norm(y.astype(np.float64))), 1e-12)
            loo = fitted_residual / np.maximum(1. - hat_diag, 1e-12)[:, None]
            mean_loo = ((y.sum(0)[None, :] - y) / (k - 1) if k > 1 else None)
            corrected = raw - bias
            corrected_norm = float(np.linalg.norm(corrected.astype(np.float64)))
            info.update(prior_error=float(np.linalg.norm(residual.astype(np.float64))) / scale,
                        fit_error=float(np.linalg.norm(fitted_residual.astype(np.float64))) / scale,
                        loo_error=float(np.linalg.norm(loo)) / scale if k > 1 else float("nan"),
                        loo_mean_error=float(np.linalg.norm(y - mean_loo)) / scale if k > 1 else float("nan"),
                        ratio=float(np.linalg.norm(bias.astype(np.float64))) / max(raw_norm, 1e-12),
                        cosine=float(np.dot(raw.astype(np.float64), corrected.astype(np.float64))) /
                               (raw_norm * corrected_norm) if raw_norm > 1e-12 and corrected_norm > 1e-12 else float("nan"))
        return bias, info
