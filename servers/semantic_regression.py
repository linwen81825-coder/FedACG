"""Online, round-centered ridge regression for label-induced expert update drift.

The predictor and target reference are fitted from strictly previous rounds.
No client updates or per-client histories need to be retained.
"""
import numpy as np


class SemanticRegression:
    def __init__(self, decay=.95, ridge=.001, warmup=10, strength=1., max_ratio=.5):
        if not (0 < decay <= 1 and ridge > 0 and warmup >= 1 and
                0 <= strength <= 1 and max_ratio >= 0):
            raise ValueError('Invalid expert semantic regression options')
        self.decay, self.ridge, self.warmup = decay, ridge, warmup
        self.strength, self.max_ratio = strength, max_ratio
        self.gram = self.cross = self.ref_sum = None
        self.cross_scale = 1.
        self.mass = 0.
        self.rounds = 0

    def step(self, p, y, raw, denominator, diagnose=False, out=None):
        """p/y: valid routed clients only. raw/denominator: original aggregation cohort.

        Returns a correction to subtract from the original aggregate. The
        reference q is a historical equal-client mean of routed distributions.
        Missing routes contribute zero correction, not fictitious observations.
        """
        p = np.asarray(p, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        raw = np.asarray(raw, dtype=np.float32)
        n = len(p)
        correction = np.zeros_like(raw)
        info = dict(valid=n, history=self.rounds, rank=0, ready=0,
                    drift=np.nan, r2=np.nan, ratio=0., clipped=0, cosine=1.)
        if not n:
            return correction, info
        pbar = p.mean(axis=0)
        x = p - pbar
        if diagnose:
            z = y - y.mean(axis=0)
        if self.mass > 0:
            q = self.ref_sum / self.mass
            info['drift'] = float(np.abs(pbar - q).sum() / 2)
            if self.gram is not None:
                rank = int(np.linalg.matrix_rank(self.gram))
                info['rank'] = rank
                if self.rounds >= self.warmup and rank > 0:
                    # Only C x C solve; C x D cross stores sufficient statistics.
                    a = self.gram + np.eye(len(q), dtype=np.float32) * (self.ridge * self.mass)
                    # Compute correction without materializing a C x D fitted matrix.
                    # Stored self.cross is actual_cross / self.cross_scale (lazy decay).
                    coeff = np.linalg.solve(a, (pbar - q) * (n / denominator))
                    correction = (coeff * np.float32(self.cross_scale)) @ self.cross
                    if self.strength != 1.0:
                        correction *= self.strength
                    if not np.isfinite(correction).all():
                        raise FloatingPointError('Nonfinite semantic correction')
                    info['ready'] = 1
                    raw_norm = float(np.linalg.norm(raw))
                    norm = float(np.linalg.norm(correction))
                    limit = self.max_ratio * raw_norm
                    if norm > limit and norm > 0:
                        correction *= limit / norm
                        norm = limit
                        info['clipped'] = 1
                    info['ratio'] = norm / max(raw_norm, 1e-12)
                    if diagnose:
                        pred = (np.linalg.solve(a, x.T).T * np.float32(self.cross_scale)) @ self.cross
                        sst = float(np.sum(z * z))
                        if sst > 1e-20:
                            info['r2'] = 1. - float(np.sum((z - pred) ** 2)) / sst
                        corrected = raw - correction
                        norms = raw_norm * float(np.linalg.norm(corrected))
                        if norms > 1e-20:
                            info['cosine'] = float(np.dot(raw, corrected) / norms)

        # Observe only after computing this round's correction/held-out diagnostics.
        # A singleton has no within-round contrast; it contributes only to q.
        if self.gram is None:
            self.gram = np.zeros((p.shape[1], p.shape[1]), dtype=np.float32)
            self.cross = np.zeros((p.shape[1], y.shape[1]), dtype=np.float32)
            self.ref_sum = np.zeros(p.shape[1], dtype=np.float32)
            self.cross_scale = 1.
        if self.cross_scale < 1e-6:
            # Materialize the decayed cross once every ~log(1e-6)/log(decay) rounds.
            self.cross *= np.float32(self.cross_scale)
            self.cross_scale = 1.
        self.gram *= self.decay
        self.cross_scale *= self.decay
        self.ref_sum *= self.decay
        self.mass = self.decay * self.mass + 1.
        self.ref_sum += pbar
        if n >= 2:
            self.gram += (x.T @ x) / n
            # x has zero mean across clients, so x.T @ (y - y.mean(0)) == x.T @ y.
            # actual_cross_new = decay * actual_old + x.T @ y / n
            #                  = cross_scale * (cross_old + x.T @ y / (n * cross_scale)).
            scaled_x = x.T * np.float32(1.0 / (n * self.cross_scale))
            if out is not None and out.shape == (p.shape[1], y.shape[1]):
                np.matmul(scaled_x, y, out=out)
                self.cross += out
            else:
                self.cross += scaled_x @ y
            if np.any(x):
                self.rounds += 1
        return correction, info
