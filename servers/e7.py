"""E7: task-gradient-weighted FC alignment and spherical history correction."""
from __future__ import annotations

import re
import csv
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F



EPS = 1e-12
TOL = 1e-5


class Sphere:
    """A CRAFT solution and its fixed-projection, fixed-norm history sphere."""

    def __init__(self, U, rho, h):
        self.U = U
        self.pinv = torch.linalg.pinv(U)
        self.q = self.null(h)
        self.radius = float(self.q.norm())
        # Match base.py's evaluation order even when pinv truncates small singular values.
        self.d = h + self.pinv @ (rho - U @ h)

    def null(self, x):
        return x - self.pinv @ (self.U @ x)

    def tangent(self, x):
        if self.radius <= EPS:
            return torch.zeros_like(x)
        y = self.null(x)
        return y - self.q * ((y @ self.q) / self.q.square().sum())

    def rotate(self, unit_tangent, angle):
        if angle == 0:
            return self.d
        return (self.d + (math.cos(angle) - 1) * self.q
                + (self.radius * math.sin(angle)) * unit_tangent)

    def errors(self, d):
        drift = float((self.U @ (d - self.d)).norm())
        relative = float((d.norm() - self.d.norm()).abs()) / max(float(self.d.norm()), EPS)
        return drift, relative

    def valid(self, d):
        drift, relative = self.errors(d)
        return drift <= TOL and relative <= TOL


def independent_step(sphere, history, weights, cap):
    """Backtrack along the sphere until negative conflict strictly decreases."""
    scores = history @ sphere.d

    def loss(s):
        return float(weights @ s.clamp_max(0).square())

    before = loss(scores)
    angle, status = 0., "no_descent"
    candidate = sphere.d
    coeff = weights * (-scores).clamp_min(0)
    tangent = sphere.tangent(coeff @ history)
    size = float(tangent.norm())
    if size <= EPS:
        status = "zero_tangent"
    else:
        unit = tangent / size
        for k in range(6):
            a = cap / (2 ** k)
            proposal = sphere.rotate(unit, a)
            trial = history @ proposal
            if loss(trial) < before and sphere.valid(proposal):
                candidate, angle, status = proposal, a, "ok"
                break
    return candidate, angle, status, before, loss(history @ candidate)


class DirectionBank:
    """One independently owned CPU FP16 row per recently active client."""
    def __init__(self, window):
        self.window = window
        self.last = {}
        self.directions = {}

    def record(self, t, ids, norms, U):
        expired = [i for i, previous in self.last.items() if t - previous > self.window]
        for i in expired:
            del self.last[i], self.directions[i]
        active = [cid for cid, length in zip(ids, norms) if length > 0]
        if active:
            rows = U.detach().to(device="cpu", dtype=torch.float16)
            for cid, direction in zip(active, rows):
                # A view would keep the whole batch alive after other clients expire.
                if cid in self.directions:
                    self.directions[cid].copy_(direction)
                else:
                    self.directions[cid] = direction.clone()
                self.last[cid] = t
        return len(expired)

    def read(self, ids, like):
        return torch.stack([self.directions[i] for i in ids]).to(like)


def write_rows(folder, name, rows):
    if rows and folder:
        with (Path(folder) / name).open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            if not f.tell():
                writer.writeheader()
            writer.writerows(rows)


class ExpertManifold:
    """Adapted from hallowolrd/CRAFT manifold, algorithms/expert_manifold.py."""
    def __init__(self, args):
        cfg = args.server
        if args.model.name != "SwitchTransformer" or args.model.expert_attention_output:
            raise ValueError("E7 requires switch_transformer with FFN experts only")
        if args.client.get("prox_loss") or args.load_model_path or args.ablation.train != "all":
            raise ValueError("Use client=E7 and train all parameters from scratch")
        self.cfg = args
        self.round_id = 0
        self.previous_expert_updates = {}
        self.step = float(cfg.expert_step)
        if not math.isfinite(self.step) or self.step <= 0:
            raise ValueError("expert_step must be finite and positive")
        self.window = int(cfg.history_window)
        self.decay = float(cfg.memory_decay)
        self.cap = float(cfg.max_angle)
        if not (self.window > 0 and 0 < self.decay <= 1 and 0 <= self.cap <= math.pi/2):
            raise ValueError("Require window > 0, decay in (0,1] and angle in [0,pi/2]")
        self.banks = {}
        self.route_history = {}

    @staticmethod
    def _normalize_client_weights(w):
        return w / w.sum() if w.sum() > 0 else torch.full_like(w, 1 / len(w))

    def _make_sphere(self, key, U, rho, ids, prev):
        h = U.new_zeros(U.size(1)) if prev is None else prev.to(U)
        if h.norm() > 0:
            h = h / h.norm()
        return Sphere(U, rho, h)

    def _step(self, sphere, history, weights, row):
        return independent_step(sphere, history, weights, self.cap)

    def _start(self, key, g, weights, ids):
        lengths = g.norm(dim=1)
        if not torch.isfinite(lengths).all():
            raise FloatingPointError(key)
        active = lengths > 0
        U = g[active] / lengths[active, None]
        prev = self.previous_expert_updates.get(key)
        row = dict(round=self.round_id, group=key, mode="E7", seed=self.cfg.seed,
                   usable=len(U), status="ok", cached=0, history_age=None,
                   conflict_before=None, conflict_after=None, rotation_angle=0.,
                   history_retained_cosine=None, requested_angle=None, replay_miss=0,
                   backtracking_steps=None, aggregation_time_s=None,
                   projection_drift=0., norm_error=0., baseline_norm=None, norm=None)
        if key not in self.banks:
            self.banks[key] = DirectionBank(self.window)
        bank = self.banks[key]
        expired = bank.record(self.round_id, ids, lengths.tolist(), U)
        row.update(cache_entries=len(bank.last), expired_entries=expired,
                   cache_bytes=len(bank.last) * g.size(1) * 2)
        if len(U) < 2:
            row["status"] = "bypass"
            return None, g[active].sum(dim=0), row
        sphere = self._make_sphere(key, U, self._normalize_client_weights(weights[active]), ids, prev)
        if sphere.radius <= EPS:
            row["status"] = "no_history"
        elif self.cap == 0:
            row["status"] = "disabled"
        return sphere, sphere.d, row

    def _finish(self, sphere, d, row):
        if not torch.isfinite(d).all():
            raise FloatingPointError(row["group"])
        row["norm"] = float(d.norm())
        row["baseline_norm"] = float(sphere.d.norm()) if sphere else row["norm"]
        if sphere is not None:
            row["projection_drift"], row["norm_error"] = sphere.errors(d)
            if sphere.radius > EPS:
                row["history_retained_cosine"] = float(F.cosine_similarity(
                    sphere.q, sphere.q + (d - sphere.d), dim=0).clamp(-1, 1))
        # Keep the original E7 manifold.csv schema.
        row.update(match_angle=None, match_distance=None,
                   step_distance=float((d - sphere.d).norm()) if sphere else 0.)
        self.rows.append(row)
        return d

    def _history_mass(self, ctx, bank):
        # Update even on bypass rounds. Match the timestamp of the last
        # nonzero direction and discard masses when their directions expire.
        previous = self.route_history.get(ctx.group_key, {})
        mass = {}
        for cid, timestamp in bank.last.items():
            if timestamp == self.round_id:
                value = ctx.route_mass[cid][ctx.block_id][ctx.expert_id]
                mass[cid] = value
            else:
                mass[cid] = previous[cid]
        self.route_history[ctx.group_key] = mass
        return mass

    def _absent(self, last, selected, like, mass):
        # E7 excludes all selected clients, including those with zero FC updates.
        ages = {i: self.round_id - t for i, t in sorted(last.items())
                if i not in selected and t >= 0 and 1 <= self.round_id - t <= self.window}
        weights = like.new_tensor([mass[i]*self.decay**age for i, age in ages.items()])
        if not len(ages) or weights.sum() <= 0:
            return [], weights, None
        weights = weights / weights.sum()
        return list(ages), weights, float(weights @ like.new_tensor(list(ages.values())))

    def aggregate_expert(self, ctx):
        key = ctx.group_key
        if ctx.route_mass is None:
            raise ValueError(f"Missing gradient route mass for {key}")
        masses = [ctx.route_mass[cid][ctx.block_id][ctx.expert_id] for cid in ctx.client_ids]
        if any(not math.isfinite(m) or m < 0 for m in masses):
            raise ValueError(f"Invalid gradient route mass for {key}")
        # Preserve client order until _start filters out zero updates.
        weights = ctx.client_updates.new_tensor(masses)
        sphere, d, row = self._start(key, ctx.client_updates, weights, ctx.client_ids)
        bank = self.banks[key]
        mass = self._history_mass(ctx, bank)
        row["requested_angle"] = self.cap
        if row["status"] == "ok":
            ids, weights, age = self._absent(bank.last, ctx.client_ids, d, mass)
            row.update(cached=len(ids), history_age=age)
            history = F.normalize(bank.read(ids, d), dim=1) if ids else None
            if history is None:
                row["status"] = "no_cache"
            else:
                d, angle, status, before, after = self._step(sphere, history, weights, row)
                row.update(status=status, rotation_angle=angle,
                           conflict_before=before, conflict_after=after)
                if angle > 0:
                    row["backtracking_steps"] = round(math.log2(self.cap / angle))
                elif status == "no_descent":
                    row["backtracking_steps"] = 5
        return self._finish(sphere, d, row)

    @torch.no_grad()
    def aggregate(self, local_weights, local_deltas, client_ids, model_dict, current_lr, reports):
        start = time.perf_counter()
        self.rows = []
        # Worker completion order can differ from the sampling order.
        ids = [cid for cid, _, _ in reports]
        if sorted(ids) != sorted(client_ids) or len(set(ids)) != len(ids):
            raise ValueError("Mismatched E7 client reports")
        total = sum(n for _, n, _ in reports)
        if total <= 0:
            raise ValueError("Empty E7 round")
        mass = {cid: m for cid, _, m in reports}
        groups = {}
        for name, tensor in model_dict.items():
            match = re.fullmatch(r"(blocks\.\d+\.moe)\.experts\.(\d+)\.((?:ffn\.)?[03]|head)\.(weight|bias)", name)
            if match:
                block, expert, fc, _ = match.groups()
                fc = fc.split(".")[-1]
                groups[(block, int(expert), fc)] = name.rsplit(".", 1)[0]
            else:
                # Includes routers and the optional shared classifier.
                avg = torch.zeros_like(tensor)
                for value, (_, n, _) in zip(local_weights[name], reports):
                    avg.add_(value.to(avg), alpha=n / total)
                model_dict[name] = avg
        # Expert heads use the same CLS route mass as their final FFN,
        # with separate directions, history banks and spherical corrections.
        last = f"blocks.{self.cfg.model.depth - 1}.moe"
        expected = {(block, i, fc) for block, values in mass[ids[0]].items()
                    for i in range(len(values)) for fc in ("0", "3")}
        if self.cfg.model.expert_classifier:
            expected.update((last, i, "head") for i in range(self.cfg.model.num_experts))
        if not groups or set(groups) != expected:
            raise ValueError("Incomplete or unexpected E7 expert groups")

        for (block, expert, fc), key in groups.items():
            names = [key + ".weight", key + ".bias"]
            g = -torch.stack([torch.cat([local_deltas[n][i].flatten() for n in names])
                              for i in range(len(ids))]).float()
            ctx = SimpleNamespace(group_key=key, client_updates=g, client_ids=ids,
                                  route_mass=mass, block_id=block, expert_id=expert)
            d = self.aggregate_expert(ctx)
            self.previous_expert_updates[key] = d
            offset = 0
            for n in names:
                t = model_dict[n]
                delta = d[offset:offset+t.numel()].view_as(t)
                model_dict[n] = t - (self.step * delta).to(t)
                offset += t.numel()
        elapsed = time.perf_counter() - start
        for row in self.rows:
            row["aggregation_time_s"] = elapsed
        write_rows(self.cfg.log_dir, "manifold.csv", self.rows)
        self.round_id += 1
        return model_dict
