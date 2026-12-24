"""CPU smoke test. Run from the repository root with pytest."""
from types import SimpleNamespace as NS
import torch
from models.switch_transformer import SwitchTransformer
from clients.e7_mass import RouteMass
from servers.e7 import ExpertManifold


def test_switch_e7():
    torch.manual_seed(7)
    args = NS(model=NS(name='SwitchTransformer', expert_attention_output=False, depth=2, num_experts=2),
              server=NS(history_window=2, memory_decay=.9, max_angle=.35, expert_step=.1),
              seed=7, log_dir=None, client={}, load_model_path=False, ablation=NS(train='all'))
    for heads in [False, True]:
        args.model.expert_classifier = heads
        server = ExpertManifold(args)
        model = SwitchTransformer(args, embed_dim=16, num_heads=2, depth=2,
                                  expert_hidden_dim=32, base_grid_size=2,
                                  num_experts=2, expert_classifier=heads)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for ids in [[2, 1], [4, 3], [2, 4]]:
            reports, weights, deltas = [], {}, {}
            for cid in ids:
                model.load_state_dict(state)
                model.zero_grad()
                meter = RouteMass(model)
                out = model(torch.randn(cid, 3, 8, 8))
                ce = torch.nn.functional.cross_entropy(out['logit'], torch.arange(cid))
                meter.measure(ce)
                assert all(p.grad is None for p in model.parameters())
                (ce + .01 * out['aux_loss']).backward()
                torch.optim.SGD(model.parameters(), lr=.01).step()
                meter.commit()
                mass = meter.close()
                assert all(sum(v) > 0 for v in mass.values())
                reports.append((cid, cid, mass))
                for k, v in model.state_dict().items():
                    weights.setdefault(k, []).append(v.clone())
                    deltas.setdefault(k, []).append(v - state[k])
            before = state.copy()
            state = server.aggregate(weights, deltas, sorted(ids), state, .01, reports)
            assert len(server.rows) == (10 if heads else 8)
            if heads:
                for i in range(2):
                    group = f"blocks.1.moe.experts.{i}.head"
                    assert group in server.banks
                    names = [group + ".weight", group + ".bias"]
                    change = torch.cat([(before[k] - state[k]).flatten() for k in names])
                    torch.testing.assert_close(change, .1 * server.previous_expert_updates[group])
                    if server.round_id == 2:
                        assert next(r for r in server.rows if r["group"] == group)["cached"] == 2
            else:
                a, b = weights["head.weight"]
                torch.testing.assert_close(state["head.weight"], (ids[0]*a + ids[1]*b) / sum(ids))
            assert all(torch.isfinite(t).all() for t in state.values())
            key = 'blocks.0.moe.router.weight'
            a, b = weights[key]
            torch.testing.assert_close(state[key], (ids[0]*a + ids[1]*b) / sum(ids))
            if server.round_id == 2:
                assert any(r['cached'] for r in server.rows)
