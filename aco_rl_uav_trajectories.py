"""
Trajectory figure for Study B: path of each method on ONE map, in ONE test scenario where walls appear in flight.
Trains Q-learning and the hybrid (kappa = B.PRIOR, default 1) exactly as in aco_rl_uav_angleB.py, then replays
one test scenario with every method and records the path.
Test scenario choice (documented, not cherry-picked silently): --test-index N, or, by default, the first test
scenario in which the fixed ACO plan fails and A* with replanning succeeds (a scenario where the walls matter).
The outcome of ALL 20 test scenarios is saved to trajectories_all_tests.csv.
Moving obstacles are not drawn (they change every step); only static obstacles and the appearing walls.
Needs aco_rl_uav_final.py and aco_rl_uav_angleB.py in the same folder.
Usage: python aco_rl_uav_trajectories.py --scenario 2 --seed 0 --out results_traj
       python aco_rl_uav_trajectories.py --scenario 3 --seed 5 --test-index 7 --kappa 5
"""
import argparse, os, random
from types import SimpleNamespace
import numpy as np, pandas as pd
import aco_rl_uav_final as B
import aco_rl_uav_angleB as A

def astar_path(env, traj, start, goal):
    s, t, known, path = start, 0, set(), [start]
    while s != goal and t < env.max_steps:
        A.sense(known, traj, s, t)
        nxt = B.astar_first_step(env, s, goal, known | traj.moving(t + 1))
        if nxt is None:
            if s in traj.at(t + 1): return None, path
            nxt = s
        s, t = nxt, t + 1; path.append(s)
    return (t if s == goal else None), path

def fixed_path(plan, traj):
    if plan is None: return None, []
    pos, i, t, waits, path = plan[0], 0, 0, 0, [plan[0]]
    while pos != plan[-1]:
        if t >= len(plan) * 3: return None, path
        nxt, occ = plan[i + 1], traj.at(t + 1)
        if nxt not in occ: pos, i, waits = nxt, i + 1, 0
        elif pos not in occ and waits < 3: waits += 1
        else: return None, path
        t += 1; path.append(pos)
    return t, path

def replan_path(env, traj, plan, goal, rng):
    if plan is None: return None, []
    path, s, i, t, waits, known, nrep, trace = plan, plan[0], 0, 0, 0, set(), 0, [plan[0]]
    while s != goal and t < env.max_steps:
        A.sense(known, traj, s, t)
        if any(c in known for c in path[i + 1:]):
            if nrep >= A.MAX_REPLAN: return None, trace
            nrep += 1
            proxy = SimpleNamespace(cells=env.cells, nb=env.nb, static=env.static | known, starts=[s], max_steps=env.max_steps)
            best, _ = B.run_aco_goal(proxy, rng, goal, A.REPLAN_ITERS, A.REPLAN_ANTS)
            if s not in best: return None, trace
            path, i = best[s], 0
        nxt, occ = path[i + 1], traj.at(t + 1)
        if nxt not in occ: s, i, waits = nxt, i + 1, 0
        elif s not in occ and waits < 3: waits += 1
        else: return None, trace
        t += 1; trace.append(s)
    return (t if s == goal else None), trace

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-index", type=int, default=None); ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--out", default="results_traj")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    B.PRIOR = a.kappa
    ants, grid, ns, ng, iters, moving, nw = A.SCENARIOS_B[a.scenario]
    seed = a.seed
    rng_env = random.Random(seed)
    env = B.Env(grid, ns, ng, moving, rng_env)
    pairs = [(env.starts[k % ns], env.goals[(k // ns) % ng]) for k in range(B.N_TEST)]
    tests = [(s, g, A.TrajB(env, rng_env.random(), s, g, nw)) for s, g in pairs]
    budget = ants * iters * ng
    rng = random.Random(seed * 10 + 1)
    plans = {g: B.run_aco_goal(env, rng, g, iters, ants)[0] for g in env.goals}
    rng = random.Random(seed * 10 + 2)
    Qq, _, _ = A.run_qlearning_B(env, rng, budget, nw)
    rng = random.Random(seed * 10 + 3)
    taus = {g: B.run_aco_goal(env, rng, g, max(1, iters // B.ACO_SHARE_HYBRID), ants)[1] for g in env.goals}
    Qh, th, _ = A.run_qlearning_B(env, rng, budget, nw, taus=taus)

    def run_all(s, g, tr):
        r = {}
        r["A* (replan)"] = astar_path(env, tr, s, g)
        r["ACO (fixed plan)"] = fixed_path(plans[g].get(s), tr)
        r["ACO (replan)"] = replan_path(env, tr, plans[g].get(s), g, random.Random(seed * 10 + 4))
        r["Q-learning"] = B.episode(env, Qq, None, tr, s, g, 0.0, False, random.Random(seed * 10 + 7))
        r["Hybrid (prior)"] = B.episode(env, Qh, th, tr, s, g, 0.0, False, random.Random(seed * 10 + 8))
        return r
    allres, rows = [], []
    for k, (s, g, tr) in enumerate(tests):
        r = run_all(s, g, tr); allres.append(r)
        rows.append({"test": k, "t_wall": tr.t_event, **{m: v[0] for m, v in r.items()}})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "trajectories_all_tests.csv"), index=False)
    idx = a.test_index
    if idx is None:
        idx = next((k for k, r in enumerate(allres) if r["ACO (fixed plan)"][0] is None and r["A* (replan)"][0] is not None), 0)
    s, g, tr = tests[idx]; r = allres[idx]
    print(f"scenario B{a.scenario}, map seed {seed}, test {idx}, kappa={a.kappa}, walls appear at t={tr.t_event}")
    for m, v in r.items(): print(f"  {m:18s} {'success, %d steps' % v[0] if v[0] is not None else 'FAIL'}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2)); axes = axes.ravel()
    col = {"A* (replan)": "#1b1b1b", "ACO (fixed plan)": "#7f7f7f", "ACO (replan)": "#c05a9b",
           "Q-learning": "#e07b00", "Hybrid (prior)": "#0072b2"}
    n = env.n
    for ax, (m, (steps, path)) in zip(axes, r.items()):
        for c in env.static: ax.add_patch(Rectangle((c[1] - .5, c[0] - .5), 1, 1, color="#bdbdbd"))
        for c in tr.cells: ax.add_patch(Rectangle((c[1] - .5, c[0] - .5), 1, 1, facecolor="#f2b27a", edgecolor="#d9622b", hatch="////", lw=0))
        if path:
            ys, xs = [p[0] for p in path], [p[1] for p in path]
            ax.plot(xs, ys, "-", color=col[m], lw=2.2)
            if len(path) > tr.t_event:
                p = path[tr.t_event]; ax.plot(p[1], p[0], "o", ms=8, mfc="white", mec=col[m], mew=2)
            ax.plot(xs[-1], ys[-1], "X" if steps is None else "s", ms=9, color=col[m])
        ax.plot(s[1], s[0], "^", ms=11, color="#1a6e7e", zorder=5); ax.plot(g[1], g[0], "*", ms=15, color="#d4a017", mec="k", zorder=5)
        ax.set_xlim(-.5, n - .5); ax.set_ylim(n - .5, -.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{m}: " + (f"reached goal, {steps} steps" if steps is not None else "failed"), fontsize=10)
    axes[5].axis("off")
    axes[5].text(0, .95, "Legend", fontsize=11, weight="bold", va="top")
    axes[5].text(0, .82, "grey: static obstacles\nhatched orange: walls appearing\nat t = %d (not known offline)\ntriangle: start    star: goal\nwhite circle: drone position when\nthe walls appear\nsquare: goal reached    X: failure\n\nMoving obstacles are not drawn." % tr.t_event, fontsize=9.5, va="top")
    fig.suptitle(f"Study B, scenario B{a.scenario}, one example map and test scenario (index {idx})", fontsize=11)
    fig.tight_layout(); out = os.path.join(a.out, f"fig_trajectories_B{a.scenario}_seed{seed}_test{idx}.png")
    fig.savefig(out, dpi=220); print("saved", out)

if __name__ == "__main__":
    main()
