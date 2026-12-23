"""
Validation of the prior strength kappa on NEW maps (seeds 100-129, never used to explore kappa).
Scenario S8 (20x20, 3 starts, 3 goals, 30 ants). Budgets per goal: 300, 600, 900.
kappa values: 1, 2, 5, 10, 20 (hybrid, prior + feedback) vs plain Q-learning. Same maps and tests for all.
Needs aco_rl_uav_final.py in the same folder.
Usage: python aco_rl_uav_kappa_newmaps.py --runs 30 --workers 2 --seed0 100 --out results_kappa_new
"""
import argparse, os, random, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import aco_rl_uav_final as B

ANTS, GRID, NS, NG, MOVING = 30, 20, 3, 3, 6
BUDGETS = [300, 600, 900]
KAPPAS = [1, 2, 5, 10, 20]

def one(job):
    pgb, seed = job
    rng_env = random.Random(seed)
    env = B.Env(GRID, NS, NG, MOVING, rng_env)
    pairs = [(env.starts[k % NS], env.goals[(k // NS) % NG]) for k in range(B.N_TEST)]
    tests = [(s, g, B.Traj(env, rng_env.random())) for s, g in pairs]
    iters, n_ep = pgb // ANTS, pgb * NG
    it_h = max(1, iters // B.ACO_SHARE_HYBRID)
    out = {}
    rng = random.Random(seed * 10 + 2)
    Q, th, _ = B.run_qlearning(env, rng, n_ep)
    res = [B.episode(env, Q, None, tr, s, g, 0.0, False, rng)[0] for s, g, tr in tests]
    out["Q-learning"] = 100.0 * sum(x is not None for x in res) / len(res)
    for kappa in KAPPAS:
        B.PRIOR = float(kappa)
        rng = random.Random(seed * 10 + 3)
        taus = {g: B.run_aco_goal(env, rng, g, it_h, ANTS)[1] for g in env.goals}
        Q, th, _ = B.run_qlearning(env, rng, n_ep, taus=taus)
        res = [B.episode(env, Q, th, tr, s, g, 0.0, False, rng)[0] for s, g, tr in tests]
        out[f"kappa={kappa}"] = 100.0 * sum(x is not None for x in res) / len(res)
    return pgb, seed, out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=100); ap.add_argument("--out", default="results_kappa_new")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(b, a.seed0 + s) for b in BUDGETS for s in range(a.runs)]
    rows = []
    with Pool(a.workers) as p:
        for i, (pgb, seed, out) in enumerate(p.imap_unordered(one, jobs), 1):
            for m, v in out.items(): rows.append({"budget_per_goal": pgb, "seed": seed, "method": m, "success_%": v})
            print(f"[{i}/{len(jobs)}]", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "kappa_new_raw.csv"), index=False)
    order = ["Q-learning"] + [f"kappa={k}" for k in KAPPAS]
    s = df.groupby(["budget_per_goal", "method"])["success_%"].agg(["mean", "std"]).round(1)
    s.to_csv(os.path.join(a.out, "kappa_new_summary.csv")); print(s.unstack(0).reindex(order).to_string())
    from scipy.stats import wilcoxon
    st = []
    for b, d in df.groupby("budget_per_goal"):
        pv = d.pivot(index="seed", columns="method", values="success_%")
        for m in order[1:]:
            x, y = pv[m], pv["Q-learning"]
            try: p_ = 1.0 if (x == y).all() else wilcoxon(x, y).pvalue
            except ValueError: p_ = float("nan")
            st.append({"budget_per_goal": b, "method": m, "mean": x.mean(), "mean_Q": y.mean(), "p_raw": p_})
    st = pd.DataFrame(st)
    # Holm within each budget (5 comparisons)
    def holm(p):
        o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
        for r, i in enumerate(o): run = max(run, (n - r) * p[i]); adj[i] = min(1, run)
        return adj
    st["p_holm"] = st.groupby("budget_per_goal")["p_raw"].transform(lambda x: holm(x.values))
    st.round(4).to_csv(os.path.join(a.out, "kappa_new_wilcoxon.csv"), index=False); print(st.round(4).to_string(index=False))
