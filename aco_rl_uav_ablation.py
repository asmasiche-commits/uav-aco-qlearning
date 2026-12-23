"""
Ablation of the hybrid on scenario S8 (20x20, 3 starts, 3 goals, 30 ants), budget per goal = 600 episodes.
Variants: plain Q-learning; prior only (ACO phase, no feedback); feedback only (no ACO phase: uniform pheromones, feedback active);
full hybrid (ACO phase + feedback). Same maps and tests for all variants. Needs aco_rl_uav_final.py in the same folder.
Usage: python aco_rl_uav_ablation.py --runs 30 --out results_ablation
"""
import argparse, os, random, time
import numpy as np, pandas as pd
import aco_rl_uav_final as B

ANTS, GRID, NS, NG, MOVING, PGB = 30, 20, 3, 3, 6, 600
VARIANTS = ["Q-learning", "Prior only", "Feedback only", "Full hybrid"]

def one(seed):
    rng_env = random.Random(seed)
    env = B.Env(GRID, NS, NG, MOVING, rng_env)
    pairs = [(env.starts[k % NS], env.goals[(k // NS) % NG]) for k in range(B.N_TEST)]
    tests = [(s, g, B.Traj(env, rng_env.random())) for s, g in pairs]
    iters, it_h, n_ep = PGB // ANTS, max(1, (PGB // ANTS) // B.ACO_SHARE_HYBRID), PGB * NG
    out = {}
    for k, v in enumerate(VARIANTS):
        rng = random.Random(seed * 10 + 2 + k)
        feedback_every = B.FEEDBACK_EVERY
        t0 = time.time()
        if v == "Q-learning":
            Q, th, _ = B.run_qlearning(env, rng, n_ep)
        else:
            if v == "Feedback only":
                taus = {g: {c: 1.0 for c in env.cells} for g in env.goals}
            else:
                taus = {g: B.run_aco_goal(env, rng, g, it_h, ANTS)[1] for g in env.goals}
            B.FEEDBACK_EVERY = 10 ** 9 if v == "Prior only" else feedback_every
            Q, th, _ = B.run_qlearning(env, rng, n_ep, taus=taus)
            B.FEEDBACK_EVERY = feedback_every
        tt = time.time() - t0
        res = [B.episode(env, Q, th, tr, s, g, 0.0, False, rng)[0] for s, g, tr in tests]
        ok = [x for x in res if x is not None]
        out[v] = {"success_%": 100.0 * len(ok) / len(res), "steps": float(np.mean(ok)) if ok else np.nan, "time_s": tt}
    return seed, out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=30); ap.add_argument("--out", default="results_ablation")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = []
    for seed in range(a.runs):
        _, out = one(seed)
        for v, r in out.items(): rows.append({"seed": seed, "variant": v, **r})
        print(f"seed {seed + 1}/{a.runs}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "ablation_raw.csv"), index=False)
    print(df.groupby("variant")[["success_%", "time_s"]].agg(["mean", "std"]).round(2).reindex(VARIANTS).to_string())
    from scipy.stats import wilcoxon
    p = df.pivot(index="seed", columns="variant", values="success_%")
    st = []
    for x, y in [("Prior only", "Q-learning"), ("Feedback only", "Q-learning"), ("Full hybrid", "Q-learning"), ("Full hybrid", "Prior only"), ("Full hybrid", "Feedback only")]:
        try: pv = 1.0 if (p[x] == p[y]).all() else wilcoxon(p[x], p[y]).pvalue
        except ValueError: pv = float("nan")
        st.append({"A": x, "B": y, "mean_A": p[x].mean(), "mean_B": p[y].mean(), "p_value": pv})
    st = pd.DataFrame(st).round(4); st.to_csv(os.path.join(a.out, "ablation_wilcoxon.csv"), index=False); print(st.to_string(index=False))
