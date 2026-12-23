"""
D* Lite (Koenig & Likhachev, 2002) with replanning as an additional baseline for Study B.
Same environment, same walls, same sensing radius, same test scenarios as aco_rl_uav_angleB.py
(seeds 0-29), compared with A* with replanning. No training. Needs aco_rl_uav_final.py and
aco_rl_uav_angleB.py in the same folder.
Usage: python aco_rl_uav_dstar.py --runs 30 --out results_dstar
"""
import argparse, heapq, os, random, time
import numpy as np, pandas as pd
import aco_rl_uav_final as B
import aco_rl_uav_angleB as A

INF = float("inf")

def dstar_lite_rollout(env, traj, start, goal):
    s, t, known = start, 0, set()
    h = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
    g, rhs, heap, km = {}, {goal: 0.0}, [], 0.0
    blk = set()
    def blocked(u):
        return u != s and (u in env.static or u in blk)
    def key(u):
        m = min(g.get(u, INF), rhs.get(u, INF))
        return (m + h(s, u) + km, m)
    def update(u):
        if u != goal:
            rhs[u] = INF if blocked(u) else min((1 + g.get(v, INF) for v in env.nb[u]), default=INF)
        if g.get(u, INF) != rhs.get(u, INF):
            heapq.heappush(heap, (key(u), u))
    def compute():
        while heap:
            k_old, u = heap[0]
            if not (k_old < key(s) or rhs.get(s, INF) != g.get(s, INF)):
                break
            heapq.heappop(heap)
            if g.get(u, INF) == rhs.get(u, INF):
                continue
            k_new = key(u)
            if k_old < k_new:
                heapq.heappush(heap, (k_new, u))
            elif g.get(u, INF) > rhs.get(u, INF):
                g[u] = rhs[u]
                for p in env.nb[u]: update(p)
            else:
                g[u] = INF
                update(u)
                for p in env.nb[u]: update(p)
    heapq.heappush(heap, (key(goal), goal))
    prev_s = s
    while s != goal and t < env.max_steps:
        A.sense(known, traj, s, t)
        new_blk = known | traj.moving(t + 1)
        changed = (new_blk ^ blk) | {prev_s, s}
        if s != prev_s:
            km += h(prev_s, s)
        blk = new_blk
        for u in changed: update(u)
        compute()
        best, arg = INF, None
        for v in env.nb[s]:
            if v in env.static or v in blk: continue
            c = 1 + g.get(v, INF)
            if c < best: best, arg = c, v
        if arg is None or best == INF:
            if s in traj.at(t + 1): return None
            arg = s
        prev_s, s, t = s, arg, t + 1
    return t if s == goal else None

def one(job):
    sid, seed = job
    ants, grid, ns, ng, iters, moving, nw = A.SCENARIOS_B[sid]
    rng_env = random.Random(seed)
    env = B.Env(grid, ns, ng, moving, rng_env)
    pairs = [(env.starts[k % ns], env.goals[(k // ns) % ng]) for k in range(B.N_TEST)]
    tests = [(s, g, A.TrajB(env, rng_env.random(), s, g, nw)) for s, g in pairs]
    rows = []
    for name, fn in [("A* (replan)", A.astar_rollout_B), ("D* Lite (replan)", dstar_lite_rollout)]:
        res, ts = B.timed(lambda s, g, tr: fn(env, tr, s, g), tests)
        r = B.summarize(res, 0.0, ts)
        rows.append({"scenario": sid, "seed": seed, "method": name, "success_%": r["success_%"],
                     "steps": r["steps"], "infer_ms": r["infer_ms"], "_res": res})
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", type=int, default=30); ap.add_argument("--out", default="results_dstar")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = []
    for sid in A.SCENARIOS_B:
        for seed in range(a.runs): rows += one((sid, seed))
    agree = []
    for i in range(0, len(rows), 2):
        x, y = rows[i]["_res"], rows[i + 1]["_res"]
        both = [(p, q) for p, q in zip(x, y) if p is not None and q is not None]
        agree.append((rows[i]["scenario"], sum(p == q for p, q in both), len(both), sum((p is None) != (q is None) for p, q in zip(x, y))))
    for r in rows: r.pop("_res")
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "dstar_raw.csv"), index=False)
    s = df.groupby(["scenario", "method"])[["success_%", "steps", "infer_ms"]].agg(["mean", "std"]).round(2)
    s.to_csv(os.path.join(a.out, "dstar_summary.csv")); print(s.to_string())
    ag = pd.DataFrame(agree, columns=["scenario", "same_length", "both_ok", "success_differs"]).groupby("scenario").sum()
    print(ag.to_string())
    from scipy.stats import wilcoxon
    st = []
    for sid, d in df.groupby("scenario"):
        p = d.pivot(index="seed", columns="method", values="success_%")
        x, y = p["D* Lite (replan)"], p["A* (replan)"]
        try: pv = 1.0 if (x == y).all() else wilcoxon(x, y).pvalue
        except ValueError: pv = float("nan")
        t = d.pivot(index="seed", columns="method", values="infer_ms")
        st.append({"scenario": sid, "succ_dstar": x.mean(), "succ_astar": y.mean(), "p_success": pv,
                   "ms_dstar": t["D* Lite (replan)"].mean(), "ms_astar": t["A* (replan)"].mean()})
    st = pd.DataFrame(st).round(4); st.to_csv(os.path.join(a.out, "dstar_wilcoxon.csv"), index=False); print(st.to_string(index=False))
