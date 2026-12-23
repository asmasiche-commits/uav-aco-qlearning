"""
Article 1 : planification de trajectoire UAV en environnement dynamique (grille 20x20),
plusieurs départs et plusieurs buts. Méthodes comparées :
  - A* à replanification (RÉFÉRENCE : connaît la carte statique, ne l'apprend pas)
  - ACO pur
  - Q-Learning pur
  - ACO + RL (méthode proposée)

Protocole identique pour chaque méthode et chaque graine :
  - même carte statique, mêmes départs/buts, mêmes scénarios de test (jamais vus à l'entraînement) ;
  - obstacles mobiles = marches aléatoires, régénérées à chaque épisode d'entraînement ;
  - budget : ants x iters essais PAR BUT (ACO pur = fourmis ; Q-Learning et hybride = épisodes RL) ;
    l'hybride ajoute en amont une courte phase ACO (1/3 des itérations), son surcoût est dans time_s.

Sorties (dossier --out) :
  results_raw.csv          une ligne par (scénario, graine, méthode)
  results_summary.csv      moyenne et écart-type
  table_<scénario>.tex     tableaux prêts pour LaTeX (si possible)
  stats_wilcoxon.csv       tests de Wilcoxon appariés sur les graines
  convergence_raw.csv      succès (%) en fonction du nombre d'épisodes
  convergence_S<k>.png     courbes de convergence Q-Learning vs ACO+RL
  success_by_scenario.png  succès moyen par scénario et par méthode

Usage :
  python aco_rl_uav_final.py --runs 30 --workers 4
  python aco_rl_uav_final.py --runs 3 --scenarios 1 8      (test rapide)
"""
import argparse
import heapq
import os
import random
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

# ===============================
# SCÉNARIOS : nom -> (ants, grid, starts, goals, iters, moving_per_20)
# S1-S7 : scénarios de TEST.docx en 20x20 ; S8 : 3 départs + 3 buts (nouveau)
# S9 : S8 avec budget réduit (20 itérations) ; S10 : S8 avec deux fois plus d'obstacles mobiles
# ===============================
SCENARIOS = {
    1: (30, 20, 1, 1, 60, 6),
    2: (30, 20, 3, 1, 60, 6),
    3: (30, 20, 10, 1, 60, 6),
    4: (60, 20, 1, 1, 60, 6),
    5: (60, 20, 3, 1, 60, 6),
    6: (30, 20, 1, 3, 60, 6),
    7: (100, 20, 3, 1, 60, 6),
    8: (30, 20, 3, 3, 60, 6),
    9: (30, 20, 3, 3, 20, 6),
    10: (30, 20, 3, 3, 60, 12),
}

STATIC_RATIO = 0.15        # obstacles statiques (à ajuster si ton mémoire en fixe un autre)
N_TEST = 20                # scénarios de test par graine
N_PROBE = 10               # scénarios de sonde pour la courbe de convergence
CHECK_EVERY = 100          # fréquence de la courbe de convergence (épisodes)

RHO, ALPHA, BETA = 0.4, 1, 2                 # ACO
ALPHA_Q, GAMMA, EPSILON = 0.3, 0.9, 0.1      # Q-Learning
PRIOR = 1.0                # amplitude de l'a priori phéromone sur les Q-values initiales
FEEDBACK_EVERY = 100       # rétroaction RL -> phéromones
ACO_SHARE_HYBRID = 3       # l'hybride consacre 1/3 des itérations à la phase ACO

METHODS = ["A* (reference)", "ACO", "Q-Learning", "ACO + RL (proposed)"]


# ===============================
# ENVIRONNEMENT
# ===============================
class Env:
    def __init__(self, grid, n_starts, n_goals, moving_per_20, rng):
        n = self.n = grid
        self.cells = [(i, j) for i in range(n) for j in range(n)]
        self.nb = {(x, y): [(x + dx, y + dy) for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                            if 0 <= x + dx < n and 0 <= y + dy < n] for (x, y) in self.cells}
        self.max_steps = 5 * n
        self.n_moving = max(2, round(moving_per_20 * n / 20))
        near_start = [c for c in self.cells if sum(c) <= n // 2 and c != (0, 0)]
        near_goal = [c for c in self.cells if sum(c) >= 3 * n // 2 and c != (n - 1, n - 1)]
        self.starts = [(0, 0)] + rng.sample(near_start, n_starts - 1)
        self.goals = [(n - 1, n - 1)] + rng.sample(near_goal, n_goals - 1)
        self.protected = set(self.starts) | set(self.goals)
        pool = [c for c in self.cells if c not in self.protected]
        while True:
            self.static = set(rng.sample(pool, int(n * n * STATIC_RATIO)))
            if self._connected():
                break
        self.obs_cells = [c for c in pool if c not in self.static and sum(c) >= 4]

    def _connected(self):
        for s in self.starts:
            seen, stack = {s}, [s]
            while stack:
                c = stack.pop()
                for m in self.nb[c]:
                    if m not in self.static and m not in seen:
                        seen.add(m)
                        stack.append(m)
            if not all(g in seen for g in self.goals):
                return False
        return True


class Traj:
    """Obstacles mobiles (marches aléatoires), générés paresseusement : occ[t] = cases occupées."""

    def __init__(self, env, seed):
        self.env, self.rng = env, random.Random(seed)
        self.pos = self.rng.sample(env.obs_cells, env.n_moving)
        self.occ = [set(self.pos)]

    def at(self, t):
        e = self.env
        while len(self.occ) <= t:
            new = []
            for p in self.pos:
                opts = [m for m in e.nb[p] if m not in e.static and m not in e.protected] + [p]
                new.append(self.rng.choice(opts))
            self.pos = new
            self.occ.append(set(new))
        return self.occ[t]


# ===============================
# A* À REPLANIFICATION (référence)
# ===============================
def astar_first_step(env, s, goal, occ):
    openh = [(abs(s[0] - goal[0]) + abs(s[1] - goal[1]), 0, s)]
    g = {s: 0}
    parent = {}
    while openh:
        _, gc, cur = heapq.heappop(openh)
        if cur == goal:
            while parent[cur] != s:
                cur = parent[cur]
            return cur
        if gc > g[cur]:
            continue
        for m in env.nb[cur]:
            if m in env.static or m in occ:
                continue
            ng = gc + 1
            if ng < g.get(m, 1 << 30):
                g[m] = ng
                parent[m] = cur
                heapq.heappush(openh, (ng + abs(m[0] - goal[0]) + abs(m[1] - goal[1]), ng, m))
    return None


def astar_rollout(env, traj, start, goal):
    s, t = start, 0
    while s != goal and t < env.max_steps:
        occ = traj.at(t + 1)
        nxt = astar_first_step(env, s, goal, occ)
        if nxt is None:
            if s in occ:
                return None
            nxt = s                                   # attendre
        s, t = nxt, t + 1
    return t if s == goal else None


# ===============================
# ACO (carte statique, un champ de phéromones par but)
# ===============================
def loop_erase(path):
    out, idx = [], {}
    for c in path:
        if c in idx:
            k = idx[c]
            for d in out[k + 1:]:
                idx.pop(d, None)
            out = out[:k + 1]
        else:
            idx[c] = len(out)
            out.append(c)
    return out


def run_aco_goal(env, rng, goal, iters, ants, tau=None):
    tau = tau or {c: 1.0 for c in env.cells}
    best = {}
    for _ in range(iters):
        paths = []
        for k in range(ants):
            start = env.starts[k % len(env.starts)]
            path, visited, cur = [start], {start}, start
            while cur != goal and len(path) < env.max_steps:
                cand = [m for m in env.nb[cur] if m not in env.static and m not in visited]
                if not cand:                              # cul-de-sac : retour en arrière autorisé
                    cand = [m for m in env.nb[cur] if m not in env.static]
                if not cand:                              # case entièrement enfermée
                    break
                w = [(tau[m] ** ALPHA) *
                     ((1.0 / (abs(m[0] - goal[0]) + abs(m[1] - goal[1]) + 1)) ** BETA)
                     for m in cand]
                cur = rng.choices(cand, weights=w)[0]
                path.append(cur)
                visited.add(cur)
            if cur == goal:
                path = loop_erase(path)
                paths.append(path)
                if start not in best or len(path) < len(best[start]):
                    best[start] = path
        for c in tau:
            tau[c] = max(tau[c] * (1 - RHO), 1e-3)
        for p in paths:
            for c in p:
                tau[c] += 1.0 / len(p)
    return best, tau


def follow_path(path, traj):
    """ACO pur : suit le chemin statique ; attend si la case suivante est occupée (max 3 attentes)."""
    if path is None:
        return None
    pos, i, t, waits = path[0], 0, 0, 0
    while pos != path[-1]:
        if t >= len(path) * 3:
            return None
        nxt = path[i + 1]
        occ = traj.at(t + 1)
        if nxt not in occ:
            pos, i, waits = nxt, i + 1, 0
        elif pos not in occ and waits < 3:
            waits += 1
        else:
            return None
        t += 1
    return t


# ===============================
# Q-LEARNING (clé = (but, case, action))
# ===============================
def qget(Q, g, s, a, tau_hat):
    v = Q.get((g, s, a))
    if v is not None:
        return v
    if not tau_hat:
        return 0.0                                  # Q-Learning pur : initialisation optimiste
    # Hybride : initialisation optimiste guidée par les phéromones (valeur <= 0)
    return PRIOR * (tau_hat[g][a] - 1.0) if a != s else -PRIOR


def pick(Q, tau_hat, g, s, acts, eps, rng):
    if rng.random() < eps:
        return rng.choice(acts)
    best, arg = -1e18, []
    for a in acts:
        v = qget(Q, g, s, a, tau_hat)
        if v > best + 1e-12:
            best, arg = v, [a]
        elif abs(v - best) <= 1e-12:
            arg.append(a)
    return rng.choice(arg)


def episode(env, Q, tau_hat, traj, start, goal, eps, learn, rng):
    s, t, path = start, 0, [start]
    while s != goal and t < env.max_steps:
        occ = traj.at(t + 1)
        acts = [m for m in env.nb[s] if m not in env.static and m not in occ]
        if s not in occ:
            acts.append(s)
        if not acts:
            return None, path
        a = pick(Q, tau_hat, goal, s, acts, eps, rng)
        if learn:
            r = 100.0 if a == goal else -1.0
            if a == goal:
                m = 0.0
            else:
                m = max(qget(Q, goal, a, n, tau_hat) for n in env.nb[a] + [a] if n not in env.static)
            old = qget(Q, goal, s, a, tau_hat)
            Q[(goal, s, a)] = old + ALPHA_Q * (r + GAMMA * m - old)
        s, t = a, t + 1
        path.append(s)
    return (t if s == goal else None), path


def normalize(tau):
    m = max(tau.values())
    return {c: v / m for c, v in tau.items()}


def run_qlearning(env, rng, n_episodes, taus=None, probe=None):
    """taus=None -> Q-Learning pur ; sinon hybride (a priori phéromone + rétroaction)."""
    Q, curve = {}, []
    tau_hat = {g: normalize(t) for g, t in taus.items()} if taus else None
    for ep in range(n_episodes):
        traj = Traj(env, rng.random())
        episode(env, Q, tau_hat, traj, rng.choice(env.starts), rng.choice(env.goals),
                EPSILON, True, rng)
        if taus and (ep + 1) % FEEDBACK_EVERY == 0:
            for g in env.goals:
                steps, path = episode(env, Q, tau_hat, Traj(env, rng.random()),
                                      rng.choice(env.starts), g, 0.0, False, rng)
                for c in taus[g]:
                    taus[g][c] = max(taus[g][c] * (1 - RHO), 1e-3)
                if steps is not None:
                    for c in path:
                        taus[g][c] += 1.0 / len(path)
                tau_hat[g] = normalize(taus[g])
        if probe and (ep + 1) % CHECK_EVERY == 0:
            curve.append((ep + 1, probe(Q, tau_hat)))
    return Q, tau_hat, curve


# ===============================
# UNE EXÉCUTION (scénario, graine)
# ===============================
def summarize(steps_list, train_time, infer_s):
    ok = [s for s in steps_list if s is not None]
    return {"success_%": 100.0 * len(ok) / len(steps_list),
            "steps": float(np.mean(ok)) if ok else np.nan,
            "time_s": train_time,
            "infer_ms": 1000.0 * infer_s / len(steps_list)}


def timed(fn, tests):
    t0 = time.time()
    res = [fn(s, g, tr) for s, g, tr in tests]
    return res, time.time() - t0


def one_run(job):
    sid, seed = job
    ants, grid, n_starts, n_goals, iters, moving = SCENARIOS[sid]
    rng_env = random.Random(seed)
    env = Env(grid, n_starts, n_goals, moving, rng_env)

    def pairs(n):
        return [(env.starts[k % n_starts], env.goals[(k // n_starts) % n_goals]) for k in range(n)]

    tests = [(s, g, Traj(env, rng_env.random())) for s, g in pairs(N_TEST)]
    probes = [(s, g, Traj(env, rng_env.random())) for s, g in pairs(N_PROBE)]
    budget = ants * iters * n_goals                 # budget PAR BUT (comme l'angle B)
    out, curves = {}, {}

    def make_probe(tag):
        prng = random.Random(seed * 10 + tag)

        def f(Q, th):
            ok = [episode(env, Q, th, tr, s, g, 0.0, False, prng)[0] for s, g, tr in probes]
            return 100.0 * sum(x is not None for x in ok) / len(ok)
        return f

    # --- A* (référence) : pas d'entraînement
    res, ts = timed(lambda s, g, tr: astar_rollout(env, tr, s, g), tests)
    out["A* (reference)"] = summarize(res, 0.0, ts)

    # --- ACO pur : budget réparti entre les buts
    rng = random.Random(seed * 10 + 1)
    t0 = time.time()
    n_it = iters                                    # itérations ACO par but
    plans = {g: run_aco_goal(env, rng, g, n_it, ants)[0] for g in env.goals}
    tt = time.time() - t0
    res, ts = timed(lambda s, g, tr: follow_path(plans[g].get(s), tr), tests)
    out["ACO"] = summarize(res, tt, ts)

    # --- Q-Learning pur
    rng = random.Random(seed * 10 + 2)
    t0 = time.time()
    Q, _, curve = run_qlearning(env, rng, budget, probe=make_probe(5))
    tt = time.time() - t0
    res, ts = timed(lambda s, g, tr: episode(env, Q, None, tr, s, g, 0.0, False, rng)[0], tests)
    out["Q-Learning"] = summarize(res, tt, ts)
    curves["Q-Learning"] = curve

    # --- Hybride : phase 1 ACO courte (1/3 des itérations), phase 2 Q-Learning guidé + rétroaction
    rng = random.Random(seed * 10 + 3)
    t0 = time.time()
    it_h = max(1, iters // ACO_SHARE_HYBRID)
    taus = {g: run_aco_goal(env, rng, g, it_h, ants)[1] for g in env.goals}
    Q, tau_hat, curve = run_qlearning(env, rng, budget, taus=taus, probe=make_probe(6))
    tt = time.time() - t0
    res, ts = timed(lambda s, g, tr: episode(env, Q, tau_hat, tr, s, g, 0.0, False, rng)[0], tests)
    out["ACO + RL (proposed)"] = summarize(res, tt, ts)
    curves["ACO + RL (proposed)"] = curve
    return sid, seed, out, curves


# ===============================
# ANALYSE
# ===============================
def wilcoxon_table(df):
    from scipy.stats import wilcoxon
    rows = []
    for sid, d in df.groupby("scenario"):
        for metric in ["success_%", "steps"]:
            piv = d.pivot(index="seed", columns="method", values=metric)
            prop = "ACO + RL (proposed)"
            for other in [m for m in METHODS if m != prop]:
                x, y = piv[prop], piv[other]
                ok = x.notna() & y.notna()
                if ok.sum() < 5 or np.allclose(x[ok], y[ok]):
                    p = 1.0 if ok.sum() >= 5 else np.nan
                else:
                    try:
                        p = wilcoxon(x[ok], y[ok]).pvalue
                    except ValueError:
                        p = np.nan
                rows.append({"scenario": sid, "metric": metric, "proposed_vs": other,
                             "n_pairs": int(ok.sum()),
                             "mean_proposed": x[ok].mean(), "mean_other": y[ok].mean(),
                             "p_value": p, "significant_0.05": bool(p < 0.05) if p == p else False})
    return pd.DataFrame(rows)


def make_outputs(df, curves_df, out_dir, n_runs):
    summary = df.groupby(["scenario", "method"])[["success_%", "steps", "time_s", "infer_ms"]].agg(["mean", "std"])
    summary = summary.reindex(METHODS, level="method")
    summary.round(3).to_csv(os.path.join(out_dir, "results_summary.csv"))

    # tableaux "moyenne ± écart-type"
    for sid, d in df.groupby("scenario"):
        ants, grid, ns, ng, iters, mv = SCENARIOS[sid]
        tab = pd.DataFrame({
            m: {
                "Success (%)": f"{x['success_%'].mean():.1f} ± {x['success_%'].std():.1f}",
                "Steps": f"{x['steps'].mean():.1f} ± {x['steps'].std():.1f}",
                "Training time (s)": f"{x['time_s'].mean():.2f} ± {x['time_s'].std():.2f}",
            } for m, x in d.groupby("method")})[METHODS].T
        tab.to_csv(os.path.join(out_dir, f"table_S{sid}.csv"))
        try:
            with open(os.path.join(out_dir, f"table_S{sid}.tex"), "w") as f:
                f.write(tab.to_latex(caption=f"S{sid}: {ants} ants, {grid}x{grid}, {ns} start(s), "
                                              f"{ng} goal(s), {iters} iterations, {n_runs} runs",
                                     label=f"tab:S{sid}"))
        except Exception:
            pass

    try:
        wilcoxon_table(df).round(4).to_csv(os.path.join(out_dir, "stats_wilcoxon.csv"), index=False)
    except Exception as e:
        print("Wilcoxon non calculé :", e)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for sid, d in curves_df.groupby("scenario"):
            fig, ax = plt.subplots(figsize=(5, 3.4))
            for method, x in d.groupby("method"):
                g = x.groupby("episodes")["success_%"].agg(["mean", "std"]).fillna(0)
                ax.plot(g.index, g["mean"], label=method)
                ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2)
            ax.set_xlabel("Training episodes")
            ax.set_ylabel("Success rate (%)")
            ax.set_ylim(-2, 102)
            ax.set_title(f"Convergence - S{sid}")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"convergence_S{sid}.png"), dpi=200)
            plt.close(fig)

        m = df.groupby(["scenario", "method"])["success_%"].mean().unstack()[METHODS]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        m.plot(kind="bar", ax=ax)
        ax.set_ylabel("Success rate (%)")
        ax.set_xlabel("Scenario")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "success_by_scenario.png"), dpi=200)
        plt.close(fig)
    except Exception as e:
        print("Figures non générées :", e)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--scenarios", type=int, nargs="*", default=list(SCENARIOS))
    ap.add_argument("--out", default="results_article1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    jobs = [(sid, seed) for sid in a.scenarios for seed in range(a.runs)]
    rows, crows = [], []
    done = 0
    with Pool(a.workers) as pool:
        for sid, seed, out, curves in pool.imap_unordered(one_run, jobs):
            for method, r in out.items():
                rows.append({"scenario": sid, "seed": seed, "method": method, **r})
            for method, curve in curves.items():
                for ep, succ in curve:
                    crows.append({"scenario": sid, "seed": seed, "method": method,
                                  "episodes": ep, "success_%": succ})
            done += 1
            print(f"[{done}/{len(jobs)}] scénario S{sid}, graine {seed} terminés", flush=True)

    df, cdf = pd.DataFrame(rows), pd.DataFrame(crows)
    df.to_csv(os.path.join(a.out, "results_raw.csv"), index=False)
    cdf.to_csv(os.path.join(a.out, "convergence_raw.csv"), index=False)
    summary = make_outputs(df, cdf, a.out, a.runs)
    print(f"\n=== Résumé ({a.runs} graines) ===")
    print(summary.round(2).to_string())
    print(f"\nFichiers enregistrés dans : {a.out}/")


if __name__ == "__main__":
    main()
