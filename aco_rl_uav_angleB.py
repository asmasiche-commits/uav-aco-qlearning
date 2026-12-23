"""
ANGLE B : environnement dynamique avec obstacles qui APPARAISSENT en cours de trajet.

En plus des obstacles mobiles (marches aléatoires), des "murs" de 6 cases apparaissent à un
instant aléatoire (t = 2..8) en travers du couloir départ -> but et restent bloqués.
Le plan ACO calculé hors ligne sur la carte statique ne les connaît pas.

Méthodes :
  - A* a replanification (REFERENCE) : découvre les murs par capteur (rayon SENSE) et replanifie
  - ACO (plan fixe)      : suit le plan hors ligne, échoue si un mur le coupe
  - ACO (replanification): même plan, mais relance un ACO court depuis la case courante quand un mur
                           découvert coupe le chemin (baseline équitable)
  - Q-Learning pur       : entraîné avec murs aléatoires
  - ACO + RL (proposée)  : a priori phéromone + Q-Learning entraîné avec murs aléatoires

Budget : ants x iters essais PAR BUT pour ACO et pour l'entraînement RL (équitable entre buts).
Réutilise les fonctions de aco_rl_uav_final.py (mettre les deux fichiers dans le même dossier).

Usage :
  python aco_rl_uav_angleB.py --runs 30 --workers 4 --out results_angleB
  python aco_rl_uav_angleB.py --runs 3 --scenarios 1 --out test_B
"""
import argparse
import os
import random
import time
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd

import aco_rl_uav_final as B

# nom -> (ants, grid, starts, goals, iters, moving_per_20, n_walls)
SCENARIOS_B = {
    1: (30, 20, 1, 1, 60, 6, 2),
    2: (30, 20, 3, 1, 60, 6, 2),
    3: (30, 20, 3, 3, 60, 6, 2),
    4: (30, 20, 3, 3, 60, 6, 3),
}
METHODS_B = ["A* (reference)", "ACO", "ACO (replan)", "Q-Learning", "ACO + RL (proposed)"]

SENSE = 2                  # rayon de détection des murs (distance de Manhattan)
WALL_LEN = 6
T_EVENT = (2, 8)           # instant d'apparition des murs
REPLAN_ITERS, REPLAN_ANTS, MAX_REPLAN = 10, 30, 3


# ===============================
# ENVIRONNEMENT AVEC MURS
# ===============================
def reachable(env, s, g, extra):
    seen, stack = {s}, [s]
    while stack:
        c = stack.pop()
        if c == g:
            return True
        for m in env.nb[c]:
            if m not in env.static and m not in extra and m not in seen:
                seen.add(m)
                stack.append(m)
    return False


def make_event(env, rng, start, goal, n_walls):
    for _ in range(60):
        cells = set()
        for _w in range(n_walls):
            f = rng.uniform(0.25, 0.75)
            cx = int(round(start[0] + f * (goal[0] - start[0]))) + rng.randint(-2, 2)
            cy = int(round(start[1] + f * (goal[1] - start[1]))) + rng.randint(-2, 2)
            horiz = rng.random() < 0.5
            for k in range(-WALL_LEN // 2, WALL_LEN // 2):
                c = (cx, cy + k) if horiz else (cx + k, cy)
                if c in env.nb and c not in env.protected and c not in env.static:
                    cells.add(c)
        if cells and reachable(env, start, goal, cells):
            return rng.randint(*T_EVENT), cells
    return 10 ** 6, set()


class TrajB(B.Traj):
    """Obstacles mobiles + murs apparaissant à t_event."""

    def __init__(self, env, seed, start, goal, n_walls):
        super().__init__(env, seed)
        self.t_event, self.cells = make_event(env, self.rng, start, goal, n_walls)

    def walls(self, t):
        return self.cells if t >= self.t_event else frozenset()

    def moving(self, t):
        return B.Traj.at(self, t)

    def at(self, t):
        w = self.walls(t)
        return (B.Traj.at(self, t) | w) if w else B.Traj.at(self, t)


# ===============================
# BASELINES AVEC DÉCOUVERTE DES MURS
# ===============================
def sense(known, traj, s, t):
    for c in traj.walls(t + 1):
        if abs(c[0] - s[0]) + abs(c[1] - s[1]) <= SENSE:
            known.add(c)


def astar_rollout_B(env, traj, start, goal):
    s, t, known = start, 0, set()
    while s != goal and t < env.max_steps:
        sense(known, traj, s, t)
        nxt = B.astar_first_step(env, s, goal, known | traj.moving(t + 1))
        if nxt is None:
            if s in traj.at(t + 1):
                return None
            nxt = s
        s, t = nxt, t + 1
    return t if s == goal else None


def aco_replan_rollout(env, traj, plan, goal, rng):
    if plan is None:
        return None
    path, s, i, t, waits, known, nrep = plan, plan[0], 0, 0, 0, set(), 0
    while s != goal and t < env.max_steps:
        sense(known, traj, s, t)
        if any(c in known for c in path[i + 1:]):
            if nrep >= MAX_REPLAN:
                return None
            nrep += 1
            proxy = SimpleNamespace(cells=env.cells, nb=env.nb, static=env.static | known,
                                    starts=[s], max_steps=env.max_steps)
            best, _ = B.run_aco_goal(proxy, rng, goal, REPLAN_ITERS, REPLAN_ANTS)
            if s not in best:
                return None
            path, i = best[s], 0
        nxt = path[i + 1]
        occ = traj.at(t + 1)
        if nxt not in occ:
            s, i, waits = nxt, i + 1, 0
        elif s not in occ and waits < 3:
            waits += 1
        else:
            return None
        t += 1
    return t if s == goal else None


# ===============================
# Q-LEARNING AVEC MURS ALÉATOIRES À L'ENTRAÎNEMENT
# ===============================
def run_qlearning_B(env, rng, n_episodes, n_walls, taus=None, probe=None):
    Q, curve = {}, []
    tau_hat = {g: B.normalize(t) for g, t in taus.items()} if taus else None
    for ep in range(n_episodes):
        s0, g0 = rng.choice(env.starts), rng.choice(env.goals)
        B.episode(env, Q, tau_hat, TrajB(env, rng.random(), s0, g0, n_walls), s0, g0,
                  B.EPSILON, True, rng)
        if taus and (ep + 1) % B.FEEDBACK_EVERY == 0:
            for g in env.goals:
                s1 = rng.choice(env.starts)
                steps, path = B.episode(env, Q, tau_hat, TrajB(env, rng.random(), s1, g, n_walls),
                                        s1, g, 0.0, False, rng)
                for c in taus[g]:
                    taus[g][c] = max(taus[g][c] * (1 - B.RHO), 1e-3)
                if steps is not None:
                    for c in path:
                        taus[g][c] += 1.0 / len(path)
                tau_hat[g] = B.normalize(taus[g])
        if probe and (ep + 1) % B.CHECK_EVERY == 0:
            curve.append((ep + 1, probe(Q, tau_hat)))
    return Q, tau_hat, curve


# ===============================
# UNE EXÉCUTION
# ===============================
def one_run(job):
    sid, seed = job
    ants, grid, n_starts, n_goals, iters, moving, n_walls = SCENARIOS_B[sid]
    rng_env = random.Random(seed)
    env = B.Env(grid, n_starts, n_goals, moving, rng_env)

    def pairs(n):
        return [(env.starts[k % n_starts], env.goals[(k // n_starts) % n_goals]) for k in range(n)]

    tests = [(s, g, TrajB(env, rng_env.random(), s, g, n_walls)) for s, g in pairs(B.N_TEST)]
    probes = [(s, g, TrajB(env, rng_env.random(), s, g, n_walls)) for s, g in pairs(B.N_PROBE)]
    budget = ants * iters * n_goals                 # budget par but
    out, curves = {}, {}

    def make_probe(tag):
        prng = random.Random(seed * 10 + tag)

        def f(Q, th):
            ok = [B.episode(env, Q, th, tr, s, g, 0.0, False, prng)[0] for s, g, tr in probes]
            return 100.0 * sum(x is not None for x in ok) / len(ok)
        return f

    res, ts = B.timed(lambda s, g, tr: astar_rollout_B(env, tr, s, g), tests)
    out["A* (reference)"] = B.summarize(res, 0.0, ts)

    rng = random.Random(seed * 10 + 1)
    t0 = time.time()
    plans = {g: B.run_aco_goal(env, rng, g, iters, ants)[0] for g in env.goals}
    tt = time.time() - t0
    res, ts = B.timed(lambda s, g, tr: B.follow_path(plans[g].get(s), tr), tests)
    out["ACO"] = B.summarize(res, tt, ts)
    rrng = random.Random(seed * 10 + 4)
    res, ts = B.timed(lambda s, g, tr: aco_replan_rollout(env, tr, plans[g].get(s), g, rrng), tests)
    out["ACO (replan)"] = B.summarize(res, tt, ts)

    rng = random.Random(seed * 10 + 2)
    t0 = time.time()
    Q, _, curve = run_qlearning_B(env, rng, budget, n_walls, probe=make_probe(5))
    tt = time.time() - t0
    res, ts = B.timed(lambda s, g, tr: B.episode(env, Q, None, tr, s, g, 0.0, False, rng)[0], tests)
    out["Q-Learning"] = B.summarize(res, tt, ts)
    curves["Q-Learning"] = curve

    rng = random.Random(seed * 10 + 3)
    t0 = time.time()
    it_h = max(1, iters // B.ACO_SHARE_HYBRID)
    taus = {g: B.run_aco_goal(env, rng, g, it_h, ants)[1] for g in env.goals}
    Q, tau_hat, curve = run_qlearning_B(env, rng, budget, n_walls, taus=taus, probe=make_probe(6))
    tt = time.time() - t0
    res, ts = B.timed(lambda s, g, tr: B.episode(env, Q, tau_hat, tr, s, g, 0.0, False, rng)[0], tests)
    out["ACO + RL (proposed)"] = B.summarize(res, tt, ts)
    curves["ACO + RL (proposed)"] = curve
    return sid, seed, out, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--scenarios", type=int, nargs="*", default=list(SCENARIOS_B))
    ap.add_argument("--out", default="results_angleB")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    jobs = [(sid, seed) for sid in a.scenarios for seed in range(a.runs)]
    rows, crows, done = [], [], 0
    with Pool(a.workers) as pool:
        for sid, seed, out, curves in pool.imap_unordered(one_run, jobs):
            for method, r in out.items():
                rows.append({"scenario": sid, "seed": seed, "method": method, **r})
            for method, curve in curves.items():
                for ep, succ in curve:
                    crows.append({"scenario": sid, "seed": seed, "method": method,
                                  "episodes": ep, "success_%": succ})
            done += 1
            print(f"[{done}/{len(jobs)}] scénario B{sid}, graine {seed} terminés", flush=True)

    df, cdf = pd.DataFrame(rows), pd.DataFrame(crows)
    df.to_csv(os.path.join(a.out, "results_raw.csv"), index=False)
    cdf.to_csv(os.path.join(a.out, "convergence_raw.csv"), index=False)
    B.SCENARIOS = {k: v[:6] for k, v in SCENARIOS_B.items()}      # make_outputs lit B.SCENARIOS
    B.METHODS = METHODS_B
    summary = B.make_outputs(df, cdf, a.out, a.runs)
    print(f"\n=== Résumé angle B ({a.runs} graines) ===")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
