# UAV path planning: ACO prior for Q-learning

Code and raw results for the article on humanitarian UAV path planning in
dynamic post-disaster environments (hybrid ant colony optimisation and
Q-learning, compared with A* and D* Lite replanning).

## Authors
Asma Siche and Mohamed-Rida Abdessemed, University of Batna 2, Algeria.

## Environment
Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, matplotlib.
Experiments were run on Google Colab (AMD EPYC 7B12 CPU, 2 cores).
Install with: `pip install -r requirements.txt`

## Scripts
- `aco_rl_uav_final.py`: main experiments (ACO, Q-learning, hybrid, A*).
- `aco_rl_uav_angleB.py`: study B (walls appearing during flight).
- `aco_rl_uav_ablation.py`: ablation of the hybrid.
- `aco_rl_uav_kappa_newmaps.py`: sweep of the prior weight kappa on 30 new maps.
- `aco_rl_uav_dstar.py`: D* Lite baseline.
- `aco_rl_uav_trajectories.py`: example trajectories.

Run any script with `python3 <script>.py --help` to list its options.

## Commands used for the newer analyses
```
python3 aco_rl_uav_dstar.py --runs 30 --out results_dstar
python3 aco_rl_uav_trajectories.py --scenario 2 --seed 0 --out results_traj
python3 aco_rl_uav_kappa_newmaps.py --runs 30 --workers 2 --out results_kappa_new
```

## Results
Raw results (one line per scenario, seed and method) and Wilcoxon tests are the
CSV files at the root of this repository (`*_raw.csv`, `*_summary.csv`,
`*_wilcoxon.csv`).

## License
MIT
