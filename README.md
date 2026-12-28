# PPO from Scratch on MuJoCo `Walker2d-v5` (+ Specification Gaming)

A from-scratch **PyTorch** implementation of **Proximal Policy Optimization (PPO)** progressing from basic policy gradients (`REINFORCE` and `Actor-Critic` on `InvertedPendulum-v5`) to continuous bipedal locomotion on **MuJoCo's `Walker2d-v5`**, followed by a controlled **reward-hacking (Goodhart's Law)** experiment.

Instead of relying on high-level RL libraries like Stable-Baselines3, the full pipeline—separate Actor/Critic networks, Gaussian action distributions, rollout buffer, GAE advantage estimation, clipped surrogate objective, and reward/observation normalization—is implemented directly in PyTorch.

---

## Results Overview

| Stage | Environment | Updates (Env Steps) | Key Outcome | Clip Duration |
| :--- | :--- | :--- | :--- | :--- |
| **Warmup** | `InvertedPendulum-v5` | Actor-Critic baseline | Pole balanced upright continuously | `~10.0 s` |
| **Early Collapse** | `Walker2d-v5` | Early/untrained run | Knees buckle immediately backward | `~1.1 s` |
| **PPO `v1`** | `Walker2d-v5` | `250` (`~512K` steps) | Peak update avg `~1,930`, eval `~1,100`; stiff two-legged pogo-stick hop | `~2.9 s` |
| **PPO `v2`** | `Walker2d-v5` | `600` (`~1.23M` steps) | 20-ep rolling avg peak `~3,600` (rollout spikes `~4,600`); sustained alternating stride | `~8.0 s` |
| **Step 5: Hacked Reward** | `Walker2d-v5` (custom wrapper) | `150` (`~307K` steps) | Proxy score pinned at `~4,000+`, yet only `~1.5–2.0 m` walked ("ankle-shuffling statue") | `~8.0 s` |

---

## Visual Progression

### 1. Warmup: `CartPole-v1` (REINFORCE)
Policy-gradient sanity check on discrete control before scaling up to a 6-joint continuous bipedal robot: the agent keeps the pole upright for the full `10 s` clip.

<!-- Drag and drop video_1.mp4 here on GitHub -->
https://github.com/user-attachments/assets/10aabc3d-44e9-4130-b13e-28b129e1b885

---

### 2. `Walker2d-v5` — PPO `v1` (`250` Updates, Observation Norm Only)
At `~512K` steps, PPO finds a classic local optimum: locking both legs together into a forward-leaning pogo-stick hop before pitching forward and falling around `2.9 s`.

<!-- Drag and drop video_5.mp4 here on GitHub -->

![PPO v1 Training Curve](plots/walker_ppo.png)

https://github.com/user-attachments/assets/70891ce4-afc2-4bae-83b6-dac2cd6e4fc8

---

### 3. `Walker2d-v5` — PPO `v2` (`600` Updates + Reward Norm + Rolling Checkpointing)
Adding running reward normalization (`NormalizeReward` with `RecordEpisodeStatistics` underneath for true score tracking), stretching training to `600` updates (`~1.23M` steps), raising Adam `eps` to `1e-5`, and saving checkpoints on a 20-episode rolling average broke the agent out of the synchronized hop into a full alternating bipedal stride lasting the entire `8.0 s` evaluation clip.

<!-- Drag and drop video_6.mp4 here on GitHub -->

![PPO v2 Training Curve](plots/walker_ppo_v2.png)

https://github.com/user-attachments/assets/74f8fcc4-8574-489a-8afe-22106e7515be

* **Note on variance:** The faded blue curve tracks individual rollout averages (spiking past `~4,500–4,600`), while the orange 20-episode rolling average peaks near `~3,600` around Update `340` and stabilizes around `~2,700–3,100` through Update `600`.

---

### 4. Step 5 — Specification Gaming (Goodhart's Law)
Keeping the exact same PPO engine intact, `step5_reward_hacking.py` wraps `Walker2d-v5` with `FlawedRewardWrapper` to test a seemingly reasonable proxy reward:

```python
proxy_reward = (2.5 * torso_height) + 1.0 + (0.05 * x_velocity)
```

Standing rigidly upright (`~1.2 m` tall) yields roughly `~4.0` points per tick (`~4,000` points across a `1,000`-step episode) with very little risk of falling. By Update `42`, PPO exploits the incentive structure: it locks both legs completely straight like a statue and shuffles only its ankles to skim the tiny `0.05 * x_velocity` bonus—hitting a cleaner, higher score curve (`~4,000+`) than `v2` while covering only `~1.5–2.0 m` over the entire episode.

<!-- Drag and drop video_4.mp4 here on GitHub -->

![Specification Gaming: Proxy Reward vs Distance Walked](plots/walker_reward_hacking.png)

https://github.com/user-attachments/assets/d16ab80c-0974-4c4d-a685-599c39f459ac

> **Key takeaway:** Optimizing a misspecified proxy produces an impressive training curve on paper while failing the true objective. Logging an unoptimized held-out metric (`distance_walked`) and watching actual rollouts caught the failure immediately.

---

## Environment & Architecture Details

### `Walker2d-v5` Environment
* **Observation space:** `17` continuous features (`8` positions `qpos` + `9` velocities `qvel`; torso `x`-position excluded)
* **Action space:** `6` continuous joint torques in `[-1.0, 1.0]` (thigh, leg, and foot hinges for both legs)
* **Default reward terms:** `forward_reward_weight=1`, `healthy_reward=1`, `ctrl_cost_weight=1e-3`, healthy torso height `(0.8, 2.0)`, healthy angle `(-1, 1)`

### Network Architecture (`Actor_Critic`)
* **Separate Actor & Critic MLPs:** `obs_dim → 64 → Tanh → 64 → Tanh → out_dim`
* **Continuous policy:** Actor outputs Gaussian `mean` for each joint; exploration spread uses a learnable, state-independent `log_std = nn.Parameter(torch.zeros(action_dim))` mapped via `torch.exp(log_std)`
* **Orthogonal initialization:** Hidden layers (`std=√2`), Actor output (`std=0.01` for gentle initial torques), Critic output (`std=1.0`)

### Wrapper Stack Order (`v2`)
1. **`RecordEpisodeStatistics`** (innermost) — records true unscaled episode scores in `info["episode"]["r"]`
2. **`NormalizeObservation`** — standardizes all 17 sensor readings via running mean/variance, clipped to `[-10.0, 10.0]` (saved and frozen during evaluation)
3. **`NormalizeReward`** (outermost, training only) — scales rewards by running discounted-return std without mean-shifting, clipped to `[-10.0, 10.0]`

### Hyperparameters (`train_walker.py` `v2`)
| Parameter | Value | Role |
| :--- | :--- | :--- |
| `ROLLOUT_STEPS` | `2048` | Fixed transition buffer per update |
| `TOTAL_UPDATES` | `600` (`v1`: `250`, Step 5: `150`) | Total PPO iterations |
| `GAMMA` / `GAE_LAMBDA` | `0.99` / `0.95` | Discount factor & GAE bias–variance knob |
| `PPO_EPOCHS` / `MINI_BATCH_SIZE` | `10` / `64` | Shuffled mini-batch passes per rollout |
| `CLIP_EPS` | `0.2` | PPO surrogate ratio clip band `[0.8, 1.2]` |
| `LR` | `3e-4` (linear decay to `0`) | Adam optimizer (`eps=1e-5`) |
| Max gradient norm | `0.5` | `clip_grad_norm_` safeguard |

---

## Repository Structure

```text
PPO-Robot-Walker-from-scratch/
├── step2_reinforce.py            # REINFORCE policy gradient baseline
├── step3_actor_critic.py         # Actor-Critic on InvertedPendulum-v5
├── step4_ppo.py                  # Early PPO exploration
├── train_walker.py               # Final PPO v2 training + tracked evaluation + plot
├── eval_walker.py                # Standalone camera-tracked evaluation script
├── step5_reward_hacking.py       # FlawedRewardWrapper specification gaming experiment
├── checkpoints/                  # Saved PyTorch weights + frozen obs_rms stats
│   ├── best_walker.pt
│   ├── best_walker_v2.pt
│   └── hacked_walker.pt
├── plots/
│   ├── walker_ppo.png
│   ├── walker_ppo_v2.png
│   └── walker_reward_hacking.png
└── videos/                       # Recorded MuJoCo evaluation clips (.mp4)
```

---

## Quickstart

Clone the repository, activate a virtual environment, and run any stage:

 ```powershell
git clone https://github.com/chaurasiapalak/PPO-Robot-Walker-from-scratch.git
cd PPO-Robot-Walker-from-scratch

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch gymnasium[mujoco] matplotlib numpy
```

**Run training and experiments:**


```powershell
# Train PPO v2 on Walker2d-v5 (~15-25 min on laptop CPU)
python -u train_walker.py

# Replay a saved checkpoint with tracking camera (no retraining)
python eval_walker.py

# Run the reward-hacking experiment (~3-6 min on laptop CPU)
python -u step5_reward_hacking.py
```

---

## Author

**Palak Chaurasia** — [GitHub](https://github.com/chaurasiapalak) · [LinkedIn](https://www.linkedin.com/in/palak-chaurasia-908108387)
