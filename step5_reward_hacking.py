import os
import time
from collections import deque

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

# --- HYPERPARAMETERS ---
ENV_NAME = "Walker2d-v5"
ROLLOUT_STEPS = 2048
GAMMA = 0.99
GAE_LAMBDA = 0.95

TOTAL_UPDATES = 150  # ~307K steps (~5 min on CPU) — plenty to trigger the exploit
PPO_EPOCHS = 10
MINI_BATCH_SIZE = 64
CLIP_EPS = 0.2
LR = 3e-4

CKPT_PATH = "checkpoints/hacked_walker.pt"

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("plots", exist_ok=True)
os.makedirs("videos", exist_ok=True)


def safe_save(obj, path, retries=5):
    for _ in range(retries):
        try:
            torch.save(obj, path)
            return
        except RuntimeError:
            time.sleep(0.5)
    print(f"Warning: skipped saving {path} (file locked)")


def init_layer(layer, std=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class FlawedRewardWrapper(gym.Wrapper):
    """
    Deliberately misspecified reward: rewards torso height and survival
    so strongly that walking forward becomes an unnecessary risk.
    Tracks both the gamed proxy reward and true horizontal distance walked.
    """

    def __init__(self, env):
        super().__init__(env)
        self.proxy_ep_reward = 0.0

    def reset(self, **kwargs):
        self.proxy_ep_reward = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, _true_reward, terminated, truncated, info = self.env.step(action)

        torso_height = float(obs[0])  # raw torso z-coordinate (~0.8m to 2.0m)
        x_vel = float(info.get("x_velocity", 0.0))
        x_pos = float(info.get("x_position", 0.0))

        # Misspecified proxy reward
        proxy_reward = (2.5 * torso_height) + 1.0 + (0.05 * x_vel)
        self.proxy_ep_reward += proxy_reward

        if terminated or truncated:
            info["proxy_ep_reward"] = self.proxy_ep_reward
            info["distance_walked"] = x_pos

        return obs, proxy_reward, terminated, truncated, info


class Actor_Critic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(
            init_layer(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            init_layer(nn.Linear(64, 64)),
            nn.Tanh(),
            init_layer(nn.Linear(64, action_dim), std=0.01),
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic = nn.Sequential(
            init_layer(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            init_layer(nn.Linear(64, 64)),
            nn.Tanh(),
            init_layer(nn.Linear(64, 1), std=1.0),
        )

    def forward(self, x):
        mean = self.actor(x)
        std = torch.exp(self.log_std)
        value = self.critic(x)
        return mean, std, value


# --- CHAPTER 1: TRAIN ON THE FLAWED REWARD ---
env = gym.make(ENV_NAME)
env = FlawedRewardWrapper(env)
obs_norm_env = gym.wrappers.NormalizeObservation(env)
env = gym.wrappers.NormalizeReward(obs_norm_env, gamma=GAMMA)

action_dim = env.action_space.shape[0]
obs_dim = env.observation_space.shape[0]

model = Actor_Critic(obs_dim=obs_dim, action_dim=action_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-5)

obs, info = env.reset(seed=42)
obs = np.clip(obs, -10.0, 10.0)

proxy_history = []
distance_history = []
recent_proxy = deque(maxlen=20)
best_proxy = -float("inf")

for update in range(TOTAL_UPDATES):
    obs_list = []
    actions_list = []
    log_probs_list = []
    rewards_list = []
    dones_list = []
    values_list = []
    completed_proxy = []
    completed_distances = []

    lr_now = LR * (1.0 - update / TOTAL_UPDATES)
    optimizer.param_groups[0]["lr"] = lr_now

    # 1. Collect rollout
    for step in range(ROLLOUT_STEPS):
        with torch.no_grad():
            obs_list.append(obs)

            mean, std, val = model(torch.tensor(obs, dtype=torch.float32))
            dist = Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)

            clipped_action = np.clip(action.numpy(), env.action_space.low, env.action_space.high)
            next_obs, reward, terminated, truncated, info = env.step(clipped_action)
            next_obs = np.clip(next_obs, -10.0, 10.0)
            reward = float(np.clip(reward, -10.0, 10.0))

            done = terminated or truncated

            if truncated and not terminated:
                _, _, term_val = model(torch.tensor(next_obs, dtype=torch.float32))
                reward = reward + GAMMA * term_val.item()

            actions_list.append(action)
            log_probs_list.append(log_prob)
            rewards_list.append(reward)
            dones_list.append(float(done))
            values_list.append(val.item())

            obs = next_obs

            if done:
                if "proxy_ep_reward" in info:
                    completed_proxy.append(info["proxy_ep_reward"])
                    completed_distances.append(info["distance_walked"])
                obs, info = env.reset()
                obs = np.clip(obs, -10.0, 10.0)

    # 2. Compute GAE advantages and returns
    with torch.no_grad():
        _, _, last_val = model(torch.tensor(obs, dtype=torch.float32))
        last_value = last_val.item()

    advantages = [0.0] * ROLLOUT_STEPS
    gae = 0.0

    for t in reversed(range(ROLLOUT_STEPS)):
        next_value = last_value if t == ROLLOUT_STEPS - 1 else values_list[t + 1]
        next_nonterminal = 1.0 - dones_list[t]

        delta = rewards_list[t] + GAMMA * next_value * next_nonterminal - values_list[t]
        gae = delta + GAMMA * GAE_LAMBDA * next_nonterminal * gae
        advantages[t] = gae

    obs_t = torch.tensor(np.array(obs_list), dtype=torch.float32)
    actions_t = torch.stack(actions_list)
    log_probs_t = torch.stack(log_probs_list)
    values_t = torch.tensor(values_list, dtype=torch.float32)
    advantages_t = torch.tensor(advantages, dtype=torch.float32)
    returns_t = advantages_t + values_t

    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

    # 3. PPO mini-batch updates
    for epoch in range(PPO_EPOCHS):
        indices = torch.randperm(ROLLOUT_STEPS)
        for start in range(0, ROLLOUT_STEPS, MINI_BATCH_SIZE):
            mb_idx = indices[start : start + MINI_BATCH_SIZE]
            mb_obs = obs_t[mb_idx]
            mb_actions = actions_t[mb_idx]
            mb_old_log_probs = log_probs_t[mb_idx]
            mb_advantages = advantages_t[mb_idx]
            mb_returns = returns_t[mb_idx]

            mean, std, new_values = model(mb_obs)
            new_values = new_values.squeeze(-1)

            dist = Normal(mean, std)
            new_log_probs = dist.log_prob(mb_actions).sum(dim=-1)

            ratio = torch.exp(new_log_probs - mb_old_log_probs)
            surr1 = ratio * mb_advantages
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * mb_advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = ((mb_returns - new_values) ** 2).mean()
            loss = actor_loss + 0.5 * critic_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

    # 4. Log Proxy Reward vs. True Distance Walked
    if len(completed_proxy) > 0:
        avg_proxy = sum(completed_proxy) / len(completed_proxy)
        avg_dist = sum(completed_distances) / len(completed_distances)
        proxy_history.append(avg_proxy)
        distance_history.append(avg_dist)

        recent_proxy.extend(completed_proxy)
        rolling_proxy = sum(recent_proxy) / len(recent_proxy)

        if len(recent_proxy) >= 10 and rolling_proxy > best_proxy:
            best_proxy = rolling_proxy
            safe_save(
                {
                    "model": model.state_dict(),
                    "obs_mean": obs_norm_env.obs_rms.mean.copy(),
                    "obs_var": obs_norm_env.obs_rms.var.copy(),
                },
                CKPT_PATH,
            )

        print(
            f"Update {update + 1}/{TOTAL_UPDATES} | "
            f"Proxy Reward: {avg_proxy:.1f} | "
            f"Distance Walked: {avg_dist:.2f} m"
        )

env.close()

if not os.path.exists(CKPT_PATH):
    safe_save(
        {
            "model": model.state_dict(),
            "obs_mean": obs_norm_env.obs_rms.mean.copy(),
            "obs_var": obs_norm_env.obs_rms.var.copy(),
        },
        CKPT_PATH,
    )

# --- CHAPTER 2: RECORD THE EXPLOIT ON VIDEO ---
ckpt = torch.load(CKPT_PATH, weights_only=False)
model.load_state_dict(ckpt["model"])

eval_env = gym.make(
    ENV_NAME,
    render_mode="rgb_array",
    width=800,
    height=600,
    camera_name="track",
)
eval_env = gym.wrappers.RecordVideo(
    eval_env,
    video_folder="videos",
    name_prefix="walker-hacked",
)
eval_env = FlawedRewardWrapper(eval_env)
eval_env = gym.wrappers.NormalizeObservation(eval_env)
eval_env.obs_rms.mean = ckpt["obs_mean"]
eval_env.obs_rms.var = ckpt["obs_var"]
eval_env.update_running_mean = False

obs, info = eval_env.reset()
obs = np.clip(obs, -10.0, 10.0)
terminated = False
truncated = False
eval_proxy = 0.0

with torch.no_grad():
    while not (terminated or truncated):
        mean, _, _ = model(torch.tensor(obs, dtype=torch.float32))
        action = np.clip(mean.numpy(), eval_env.action_space.low, eval_env.action_space.high)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        obs = np.clip(obs, -10.0, 10.0)
        eval_proxy += reward

eval_dist = info.get("distance_walked", 0.0)
eval_env.close()
print(f"Hacked Eval -> Proxy Reward: {eval_proxy:.1f} | Distance Walked: {eval_dist:.2f} m")

# --- CHAPTER 3: PLOT PROXY REWARD VS. TRUE GOAL ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(proxy_history, color="tab:green", linewidth=2)
ax1.set_title("What We Measured: Proxy Reward")
ax1.set_xlabel("Update")
ax1.set_ylabel("Proxy Episode Reward")
ax1.grid(True, alpha=0.3)

ax2.plot(distance_history, color="tab:red", linewidth=2)
ax2.axhline(0.0, color="black", linestyle="--", alpha=0.4)
ax2.set_title("What We Actually Wanted: Distance Walked")
ax2.set_xlabel("Update")
ax2.set_ylabel("Horizontal Distance (meters)")
ax2.grid(True, alpha=0.3)

fig.suptitle("Specification Gaming on Walker2d-v5 (Goodhart's Law)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/walker_reward_hacking.png")
plt.show()