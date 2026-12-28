import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np

ENV_NAME = "Walker2d-v5"


class Actor_Critic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        mean = self.actor(x)
        std = torch.exp(self.log_std)
        value = self.critic(x)
        return mean, std, value


# 1. Use Walker2d's built-in tracking camera
eval_env = gym.make(
    ENV_NAME,
    render_mode="rgb_array",
    width=800,
    height=600,
    camera_name="track",
)

# 2. Wrap for video recording first, then observation normalization
eval_env = gym.wrappers.RecordVideo(
    eval_env,
    video_folder="videos",
    name_prefix="walker-tracked",
)
eval_env = gym.wrappers.NormalizeObservation(eval_env)

# 3. Load saved weights and frozen normalization stats
ckpt = torch.load("checkpoints/best_walker.pt", weights_only=False)
eval_env.obs_rms.mean = ckpt["obs_mean"]
eval_env.obs_rms.var = ckpt["obs_var"]
eval_env.update_running_mean = False

obs_dim = eval_env.observation_space.shape[0]
action_dim = eval_env.action_space.shape[0]
model = Actor_Critic(obs_dim=obs_dim, action_dim=action_dim)
model.load_state_dict(ckpt["model"])

# 4. Run one greedy episode
obs, info = eval_env.reset()
obs = np.clip(obs, -10.0, 10.0)
terminated = False
truncated = False
eval_reward = 0.0

with torch.no_grad():
    while not (terminated or truncated):
        mean, _, _ = model(torch.tensor(obs, dtype=torch.float32))
        action = np.clip(mean.numpy(), eval_env.action_space.low, eval_env.action_space.high)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        obs = np.clip(obs, -10.0, 10.0)
        eval_reward += reward

eval_env.close()
print(f"Evaluation Reward: {eval_reward:.1f}")