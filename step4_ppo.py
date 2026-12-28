ENV_NAME = "InvertedPendulum-v5"
ROLLOUT_STEPS = 2048
GAMMA = 0.99
GAE_LAMBDA = 0.95

TOTAL_UPDATES = 40
PPO_EPOCHS = 10
MINI_BATCH_SIZE = 64
CLIP_EPS = 0.2
LR = 3e-4

import gymnasium as gym 
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np

class Actor_Critic(nn.Module):
    def __init__(self,obs_dim,action_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,action_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self,x):
        mean = self.actor(x)
        std = torch.exp(self.log_std)
        value = self.critic(x)
        return mean,std,value


env = gym.make(ENV_NAME)
action_dim = env.action_space.shape[0]
obs_dim = env.observation_space.shape[0]

model = Actor_Critic(obs_dim=obs_dim,action_dim=action_dim)
optimizer = torch.optim.Adam(model.parameters(),lr = LR)
obs,info = env.reset(seed=42)

current_ep_reward = 0.0

for update in range(TOTAL_UPDATES):
    obs_list = []
    actions_list = []
    log_probs_list = []
    rewards_list = []
    dones_list = []
    values_list = []
    completed_rewards = []
    episodes_finished = 0

    for step in range(ROLLOUT_STEPS):
        with torch.no_grad():
            obs_list.append(obs)

            mean,std,val = model(torch.tensor(obs,dtype=torch.float32))
            dist = Normal(mean,std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)

            next_obs,reward,terminated,truncated,info = env.step(np.clip(action.numpy(),env.action_space.low,env.action_space.high))

            done = terminated or truncated
            current_ep_reward += reward

            if truncated and not terminated:
                _,_,term_val = model(torch.tensor(next_obs,dtype=torch.float32))
                reward = reward + GAMMA*term_val.item()

            actions_list.append(action)
            log_probs_list.append(log_prob)
            rewards_list.append(reward)
            dones_list.append(float(done))
            values_list.append(val.item())

            obs = next_obs

            if done:
                completed_rewards.append(current_ep_reward)
                current_ep_reward = 0
                episodes_finished = episodes_finished + 1
                obs,info = env.reset()

    # Estimate value of the state right after step 2048 (needed if step 2048 didn't end an episode)
    with torch.no_grad():
        _, _, last_val = model(torch.tensor(obs, dtype=torch.float32))
        last_value = last_val.item()

    advantages = [0.0] * ROLLOUT_STEPS
    gae = 0.0

    for t in reversed(range(ROLLOUT_STEPS)):
        next_value = last_value if t == ROLLOUT_STEPS - 1 else values_list[t + 1]
        next_nonterminal = 1.0 - dones_list[t]  # 0.0 if episode ended here, 1.0 otherwise

        delta = rewards_list[t] + GAMMA * next_value * next_nonterminal - values_list[t]
        gae = delta + GAMMA * GAE_LAMBDA * next_nonterminal * gae
        advantages[t] = gae

    obs_t = torch.tensor(np.array(obs_list),dtype=torch.float32)
    actions_t = torch.stack(actions_list)
    log_probs_t = torch.stack(log_probs_list)
    values_t = torch.tensor(values_list,dtype=torch.float32)
    advantages_t = torch.tensor(advantages,dtype = torch.float32)
    returns_t = advantages_t + values_t

    advantages_t = (advantages_t - advantages_t.mean())/(advantages_t.std() + 1e-8)

    for epoch in range(PPO_EPOCHS):
        indices = torch.randperm(ROLLOUT_STEPS)
        for start in range(0,ROLLOUT_STEPS,MINI_BATCH_SIZE):
            mb_idx = indices[start:start+MINI_BATCH_SIZE]
            mb_obs = obs_t[mb_idx]
            mb_actions = actions_t[mb_idx]
            mb_old_log_probs = log_probs_t[mb_idx]
            mb_advantages = advantages_t[mb_idx]
            mb_returns = returns_t[mb_idx]

            mean,std,new_values = model(mb_obs)
            new_values = new_values.squeeze(-1)

            dist = Normal(mean,std)
            new_log_probs = dist.log_prob(mb_actions).sum(dim=-1)

            ratio = torch.exp(new_log_probs - mb_old_log_probs)
            surr1 = ratio* mb_advantages
            surr2 = torch.clamp(ratio,1.0-CLIP_EPS,1.0+CLIP_EPS)*mb_advantages
            actor_loss = -torch.min(surr1,surr2).mean()

            critic_loss = ((mb_returns - new_values)**2).mean()
            entropy = dist.entropy().sum(dim=-1).mean()

            loss = actor_loss + 0.5*critic_loss - 0.01*entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),0.5)
            optimizer.step()

        if len(completed_rewards) > 0:
            avg_ep_reward = sum(completed_rewards) / len(completed_rewards)
            print(f"Update {update + 1}/{TOTAL_UPDATES} | Avg Reward: {avg_ep_reward:.1f}")

env.close()
