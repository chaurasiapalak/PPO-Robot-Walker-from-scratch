import torch
import torch.nn as nn
from torch.distributions import Normal
import gymnasium as gym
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

env = gym.make("InvertedPendulum-v5")
obs_dim = env.observation_space.shape[0]
act_dim = env.action_space.shape[0]

model = Actor_Critic(obs_dim,act_dim)
optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)

episode_rewards = []
best_avg = 0.0
count = 0
avg_reward = []

for episode in range(800):
    terminated = False
    truncated = False

    log_probs = []
    values = []
    rewards = []

    obs,info = env.reset()
    
    while not (terminated or truncated):
        obs_tensor = torch.tensor(obs,dtype=torch.float32)
        mean,std,value = model(obs_tensor)

        dist = Normal(mean,std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        obs,reward,terminated,truncated,info = env.step(np.clip(action.numpy(),-3.0,3.0))
        log_probs.append(log_prob)
        values.append(value.squeeze(-1))
        rewards.append(reward)

    if terminated:
        G = 0.0
    else:
        with torch.no_grad():
            _,_,next_val = model(torch.tensor(obs,dtype=torch.float32))
            G = next_val.item()

    returns = []
    for r in reversed(rewards):
        G = r + 0.99*G
        returns.insert(0,G)

    returns_t = torch.tensor(returns,dtype=torch.float32)
    log_probs_t = torch.stack(log_probs)
    values_t = torch.stack(values)

    advantages = returns_t - values_t.detach()
    actor_loss = -(log_probs_t * advantages).mean()
    critic_loss = ((returns_t - values_t)**2).mean()

    loss = actor_loss + 0.5*critic_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    episode_rewards.append(sum(rewards))
    if((episode+1)%50==0):
        current_avg = sum(episode_rewards[count:]) / 50
        avg_reward.append(current_avg)
        if current_avg > best_avg:
                best_avg = current_avg
                torch.save(model.state_dict(), "best_pendulum.pt")
        count = count + 50

env.close()

print("Dimension of Observations:",obs_dim)
print("Dimension of actions:",act_dim)
print("Total Episode reward",sum(rewards))
print(log_probs[0])
print(values[0])
print("50-episode averages:", avg_reward)