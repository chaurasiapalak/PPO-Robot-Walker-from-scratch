import gymnasium as gym 
import torch
import torch.nn as nn
from torch.distributions import Categorical
from pytorch_warmup import PolicyNet
import matplotlib.pyplot as plt

#--Training--

env = gym.make("CartPole-v1")

policy = PolicyNet()

episode_rewards=[]
avg_reward=[]

optimizer = torch.optim.Adam(policy.parameters(),lr=1e-2)

count = 0
best_avg = 0.0

for episode in range(500):
    obs,info = env.reset()

    log_probs = []
    rewards = []
    terminated = False
    truncated = False
    returns=[]
    G = 0.0

    while not (terminated or truncated):
        obs_tensor = torch.tensor(obs,dtype=torch.float32)
        logits = policy(obs_tensor)

        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        obs,reward,terminated,truncated,info = env.step(action.item())
        log_probs.append(log_prob)
        rewards.append(reward)

    for r in reversed(rewards):
        G = r + 0.99 * G
        returns.insert(0,G)

    returns = torch.tensor(returns,dtype = torch.float32)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    loss = -(torch.stack(log_probs)*returns).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    episode_rewards.append(sum(rewards))
    if (episode + 1) % 50 == 0:
        current_avg = sum(episode_rewards[count:]) / 50
        avg_reward.append(current_avg)
        if current_avg > best_avg:
            best_avg = current_avg
            torch.save(policy.state_dict(), "best_cartpole.pt")
        count = count + 50
    
env.close()
print("Total Reward :",episode_rewards)
print("avg of every 50 epsisodes:",avg_reward)
print("total episode count:",len(episode_rewards))

#Evaluation and video recording
policy.load_state_dict(torch.load("best_cartpole.pt",weights_only=True))

eval_env = gym.make("CartPole-v1",render_mode="rgb_array")
eval_env = gym.wrappers.RecordVideo(
    eval_env,
    video_folder="videos",
    name_prefix="cartpole-trained",
)

obs,info=eval_env.reset()
terminated=False
truncated=False
eval_reward = 0.0

with torch.no_grad():
    while not(terminated or truncated):
        obs=torch.tensor(obs,dtype=torch.float32)
        logits = policy(obs)
        greedy_action = logits.argmax().item()
        obs,reward,terminated,truncated,info = eval_env.step(greedy_action)
        eval_reward = eval_reward + reward

eval_env.close()
print("Evaluation Reward:", eval_reward)


#Plotting the Graphs
plt.plot(episode_rewards,alpha=0.4,label="Episode Reward")

x_avg = range(50, len(episode_rewards) + 1, 50)
plt.plot(x_avg,avg_reward,linewidth=2,label="50 episode average")

plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("REINFORCE on CartPole-v1")
plt.legend()
plt.savefig("cartpole_reinforce.png")  
plt.show()



