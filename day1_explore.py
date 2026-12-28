import gymnasium as gym
import time
env = gym.make("Walker2d-v5",render_mode = "rgb_array")
env = gym.wrappers.RecordVideo(env,video_folder="videos",fps=15)

obs,info = env.reset(seed=42)

steps = 0
total_reward = 0.0
terminated = False
truncated = False

while(not terminated and not truncated):
    print("Current Height:",obs[0])

    action = env.action_space.sample()
    print("Action sent (6 torques):",action)

    obs,reward,terminated,truncated,info = env.step(action)
    print("Reward gained:",reward)
    print("Fell over?:",terminated,"|Time up?:",truncated)
    print("Debug info dict:", info)

    time.sleep(0.05)

    steps = steps+1
    total_reward = total_reward+reward

print("Total Reward gained:",total_reward)
print("Fell over?:",terminated,"|Time up?:",truncated)
print("Total steps: ",steps)

time.sleep(2.0)
env.close()