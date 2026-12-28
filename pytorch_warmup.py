import torch
import torch.nn as nn
from torch.distributions import Categorical

class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(4,128)
        self.layer2 = nn.Linear(128,2)

    def forward(self,x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        return x

policy = PolicyNet()
fake_obs = torch.tensor([0.02, -0.1, 0.05, 0.3],dtype=torch.float32)
logits = policy(fake_obs)

print("Logits:",logits)
print("Shape:",logits.shape)

dist = Categorical(logits = logits)
action = dist.sample()
log_prob = dist.log_prob(action)


