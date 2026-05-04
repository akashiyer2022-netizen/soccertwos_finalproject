import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from soccer_twos import AgentInterface

class PolicyModel(nn.Module):
    # Dense network used to train
    def __init__(self, obs_dim, action_nvec):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.logits = nn.Linear(256, sum(action_nvec))
        self.action_nvec = tuple(action_nvec)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.logits(x)
        
        # Slices the flat logits array into chunks matching the MultiDiscrete spaces
        split_logits = torch.split(logits, self.action_nvec, dim=-1)
        
        # Applies argmax to each chunk to select the deterministic action
        actions = [torch.argmax(l, dim=-1) for l in split_logits]
        return torch.stack(actions, dim=-1)


class TeamAgent(AgentInterface):
    """
    Multi-agent policy loading a Goalie and Striker entirely decoupled from Ray.
    """
    def __init__(self, env):
        super().__init__()
        
        obs_dim = env.observation_space.shape[0]
        action_nvec = env.action_space.nvec
        
        self.goalie_model = PolicyModel(obs_dim, action_nvec)
        self.striker_model = PolicyModel(obs_dim, action_nvec)
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        goalie_path = os.path.join(base_dir, "goalie_weights.pth")
        striker_path = os.path.join(base_dir, "striker_weights.pth")
        
        # Load the extracted state dicts
        self.goalie_model.load_state_dict(torch.load(goalie_path, map_location=torch.device('cpu')))
        self.striker_model.load_state_dict(torch.load(striker_path, map_location=torch.device('cpu')))
        
        self.goalie_model.eval()
        self.striker_model.eval()
        self.name = "MODEL_BASED_FC_AGENT"

    def act(self, observation: dict) -> dict:
        actions = {}
        
        with torch.no_grad():
            for player_id, raw_obs in observation.items():
                
                # Convert numpy array to PyTorch tensor and add batch dimension
                state_tensor = torch.from_numpy(raw_obs).float().unsqueeze(0)
                
                if player_id % 2 == 0:  
                    action_tensor = self.goalie_model(state_tensor)
                else:                   
                    action_tensor = self.striker_model(state_tensor)
                
                # Remove batch dimension and convert back to numpy
                actions[player_id] = action_tensor.squeeze(0).numpy()
                
        return actions