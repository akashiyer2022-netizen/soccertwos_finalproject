import gym
import numpy as np

class RoleSpecificRewardWrapper(gym.Wrapper):
    def __init__(self, env, goalie_id=0, striker_id=1, gamma=0.99, jitter_penalty=0.0):
        super().__init__(env)
        self.goalie_id = goalie_id
        self.striker_id = striker_id
        self.team_1_goal_x = 15.0
        self.gamma = gamma 
        self.jitter_penalty = jitter_penalty
        self.prev_actions = {self.goalie_id: 0, self.striker_id: 0} 
        
        self.custom_goalie_acc = 0.0
        self.custom_striker_acc = 0.0

    def reset(self, **kwargs):
        self.custom_goalie_acc = 0.0
        self.custom_striker_acc = 0.0
        return self.env.reset(**kwargs)

    def step(self, action_dict):
        prev_info = self.env.unwrapped._get_info() if hasattr(self.env.unwrapped, '_get_info') else None
        obs, rewards, done, info = self.env.step(action_dict)
        
        if prev_info is None:
             return obs, rewards, done, info

        ball_pos = np.array(info[self.goalie_id]["ball_info"]["position"][:2])
        prev_ball_pos = np.array(prev_info[self.goalie_id]["ball_info"]["position"][:2])
        goalie_pos = np.array(info[self.goalie_id]["player_info"]["position"][:2])
        striker_pos = np.array(info[self.striker_id]["player_info"]["position"][:2])
        
        goalie_addition = 0.0
        striker_addition = 0.0

        # --- Smooth Control/jitter pen. ---
        for agent_id in [self.goalie_id, self.striker_id]:
            if agent_id in action_dict and action_dict[agent_id] != self.prev_actions.get(agent_id, 0):
                if agent_id == self.goalie_id:
                    goalie_addition += self.jitter_penalty
                else:
                    striker_addition += self.jitter_penalty
            self.prev_actions[agent_id] = action_dict.get(agent_id, 0)

        # --- goalie ---
        if -12.0 < goalie_pos[0] < -3.0:
            goalie_addition += 0.0005
        elif goalie_pos[0] <= -12.0:
            goalie_addition -= 0.0005
        elif goalie_pos[0] >= 0:
            goalie_addition -= 0.0005
            
        if ball_pos[0] < goalie_pos[0]:
            goalie_addition -= 0.0005 

        # --- striker ---
        if striker_pos[0] > 0:
            striker_addition += 0.0005

        target_goal = np.array([self.team_1_goal_x, 0.0])
        phi_prev = -np.linalg.norm(prev_ball_pos - target_goal)
        phi_curr = -np.linalg.norm(ball_pos - target_goal)
        potential_reward = (self.gamma * phi_curr) - phi_prev
        
        dist_striker_to_ball = np.linalg.norm(striker_pos - ball_pos)
        if dist_striker_to_ball < 5.0: 
            striker_addition += potential_reward * 0.5

        # Apply to environment reward
        rewards[self.goalie_id] += goalie_addition
        rewards[self.striker_id] += striker_addition
        
        self.custom_goalie_acc += goalie_addition
        self.custom_striker_acc += striker_addition
        
        if self.goalie_id in info:
            info[self.goalie_id]["custom_goalie_reward"] = self.custom_goalie_acc
        if self.striker_id in info:
            info[self.striker_id]["custom_striker_reward"] = self.custom_striker_acc

        return obs, rewards, done, info