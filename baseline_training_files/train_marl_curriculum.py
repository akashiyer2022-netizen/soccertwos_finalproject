import yaml
import ray
from collections import deque
from ray import tune
from ray.rllib.agents.callbacks import DefaultCallbacks
from soccer_twos import EnvType
import numpy as np 
import os     

from utils import create_rllib_env, sample_pos_vel, sample_player

NUM_ENVS_PER_WORKER = 2

current = 0
with open("two_player_curriculum.yaml") as f:
    curriculum = yaml.load(f, Loader=yaml.FullLoader)
tasks = curriculum["tasks"]

class CurriculumUpdateCallback(DefaultCallbacks):
    def __init__(self):
        super().__init__()
        self.current_lesson_idx = 0
        self.window_size = 5
        self.reward_window = deque(maxlen=self.window_size)

    def on_episode_start(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        active_task = tasks[self.current_lesson_idx] 
        for env in base_env.get_unwrapped():
            env.env_channel.set_parameters(
                ball_state=sample_pos_vel(active_task["ranges"]["ball"]),
                players_states={
                    player: sample_player(active_task["ranges"]["players"][player])
                    for player in active_task["ranges"]["players"]
                },
            )

    def on_train_result(self, *, trainer, result, **kwargs):
        policy_rewards = result.get("policy_reward_mean", {})
        striker_reward = policy_rewards.get("striker_policy", 0)
        
        self.reward_window.append(striker_reward)
        if len(self.reward_window) < self.window_size:
            return 
            
        avg_striker_reward = np.mean(self.reward_window)

        # Threshold Logic: 0.25 for earlier tasks
        threshold = 0.5 if self.current_lesson_idx == 4 else 0.25
            
        if avg_striker_reward >= threshold:
            if self.current_lesson_idx < len(tasks) - 1:
                self.current_lesson_idx += 1
                new_task = tasks[self.current_lesson_idx]
                
                print(f"\n{'='*40}")
                print(f"MASTERY REACHED (Avg: {avg_striker_reward:.3f} >= {threshold})")
                print(f"ADVANCING TO LESSON {self.current_lesson_idx}: {new_task['name']}")
                print(f"{'='*40}\n")
                
                self.reward_window.clear()
                trainer.config["env_config"].update(new_task)

                def update_env_conf(env):
                    if hasattr(env, "env_config"):
                        env.env_config.update(new_task)

                trainer.workers.foreach_worker(
                    lambda ev: ev.foreach_env(update_env_conf)
                )
        if "custom_metrics" not in result:
            result["custom_metrics"] = {}
            
        result["custom_metrics"]["actual_lesson_index"] = self.current_lesson_idx
        result["custom_metrics"]["striker_moving_avg"] = avg_striker_reward

    def on_episode_end(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        # Grab the info dictionary from the very last step of the episode
        goalie_info = episode.last_info_for(0) # 0 is goalie_id
        striker_info = episode.last_info_for(1) # 1 is striker_id
        
        if goalie_info and "custom_goalie_reward" in goalie_info:
            episode.custom_metrics["pure_custom_goalie_reward"] = goalie_info["custom_goalie_reward"]
            
        if striker_info and "custom_striker_reward" in striker_info:
            episode.custom_metrics["pure_custom_striker_reward"] = striker_info["custom_striker_reward"]


def policy_mapping_fn(agent_id, *args, **kwargs):
    if agent_id == 0:
        return "goalie_policy"
    elif agent_id == 1:
        return "striker_policy"
    else:
        return "opponent_policy" 


if __name__ == "__main__":
    ray_temp_path = f"/tmp/{os.getenv('USER')}/ray_tmp"
    os.makedirs(ray_temp_path, exist_ok=True)

    ray.init(
        include_dashboard=False,          
        _node_ip_address="127.0.0.1",     
        _temp_dir=ray_temp_path,           
        num_gpus=0,
        _metrics_export_port=np.random.randint(10000, 20000) 
    )

    tune.registry.register_env("Soccer", create_rllib_env)
    temp_env = create_rllib_env()
    obs_space = temp_env.observation_space
    act_space = temp_env.action_space
    temp_env.close()

    analysis = tune.run(
        "PPO",
        name="PPO_Curriculum_Goalie_Striker",
        config={
            # System settings
            "num_workers": 12,
            "num_gpus": 0,
            "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            "framework": "torch",
            
            "entropy_coeff_schedule": [
                [0, 0.00002],         
                [2_000_000, 0.001],   
                [7_000_000, 0.00001], 
            ],

            # Inject the Callback here
            "callbacks": CurriculumUpdateCallback,
            
            "env": "Soccer",
            "env_config": {
                "variation": EnvType.multiagent_player, 
                "jitter_penalty": -0.001,
            },
            
            "multiagent": {
                "policies": {
                    "goalie_policy": (None, obs_space, act_space, {}),
                    "striker_policy": (None, obs_space, act_space, {}),
                    "opponent_policy": (None, obs_space, act_space, {}),
                },
                "policy_mapping_fn": policy_mapping_fn,
                "policies_to_train": ["goalie_policy", "striker_policy"], 
            },
            
            "model": {
                "vf_share_layers": True,
                "fcnet_hiddens": [256, 256],
                "fcnet_activation": "relu",
            },
        },
        stop={
            "timesteps_total": 15_000_000,
            "time_total_s": 43_200,  
        },
        
        checkpoint_freq=100,
        checkpoint_at_end=True,
        local_dir="./ray_results",
    )

    best_trial = analysis.get_best_trial("episode_reward_mean", mode="max")
    print(best_trial)
    best_checkpoint = analysis.get_best_checkpoint(
        trial=best_trial, metric="episode_reward_mean", mode="max"
    )
    print(best_checkpoint)
    print("Done training")