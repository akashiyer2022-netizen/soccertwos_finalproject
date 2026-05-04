import yaml
import glob
import ray
import torch
import os
import numpy as np
from collections import deque
from ray import tune
from ray.rllib.agents.callbacks import DefaultCallbacks
from soccer_twos import EnvType

from utils import create_rllib_env, sample_pos_vel, sample_player


CURRICULUM_PATH = "two_player_curriculum_opp.yaml"
ckpt_dir = os.path.abspath("latest_ckpt")

metadata_files = glob.glob(os.path.join(ckpt_dir, "*.tune_metadata"))

if not metadata_files:
    raise FileNotFoundError(f"Could not find any .tune_metadata files in {ckpt_dir}. "
                            "Ensure the checkpoint folder was copied correctly to the node.")

CHECKPOINT_TO_RESTORE = metadata_files[0].replace(".tune_metadata", "")
print(f"Restoring from: {CHECKPOINT_TO_RESTORE}")

if os.path.exists(CURRICULUM_PATH):
    with open(CURRICULUM_PATH) as f:
        curriculum = yaml.load(f, Loader=yaml.FullLoader)
    tasks = curriculum["tasks"]
else:
    raise FileNotFoundError(f"Could not find {CURRICULUM_PATH}")

NUM_ENVS_PER_WORKER = 3 
WEIGHTS_PATH = os.path.abspath("opponent_weights.pth")

class CurriculumUpdateCallback(DefaultCallbacks):
    def __init__(self):
        super().__init__()
        self.current_lesson_idx = 4
        self.window_size = 5
        self.reward_window = deque(maxlen=self.window_size)
        self.weights_initialized = False 

    def on_episode_start(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        if not self.weights_initialized:
            if os.path.exists(WEIGHTS_PATH):
                state_dict = torch.load(WEIGHTS_PATH, map_location="cpu")
                for p_id in ["goalie_policy", "striker_policy", "opponent_policy"]:
                    p_obj = policies.get(p_id)
                    if p_obj: p_obj.model.load_state_dict(state_dict)
            self.weights_initialized = True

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
        
        if self.current_lesson_idx == 0:
            threshold = 0.25  
        elif self.current_lesson_idx == 1:
            threshold = 0.25  
        elif self.current_lesson_idx == 4:
            threshold = 0.5
        else:
            threshold = 0.25
            
        if avg_striker_reward >= threshold and self.current_lesson_idx < len(tasks) - 1:
            self.current_lesson_idx += 1
            new_task = tasks[self.current_lesson_idx]
            
            print(f"\n{'='*40}\nEXPERIMENTAL THRESHOLD MET: Advancing to {new_task['name']}\n{'='*40}\n")
            self.reward_window.clear()

            def update_remote_callback(worker):
                worker.callbacks.current_lesson_idx = self.current_lesson_idx

            trainer.workers.foreach_worker(update_remote_callback)
        
        result["custom_metrics"]["actual_lesson_index"] = self.current_lesson_idx
        result["custom_metrics"]["striker_moving_avg"] = avg_striker_reward

    def on_episode_end(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        goalie_info = episode.last_info_for(0)
        striker_info = episode.last_info_for(1)
        if goalie_info and "custom_goalie_reward" in goalie_info:
            episode.custom_metrics["pure_custom_goalie_reward"] = goalie_info["custom_goalie_reward"]
        if striker_info and "custom_striker_reward" in striker_info:
            episode.custom_metrics["pure_custom_striker_reward"] = striker_info["custom_striker_reward"]

def policy_mapping_fn(agent_id, *args, **kwargs):
    if agent_id == 0: return "goalie_policy"
    elif agent_id == 1: return "striker_policy"
    else: return "opponent_policy" 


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
        name="PPO_Parallel_Study_Low_Threshold",
        restore=CHECKPOINT_TO_RESTORE,  
        config={
            "num_workers": 12,
            "num_gpus": 0,
            "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            "framework": "torch",
            "callbacks": CurriculumUpdateCallback,
            "env": "Soccer",
            "env_config": {"variation": EnvType.multiagent_player},
            
            "multiagent": {
                "policies": {
                    "goalie_policy": (None, obs_space, act_space, {}),
                    "striker_policy": (None, obs_space, act_space, {}),
                    "opponent_policy": (None, obs_space, act_space, {}),
                },
                "policy_mapping_fn": policy_mapping_fn,
                "policies_to_train": ["goalie_policy", "striker_policy"], 
            },
            "entropy_coeff_schedule": [
                [0, 0.0000],
                [11_500_000, 0.000],  
                [15_000_000, 0.000001], 
                [20_000_000, 0.000000], 
                [22_500_000, 0.000000],
                [23_000_000, 0.000001],
                [28_500_000, 0.000001], 
                [33_000_000, 0.000000], 
                [40_000_000, 0.000000], 
                [50_000_000, 0.000] 
            ],
            "model": {
                "vf_share_layers": True,
                "fcnet_hiddens": [256, 256],
                "fcnet_activation": "relu",
            },
        },
        stop={"timesteps_total": 120_000_000, "time_total_s": 140_400}, 
        checkpoint_freq=50,
        checkpoint_at_end=True,
        local_dir="./ray_results",
    )

