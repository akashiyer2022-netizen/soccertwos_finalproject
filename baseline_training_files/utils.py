from random import uniform as randfloat
import os
import gym
from ray.rllib import MultiAgentEnv
import soccer_twos
from reward_wrapper import RoleSpecificRewardWrapper
import numpy as np


class RLLibWrapper(gym.core.Wrapper, MultiAgentEnv):
    """
    A RLLib wrapper so our env can inherit from MultiAgentEnv.
    """

    pass


def create_rllib_env(env_config: dict = {}):
    # --- Infrastructure Logic (Worker IDs, etc.) ---
    w_idx = env_config.get("worker_index") if isinstance(env_config, dict) else getattr(env_config, "worker_index", None)
    v_idx = env_config.get("vector_index") if isinstance(env_config, dict) else getattr(env_config, "vector_index", 0)
    n_envs = env_config.get("num_envs_per_worker", 1) if isinstance(env_config, dict) else getattr(env_config, "num_envs_per_worker", 1)

    if w_idx is not None:
        env_config["worker_id"] = (w_idx * n_envs) + v_idx + 1
    else:
        env_config["worker_id"] = np.random.randint(2000, 5000)

    # --- Environment Creation ---
    env_config["additional_args"] = ["-nographics", "-batchmode"]
    print(f"--- Launching Unity Worker ID: {env_config['worker_id']} ---")
    use_baseline = (env_config.get("opponent_type") == "baseline")
    
    env = soccer_twos.make(**env_config, timeout_wait=120, use_baseline_opponent=use_baseline)


    try:
        from reward_wrapper import RoleSpecificRewardWrapper
        
        j_penalty = env_config.get("jitter_penalty", 0.0)
        env = RoleSpecificRewardWrapper(env, goalie_id=0, striker_id=1, jitter_penalty=j_penalty)
        print("Successfully applied custom wrappers.")
    except ImportError as e:
        print(f"Did not import reward{e}")

    if "multiagent" in env_config and not env_config["multiagent"]:
        return env
        
    return RLLibWrapper(env)


def sample_vec(range_dict):
    return [
        randfloat(range_dict["x"][0], range_dict["x"][1]),
        randfloat(range_dict["y"][0], range_dict["y"][1]),
    ]


def sample_val(range_tpl):
    return randfloat(range_tpl[0], range_tpl[1])


def sample_pos_vel(range_dict):
    _s = {}
    if "position" in range_dict:
        _s["position"] = sample_vec(range_dict["position"])
    if "velocity" in range_dict:
        _s["velocity"] = sample_vec(range_dict["velocity"])
    return _s


def sample_player(range_dict):
    _s = sample_pos_vel(range_dict)
    if "rotation_y" in range_dict:
        _s["rotation_y"] = sample_val(range_dict["rotation_y"])
    return _s
