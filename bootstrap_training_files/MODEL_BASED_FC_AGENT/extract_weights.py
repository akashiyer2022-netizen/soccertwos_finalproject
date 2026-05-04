import os
import torch
import ray
from ray.rllib.agents.ppo import PPOTrainer
from ray.tune.registry import register_env
import soccer_twos
import gym
from ray.rllib import MultiAgentEnv

# similar to utils.py wrapper
class DummyRLLibWrapper(gym.core.Wrapper, MultiAgentEnv):
    pass

def env_creator(env_config):
    env = soccer_twos.make(render=False)
    return DummyRLLibWrapper(env)

register_env("Soccer", env_creator)

# Create a dummy trainer to load the checkpoint and extract weights
if not ray.is_initialized():
    ray.init(local_mode=True, ignore_reinit_error=True, log_to_driver=False, include_dashboard=False, _node_ip_address="127.0.0.1")

base_dir = os.path.dirname(os.path.abspath(__file__))
ckpt_dir = os.path.join(base_dir, "checkpoint")
if not os.path.exists(ckpt_dir):
    ckpt_dir = os.path.join(base_dir, "ckpt")

ckpt_file = [f for f in os.listdir(ckpt_dir) if f.startswith("checkpoint-") and not f.endswith(".tune_metadata")][0]
ckpt_path_file = os.path.join(ckpt_dir, ckpt_file)


temp_env = env_creator({})
obs_space = temp_env.observation_space
act_space = temp_env.action_space
temp_env.close()

# pruned config from train_marl_curriculum.py
config = {
    "framework": "torch",
    "num_workers": 0,
    "env": "Soccer",  
    "multiagent": {
        "policies": {
            "goalie_policy": (None, obs_space, act_space, {}),
            "striker_policy": (None, obs_space, act_space, {}),
            "opponent_policy": (None, obs_space, act_space, {}),
        },
        "policy_mapping_fn": lambda agent_id, **kwargs: "goalie_policy" if agent_id % 2 == 0 else "striker_policy",
    },
    "model": {
        "vf_share_layers": True,
        "fcnet_hiddens": [256, 256],
        "fcnet_activation": "relu",
    },
    "explore": False,
}

trainer = PPOTrainer(config=config)
try:
    trainer.restore(ckpt_path_file)
except Exception as e:
    if "Not a directory" in str(e):
        trainer.restore(ckpt_dir)
    else:
        raise e

def extract_and_save(policy_name, save_name):
    # Extract the raw state dictionary from RLlib's internal PyTorch model
    raw_state_dict = trainer.get_policy(policy_name).model.state_dict()
    
    clean_dict = {
        'fc1.weight': raw_state_dict['_hidden_layers.0._model.0.weight'],
        'fc1.bias': raw_state_dict['_hidden_layers.0._model.0.bias'],
        'fc2.weight': raw_state_dict['_hidden_layers.1._model.0.weight'],
        'fc2.bias': raw_state_dict['_hidden_layers.1._model.0.bias'],
        'logits.weight': raw_state_dict['_logits._model.0.weight'],
        'logits.bias': raw_state_dict['_logits._model.0.bias'],
    }
    
    save_path = os.path.join(base_dir, save_name)
    torch.save(clean_dict, save_path)
    print(f"Successfully saved clean PyTorch weights to {save_name}")

extract_and_save("goalie_policy", "goalie_weights.pth")
extract_and_save("striker_policy", "striker_weights.pth")

ray.shutdown()