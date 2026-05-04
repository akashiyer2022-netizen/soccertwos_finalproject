import soccer_twos
from agent import TeamAgent  

def run_test():
    env = soccer_twos.make(render=False) 
    agent = TeamAgent(env) # load agent

    obs = env.reset()
    step_count = 0
    max_steps = 100  
    # try running to ensure that the networks froward pass works
    try:
        while step_count < max_steps:
            actions = agent.act(obs)
            obs, rewards, done, info = env.step(actions)
            step_count += 1
                
            # Soccer Twos returns done as a boolean or dict depending on version.
            # We handle both just in case.
            is_done = done if isinstance(done, bool) else any(done.values())
            if is_done:
                print("episode finished.")
                break

        print("\ntest passed!")
    except Exception as e:
        print(f"\ntest failed")
        
    finally:
        env.close()

if __name__ == "__main__":
    run_test()