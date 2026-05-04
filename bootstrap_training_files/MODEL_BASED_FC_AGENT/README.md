# Code Files and Explanations
This contains the policy network for the bootstrapped agent trained with the opponent's weights using curr. learning.
- ```ckpt``` directory: THe last checkpoitn saved during policy learning
- ```extract_weights.py```: Retreives weights for the goalie's and striker's respective policies.
- ```*.pth```: The saved weights for policy models.
- ```agent.py```: Loads the weights from the .pth files and provides the next action. 
- ```test.py```: Verifies the agent works in the environment