# Code Files and Explanations

- ```ckpt``` directory: THe last checkpoitn saved during policy learning
- ```extract_weights.py```: Retreives weights for the goalie's and striker's respective policies.
- ```*.pth```: The saved weights for policy models.
- ```agent.py```: Loads the weights from the .pth files and provides the next action. 
- ```test.py```: Verifies the agent works in the environment