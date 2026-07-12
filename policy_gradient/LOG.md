# Log

## Resources: 
- [Deepanshut041 Gitub repo](https://github.com/deepanshut041/Reinforcement-Learning)

## 2026-06-30
- Implemented Reniforce with Baseline Agent. 
- Going to try it out on the SpaceInvaders game.
- No significant improvements relative to the REINFORCE agent. The baseline is not helping much I think


## 2026-07-11
- Implemented Advantage Actor-Critic (A2C) Agent.
- Again no significant improvements relative to the REINFORCE agent. I don't know if there is a bug in the implementation or if the A2C agent is not suitable for this environment. Need to investigate further. Or maybe I am not looking at the right metrics. The A2C agent is learning but the performance is not improving much. Things to investigate: 
  - Hyperparameters: learning rate, discount factor, loss weights, gradient clipping, etc.
  - The optimizer used for the actor and critic networks. Maybe using different optimizers for the actor and critic networks will help.
  - The architecture of the actor and critic networks. Will BatchNorm or Dropout layers help?