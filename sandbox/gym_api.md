# Gymansium API

## Resources: 

- [Official Gymnasium Documentation](https://gymnasium.farama.org/introduction/basic_usage/)

## Overview

## API: 

### Environment Class: 

### Space Class:

### Wrappers:

### Vectorization: 

1. **SyncVectorEnv**: A vectorized environment that runs multiple environments synchronously in the same process.
2. **AsyncVectorEnv**: A vectorized environment that runs multiple environments asynchronously in separate processes.



## Questions: 

- What is the difference between `terminated` and `truncated` flags in Gymnasium?
    - The `terminated` flag indicates that an episode has ended due to reaching a terminal state defined by the environment (e.g., winning or losing the game). 
    - The `truncated` flag indicates that an episode has ended due to a time limit or other external constraint, rather than reaching a terminal state.
- In a vectorized rollout, what should you do when some environments are done but others are still running?
    - You should continue stepping the environments that are not done while properly handling the done environments, typically by resetting them and masking their contributions to the loss or rewards.
    - 