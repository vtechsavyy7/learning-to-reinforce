# Asynchronous Actor-Critic (A3C) Algorithm

## Resources

- [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783)
    - The original paper introducing the A3C algorithm.


## Overview

- In this framework, multiple agents (workers) interact with their own copies of the environment in parallel, each maintaining its own policy and value networks.
- The agents asynchronously update a shared global network, which stabilizes training and improves exploration efficiency.
- Each worker computes gradients based on its own experience and applies them to the global network, allowing for more diverse updates and faster learning.
- The asynchronous nature of the updates helps to decorrelate the experiences, reducing the variance of the gradient estimates and improving training stability.


