# REINFORCE Algorithm

## Overview

- The REINFORCE algorithm is a Monte Carlo policy gradient method used in reinforcement learning to optimize the policy directly.
- The algorithm is considered an on-policy method because it updates the policy based on the actions taken by the current policy, rather than using a separate target policy.
- It estimates the expected return by averaging the returns obtained from multiple episodes, which allows it to compute the policy gradient without requiring a model of the environment.

## Derivation: 

- The REINFORCE algorithm is derived from the Policy Gradient Theorem. According to the theorem, the gradient of the expected return with respect to the policy parameters $\theta$ is given by:

$$
  \nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot  G_t \right].
$$

- Since it is analytically intractable to compute the expectation exactly, the REINFORCE algorithm uses Monte Carlo sampling to estimate the policy gradient. 

- Specifically, it runs the policy $\pi_\theta$ to generate $N$ complete trajectories (episodes). The expectation in Eq. is then approximated by the sample mean over these trajectories:

$$
  \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)}) \cdot G_t^{(i)} \right]
$$
