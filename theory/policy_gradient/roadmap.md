# Roadmap for Learning PPO (Proximal Policy Optimization)

This roadmap outlines the steps to effectively learn and implement PPO, starting from foundational concepts to building a complete PPO agent from scratch.

## Phase 1: The Mathematical & Conceptual Prerequisites

Before touching PPO, make sure you can intuitively explain these core concepts without looking at formulas:

- **Policy Gradients (REINFORCE):** Understand how to take the gradient of expected return with respect to policy parameters using the log-derivative trick ($\nabla_\theta \log \pi_\theta(a \mid s)$).
- **Baselines & Advantage ($A_t$):** Learn why raw returns have massive variance and how subtracting a value baseline ($V(s)$) stabilizes learning.
  - [2004 Variance Reduction Techniques in RL](https://www.jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf)
- **Actor-Critic Architecture:** Understand how two networks (or two heads on one network) work together—the Actor picks actions, and the Critic evaluates states. [1999 original paper that proved convergence of Actor-Critic methods](https://proceedings.neurips.cc/paper_files/paper/1999/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)
- **Generalized Advantage Estimation (GAE):** Read the GAE paper or a solid breakdown to understand how the $\lambda$ parameter balances bias and variance in advantage calculations. [2015 paper by Schulman et. al](https://arxiv.org/pdf/1506.02438)
  - **Sample-Inefficiency Problem**: 
  - **Training Instability**:.

- **Importance Sampling & KL Divergence:** Understand how to evaluate a new policy using data collected from an old policy ($\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)}$) and how to measure the "distance" between two probability distributions.

### Benchmark Environments

- **LunarLander-v3:** A slightly more complex environment than `CartPole-v1`. [Link](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- **CarRacing-v3:** A continuous control environment that is more challenging and requires fine-grained action control. [Link](https://gymnasium.farama.org/environments/box2d/car_racing/)

---

## Phase 2: Stepping Stones (Do Not Skip)

Implement these simpler algorithms in PyTorch or JAX using a basic environments such as `LunarLander-v3` and `CarRacing-v3` from Gymnasium:

1. **Vanilla Policy Gradient (REINFORCE):** Code it from scratch in ~60 lines. Watch how noisy the learning curve is.
2. **Advantage Actor-Critic (A2C):** Add a Critic network and vectorize your environments (running 4–8 environments in parallel) to stabilize updates.
3. **Asynchronous Advantage Actor-Critic (A3C):** Learn how to run multiple agents in parallel, each interacting with its own copy of the environment, and asynchronously updating a shared global network. [2016 paper by Mnih et al.](https://arxiv.org/pdf/1602.01783)
    - Need to check if this is truly worth implementing from scratch given the complexity. 
    - Maybe the Gym API has utilities that simplify the rollouts across multiple environments.
4. **Trust Region Policy Optimization (TRPO) [Theory Only]:** You do not need to code TRPO, as conjugate gradients and Fisher information matrices are tedious. Just read the paper to understand *why* taking overly large policy steps ruins training—this is the exact problem PPO solves simply.

---

## Phase 3: Implementing PPO From Scratch

Read the original PPO Paper by Schulman et al. and build the clipped surrogate objective version (PPO-Clip) from scratch. Avoid using high-level libraries like Stable-Baselines3 for this step.

### Your Implementation Checklist

- **Vectorized Rollout Buffer:** Collect $N$ steps across $M$ parallel environments before updating.
- **GAE Calculation:** Compute advantages and returns backward from the end of the rollout, carefully handling episode terminations (`dones`) vs. time-limit truncations.
- **Minibatch Updates:** Shuffle the collected batch of $N \times M$ transitions and run multiple epochs of SGD/Adam over smaller minibatches.
- **The Clipped Objective:** Implement $\min\left(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)$ along with the Value Function loss and an Entropy bonus.
- Implementation details and pitfalls with PP0: 
  - [2024 paper by HuggingFace](https://arxiv.org/pdf/2403.17031)