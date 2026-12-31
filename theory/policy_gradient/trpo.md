# Trust Region Policy Optimization (TRPO)

## Resources: 

- [Original TRPO Paper - 2015 - Schulman et al.](https://arxiv.org/abs/1502.05477)
- [Approximately Optimal Approximate RL - 2002 - Kakade and Langford](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf)
- [Schulman's Lecturefor DeepRL Bootcamp](https://www.youtube.com/watch?v=xvRrgxcpaHY)
- [2001 Natural Policy Gradient - Kakade](https://proceedings.neurips.cc/paper_files/paper/2001/file/4b86abe48d358ecf194c56c69108433e-Paper.pdf)

## Pre-requisites

- Understanding of Policy Gradient methods
- Familiarity with the concept of trust regions in optimization
- Knowledge of the KL divergence and its role in constraining policy updates
- Training advantage actor critic with vectorized environments.


## Overview

- Main contribution: A proof that minimizing a surrogate objective function guarantees policy improvement.

## Background: 

- Policy-optimization algorithms broadly fall into 3 categories:
  1. Policy Iteration methods: Estimate the value function from a basline policy and greedily improve the policy iteratively
  2. Policy Gradient methods: Directly optimize the policy by estimating the gradient of the expected return with respect to the policy parameters.
  3. Derivative-free methods: Optimize the policy without relying on gradient information, often using evolutionary strategies or other black-box optimization techniques. Examples are Cross-Entropy Method (CEM) and Covariance Matrix Adaptation Evolution Strategy (CMA-ES).

- What problem is TRPO trying to solve?
  - **The step size problem:** In standard policy gradient methods, taking too large a step in the policy parameter space can lead to performance collapse. Too small a step, on the other hand, results in slow learning and inefficient exploration.
  - 

## Problem Formulation: 


# TRPO Theory & Math Roadmap

A 5-stage study guide bridging basic policy gradients and probability theory to constrained second-order optimization in Trust Region Policy Optimization (TRPO).

---

## Stage 1: The Surrogate Objective & Monotonic Improvement

Standard policy gradients (like REINFORCE) take steps in parameter space, which can cause catastrophic collapses in policy performance. TRPO solves this by guaranteeing monotonic improvement using a local approximation.

* **Performance Difference Lemma:** Learn Kakade and Langford’s identity, which expresses the exact return difference between two policies, $\eta(\tilde{\pi}) - \eta(\pi)$, in terms of the advantage function $A_\pi(s,a)$ and the discounted state visitation distribution $\rho_{\tilde{\pi}}(s)$.
* **The Local Approximation ($L_\pi(\tilde{\pi})$):** Because $\rho_{\tilde{\pi}}(s)$ depends on the new policy $\tilde{\pi}$, it is hard to optimize directly. TRPO replaces $\rho_{\tilde{\pi}}(s)$ with the current policy's state distribution $\rho_\pi(s)$ to create a tractable surrogate objective.
* **The Minorization-Maximization (MM) Algorithm:** Understand how bounding the error between the true return $\eta(\tilde{\pi})$ and the surrogate $L_\pi(\tilde{\pi})$ using the Total Variation (TV) divergence creates a lower bound. Maximizing this lower bound guarantees policy improvement.

---

## Stage 2: Information Geometry & KL Divergence

In reinforcement learning, small changes in neural network weights can cause massive changes in action probabilities. You need a way to measure distance in *policy space* rather than *parameter space*.

* **KL Divergence ($D_{KL}$):** Review Kullback-Leibler divergence as a measure of how one probability distribution diverges from a second.
* **Pinsker’s Inequality:** Learn how TRPO uses this inequality ($D_{TV}(p, q)^2 \le \frac{1}{2} D_{KL}(p \parallel q)$) to swap the hard-to-compute Total Variation divergence from Stage 1 for the much smoother KL divergence.
* **The Trust Region Constraint:** See how the theoretical penalty term from the MM bound is turned into a practical hard constraint: $\bar{D}_{KL}(\pi_{\theta_{old}} \parallel \pi_\theta) \le \delta$.

---

## Stage 3: Importance Sampling

To evaluate a candidate policy $\pi_\theta$ using trajectories already collected by $\pi_{\theta_{old}}$, TRPO reformulates the surrogate objective.

* **Importance Weights:** Learn how multiplying by the probability ratio $\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{old}}(a \mid s)}$ allows you to compute expectations under a new distribution using samples from an old one.
* **The Constrained Optimization Problem:** Combine Stage 2 and Stage 3 to write down the exact TRPO objective: maximize the importance-sampled advantage subject to the average KL divergence constraint.

---

## Stage 4: Second-Order Optimization & Approximations

Solving a non-linear constrained optimization problem directly is computationally intractable for deep neural networks. TRPO uses Taylor expansions to make it solvable.

* **Taylor Series Expansions:** Linearize the surrogate objective (1st-order Taylor expansion using the gradient $g$) and quadraticize the KL constraint (2nd-order Taylor expansion using the Hessian matrix $H$).
* **Fisher Information Matrix (FIM):** Understand why the Hessian of the KL divergence evaluated at $\theta = \theta_{old}$ is equal to the Fisher Information Matrix, which defines the local curvature of the policy manifold (connecting TRPO to Natural Policy Gradients).
* **Analytical Step Direction:** Use Lagrange multipliers to derive the exact update direction: $s = H^{-1}g$, and calculate the exact step size $\beta = \sqrt{\frac{2\delta}{s^T H s}}$.

---

## Stage 5: Numerical Methods for Scalability

For a neural network with thousands of parameters, computing and inverting the matrix $H$ takes $O(N^3)$ operations, which is too slow. TRPO bypasses this using matrix-free linear algebra.

* **Conjugate Gradient (CG) Algorithm:** Learn how CG solves $Hx = g$ iteratively without ever forming or inverting $H$. It only requires a function that computes the Hessian-vector product $Hx$.
* **Hessian-Vector Products (Pearlmutter's Trick):** Understand how automatic differentiation computes $\nabla_\theta ( (\nabla_\theta D_{KL})^T v )$ in roughly the same time as a standard backpropagation pass.
* **Backtracking Line Search:** Because Taylor approximations introduce slight errors, TRPO finishes by exponentially shrinking the step size until both the surrogate objective improves and the true KL constraint is strictly satisfied.

---

## Recommended Reading Order

1. **Kakade & Langford (2002):** *Approximately Optimal Approximate Reinforcement Learning* (Sections 1–4 for the Performance Difference Lemma).
2. **Schulman et al. (2015):** *Trust Region Policy Optimization* (The core paper; focus on Sections 2–5 and Appendix C for the conjugate gradient details).
3. **OpenAI Spinning Up:** *TRPO Documentation* (For clean, implementation-focused derivations of the math).