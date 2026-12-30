# Policy Gradient Theorem

## Overview:

The Policy Gradient Theorem provides a formal foundation for optimizing parameterized policies in reinforcement learning.

## Problem Formulation: 

- Consider the Markov Decision Process (MDP) defined by the tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$, where:
  - $\mathcal{S}$ is the set of states.
  - $\mathcal{A}$ is the set of actions.
  - $P(s' \mid s, a)$ is the transition probability from state $s$ to $s'$ given action $a$.
  - $R(s, a)$ is the reward function.
  - $\gamma \in [0, 1)$ is the discount factor.

- Define a parameterized policy $\pi_\theta(a \mid s)$ with parameters $\theta$ that maps states to a probability distribution over actions. More specifically, $\pi_\theta(a \mid s)$ gives the conditional probability density (for continuous actions) or mass (for discrete actions) function of taking action $a$ given state $s$.

- Let us also define a state-action trajectory as $\tau := (s_0, a_0, s_1, a_1, \dots, s_T, a_T)$, where $T$ is the (possibly random) trajectory length.

- By following a given policy $\pi_\theta$, the agent generates a distribution over trajectories, which we denote as $p_\theta(\tau) = p_{\theta}(s_0, a_0, s_1, a_1, \dots, s_T, a_T)$. Again, $p_\theta(\tau)$ is either a probability density function (for continuous actions) or a probability mass function (for discrete actions).

- The return obtained while following a given trajectory $\tau$ from this distribution is defined as:

$$
  G(\tau) := \sum_{t=0}^{T} \gamma^t R(s_t, a_t).
$$

- The objective is to maximize the expected return with respect to the policy parameters $\theta$:

$$
  J(\theta) := \mathbb{E}_{\tau \sim p_\theta}[G(\tau)].
$$

Here $\tau \sim p_\theta$ denotes that the trajectory $\tau$ is sampled from the distribution induced by following the policy $\pi_\theta$.

- The goal is to find the policy parameters $\theta$ that maximize $J(\theta)$.
- In practice, this is often done using gradient ascent on $J(\theta)$ with respect to $\theta$.
  That is, the policy parameters are updated iteratively as:

$$
  \theta \leftarrow \theta + \alpha \nabla_\theta J(\theta),
$$

- For continous action spaces, the expectation over trajectories involves integrating over the action space, whereas for discrete action spaces, it involves summing over possible actions.

## Statement

The Policy Gradient Theorem states that the gradient of the expected return with respect to the policy parameters $\theta$ can be expressed as:

$$
  \nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) G(\tau) \right].
$$

## Proof: 

- Without loss of generality, assume that the trajectory length $T$ is fixed and the action space is continuous. The proof for discrete action spaces follows similarly by replacing integrals with sums.

- We also note the following identity based on the log-derivative trick.

$$
  \nabla_\theta p_\theta(\tau) = p_\theta(\tau) \nabla_\theta \log p_\theta(\tau).
$$

- Using this identity, the gradient of the expected return can then be written as:

$$
\begin{aligned}
  \nabla_\theta J(\theta)
  &= \nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[G(\tau)] \\
  &= \nabla_\theta \int p_\theta(\tau) G(\tau)\,d\tau \\
  &= \int \nabla_\theta p_\theta(\tau) G(\tau)\,d\tau \\
  &= \int p_\theta(\tau) \nabla_\theta \log p_\theta(\tau) G(\tau)\,d\tau \\
  &= \mathbb{E}_{\tau \sim p_\theta}
     \left[\nabla_\theta \log p_\theta(\tau) G(\tau)\right].
\end{aligned}
$$


- We can factorize $p_\theta(\tau)$ as 

$$
p_\theta(\tau) = p(s_0) \prod_{t=0}^{T} \pi_\theta(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t),
$$

- Taking the logarithm we get:

$$
\log p_\theta(\tau) = \log p(s_0) + \sum_{t=0}^{T} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T} \log P(s_{t+1} \mid s_t, a_t)
$$

- Only the policy term (2nd term in the sum) depends on $\theta$, so when we differentiate $\log p_\theta(\tau)$ with respect to $\theta$, the other terms vanish:

$$
  \nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t).
$$

- Substituting this into the expression for $\nabla_\theta J(\theta)$, we obtain the final expression of the Policy Gradient Theorem:

$$
  \nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ \left( \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right) G(\tau) \right].
$$

- Alternatively, the return $G(\tau)$ can be expressed as the sum of discounted rewards from each time step and hence the gradient can be expressed as:

$$
  \nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ \left( \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right) \left( \sum_{t=0}^{T} \gamma^{t} R(s_t, a_t) \right) \right].
$$

## Analysis: (To Revisit)

- The first term inside the expectation, $\sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, represents the sensitivity of the log-probability of the trajectory with respect to the policy parameters.
- The second term, $G(\tau)$ or $\sum_{t=0}^{T} \gamma^{t} R(s_t, a_t)$, represents the total return obtained from the trajectory.
- Since the returns don't depend directly on the policy parameters, we can view the return $G(\tau)$ as a weighting factor that scales the log-probability of the trajectory. 
- Although the full-return expression above is already exact and unbiased, we can reduce the variance of its Monte Carlo estimate using **causality**: an action $a_t$ taken at time $t$ cannot affect rewards received at earlier time steps $k < t$. Formally, for $k < t$, $\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(s_k, a_k)] = 0$ (since $\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_0, a_0, \dots, s_t] = 0$), so past rewards contribute nothing in expectation while adding unnecessary noise to finite-sample estimates.
- Dropping the $k < t$ terms yields an equivalent, lower-variance form using the **reward-to-go** from time step $t$ onwards (keeping the $\gamma^k = \gamma^t \gamma^{k-t}$ discounting exact for $J(\theta)$):

$$
  \nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{k=t}^{T} \gamma^{k} R(s_{k}, a_{k}) \right].
$$


## Key Takeways: 

- The Policy Gradient Theorem provides a way to compute the gradient of the expected return with respect to the policy parameters without requiring a model of the environment. This is because the equations gives us a way to compute the gradient of the expected return using only the policy and the observed trajectories.