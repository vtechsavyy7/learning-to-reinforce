# Monte Carlo Methods:

- Monte Carlo methods are a class of algorithms that rely on repeated random sampling to obtain numerical results, often used for estimating value functions and optimizing policies in reinforcement learning.

- They are particularly useful when an explicit model of the environment is not available or is difficult to obtain, but sample trajectories can be generated. These are cases when it is difficult to characterize the state transition dynamics $P(s'|s,a)$ or the reward function $R(s,a)$ explicitly.

- Monte Carlo methods work by using sample episodes to estimate the value functions for states or state-action pairs, which are then in turn used to improve the policy. 

- The part of estimating the value function from sample episodes is referred to as **Monte Carlo Prediction**, while the part of improving the policy based on these estimates is referred to as **Monte Carlo Control**.

## Monte Carlo Prediction

- We begin by considering the task of estimating the action-value function for a given policy $Q^\pi (s, a)$ using sample episode trajectories.

- The most basic approach is to keep track of all the returns observed from each state-action pair and then estimate the action-value function as the average of these returns. Mathematically, for a state-action pair $(s, a)$, if we have observed returns $G_1, G_2, \dots, G_n$, the estimate is given by:

$$
Q(s, a) \approx \frac{1}{n} \sum_{i=1}^{n} G_i
$$

- One thing to keep in mind is that in a single episode, a state-action pair may be visited multiple times. The first-visit Monte Carlo method only considers the return following the first occurrence of the state-action pair in the episode, ignoring subsequent visits within the same episode.

- The algorithm for first-visit Monte Carlo prediction is given in Algorithm 1 below: 

$$
\begin{array}{l}
\hline
\textbf{Algorithm 1: First-Visit Monte Carlo Prediction} \\
\hline
\textbf{Input: } \text{policy } \pi, \text{ number of episodes } N \\
\textbf{Initialize: } V(s) \in \mathbb{R} \text{ arbitrarily, } \forall s \in \mathcal{S} \\
\phantom{\textbf{Initialize: }} \text{Returns}(s) \leftarrow [\ ] \text{ (empty list)}, \forall s \in \mathcal{S} \\[4pt]
\textbf{for } \text{episode} = 1 \textbf{ to } N \textbf{ do} \\
\quad \text{Generate an episode following } \pi: \; s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_{T-1}, a_{T-1}, r_T, s_T \\
\quad G \leftarrow 0 \\
\quad \textbf{for } t = T - 1, T - 2, \dots, 0 \textbf{ do} \\
\quad \quad G \leftarrow \gamma G + r_{t+1} \\
\quad \quad \textbf{unless } s_t \text{ appears in } s_0, s_1, \dots, s_{t-1} \textbf{ do} \\
\quad \quad \quad \text{Append } G \text{ to } \text{Returns}(s_t) \\
\quad \quad \quad V(s_t) \leftarrow \text{average}\big(\text{Returns}(s_t)\big) \\
\quad \quad \textbf{end unless} \\
\quad \textbf{end for} \\
\textbf{end for} \\
\hline
\end{array}
$$

- **Convergence:** As the number of episodes increases, the first-visit Monte Carlo estimate of the action-value function converges to the true action-value function for the given policy, assuming all state-action pairs are visited infinitely often. Convergence is guaranteed under the law of large numbers, as the estimate is essentially an average of returns observed from each state-action pair.


## The exploration problem: 

- One issue that can arise in Monte Carlo prediction is the exploration problem. If the policy $\pi$ does not explore all state-action pairs sufficiently, some pairs may never be visited, leading to inaccurate estimates of the action-value function. 

- This is particularly problematic for deterministic policies that may consistently avoid certain actions, preventing the algorithm from learning their true value.

- The approaches to address the exploration problem broadly fall into two categories:
  1. **On-Policy Methods:** These methods ensure sufficient exploration by modifying the policy being evaluated to include some level of randomness, such as $\epsilon$-greedy policies.
  2. **Off-Policy Methods:** These methods allow learning about a target policy while following a different behavior policy that ensures adequate exploration of the state-action space.

## On-Policy Methods (To revisit)

- The $\epsilon$-greedy strategy is a common approach to ensure sufficient exploration in on-policy methods. Under this strategy, the agent selects the action with the highest estimated value with probability $1 - \epsilon$, and selects a random action with probability $\epsilon$. This ensures that all actions are explored with non-zero probability, preventing the agent from getting stuck in suboptimal behavior due to insufficient exploration.

- TODO: Does the convergence guarantee still hold when using an $\epsilon$-greedy policy for exploration? Can this be proved. See section 5.4 of Sutton-Barto. They show how the policy improvement theorem holds for $\epsilon$-greedy policies, which implies that the convergence guarantee can still be maintained under sufficient exploration.

- One optimization we make to the algorithm is to maintain a running average of returns for each state-action pair, rather than storing all individual returns. This reduces memory usage and allows for efficient updates since a summation over all past returns is not required; instead, we only need to update the accumulated return and count for each state-action pair.


- The algorithm for on-policy first-visit Monte Carlo Control using an $\epsilon$-greedy policy for exploration is outlined below: 

$$
\begin{array}{l}
\hline
\textbf{Algorithm 2: First-Visit On-Policy Monte Carlo Control} \\
\hline
\textbf{Input: } \text{policy } \pi, \text{ number of episodes } N \\
\textbf{Initialize } Q(s, a) \text{ arbitrarily for all } s \in \mathcal{S}, a \in \mathcal{A}(s) \\
\textbf{Initialize } \pi(s) \text{ to be any } \epsilon\text{ -soft policy} \\ \\
\textbf{for } \text{episode} = 1 \textbf{ to } N \textbf{ do} \\
\quad \text{Generate an episode using policy } \pi: s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T \\
\quad G = 0 \\
\quad \textbf{for } t = T-1, T-2, \dots, 0: \\
\quad \quad G \leftarrow \gamma G + r_{t+1} \\
\quad \quad \text{if } (s_t, a_t) \text{ is the first occurrence in the episode:} \\
\quad \quad \quad N(s_t, a_t) = N(s_t, a_t) + 1 \\
\quad \quad \quad Q(s_t, a_t) = Q(s_t, a_t) + \frac{G - Q(s_t, a_t)}{N(s_t, a_t)} \\
\quad \quad \quad a^* \leftarrow \arg\max_a Q(s_t, a) \\
\quad \quad \quad \text{For all } a \in \mathcal{A}(s_t): \\
\quad \quad \quad \quad \pi(s_t, a) = \begin{cases}
1 - \epsilon + \frac{\epsilon}{|\mathcal{A}(s_t)|}, & \text{if } a = a^* \\
\frac{\epsilon}{|\mathcal{A}(s_t)|}, & \text{otherwise}
\end{cases} \\
\end{array}
$$

## Off-Policy Methods (TODO)

- The central dilema of reinforcement learning is: **Exploration vs Exploitation**.

- One of the main drawbacks of on-policy methods is that they require the agent to follow the same policy that it is trying to improve, which can limit exploration and slow down learning.

- A natural question arises: Can we learn about an optimal policy while following a different policy that encourages exploration? This leads us to off-policy methods, where the behavior policy used to generate episodes is different from the target policy we aim to improve.

### **Problem Formulation:** 
  - Denote the behavior policy by $b$ and the target policy by $\pi$. 
  - The goal is to estimate the action-value function $Q^\pi(s, a)$ for the target policy $\pi$ using episodes generated by the behavior policy $b$.

### **Assumptions:** 
  - The behavior policy $b$ must have non-zero probability for all actions that the target policy $\pi$ might take in any state. This is known as the **coverage assumption** and ensures that all state-action pairs relevant to the target policy are explored sufficiently. Mathematically, 
  
  $$
  b(a|s) > 0 \quad \text{for all } s \in \mathcal{S} \text{ and } a \text{ for which } \pi(a|s) > 0.
  $$
  - The episodes generated under the behavior policy $b$ are assumed to be independent and identically distributed (i.i.d.), which is necessary for the application of importance sampling techniques.

### **Importance Sampling Technique:** 
  - Importance sampling is a technique used to estimate expected values under one distribution using samples generated from a different distribution.
  - Suppose we have a continuous probability distribution $p(x)$ and we want to estimate the expected value of a function $f(x)$ under this distribution:

$$
\mathbb{E}_{x \sim p}[f(x)] = \int_x p(x) f(x) dx
$$

 - But it is tough to draw samples directly from $p(x)$. Now suppose we have a different distribution $q(x)$ from which we can easily draw samples, and $q(x) > 0$ whenever $p(x) f(x) \neq 0$. We can rewrite the expectation as:

$$
\begin{aligned}
\mathbb{E}_{x \sim p}[f(x)] &= \int_x q(x) \frac{p(x)}{q(x)} f(x) dx \\
                            &= \mathbb{E}_{x \sim q}\left[\frac{p(x)}{q(x)} f(x)\right] \\
                            &\approx \frac{1}{N} \sum_{i=1}^N \frac{p(x_i)}{q(x_i)} f(x_i), \quad x_i \sim q(x)
\end{aligned}
$$

- Thus, by drawing samples from the behavior policy $b$ and weighting them appropriately using the ratio $\frac{p(x)}{q(x)}$, we can obtain an unbiased estimate of the expected value of $f(x)$ under the target distribution $p(x)$. This is the core idea behind off-policy Monte Carlo methods using importance sampling.

### **Importance Sampling for Off-Policy Monte Carlo Prediction:**

- In the case of Monte Carlo prediction for reinforcement learning, we are interested in estimating the action-value function $Q^\pi(s, a)$ for the target policy $\pi$ using episodes generated by the behavior policy $b$.

- The action-value function $Q^\pi(s, a)$ can be approximated using samples of the return $G_t$ generated by the target policy $\pi$. 

- But since we're generating episodes under the behavior policy $b$ rather than the target policy $\pi$, we instead have samples of the returns under $b$. To correct for this discrepancy, we use importance sampling technique. 

- Consider a given starting state $s_t$. The probability of the subsequent state-action trajectory $\tau = (s_t, a_t, s_{t+1}, a_{t+1}, \dots, s_T, a_T)$ under the target policy $\pi$ is:

$$
P(\tau|\pi) = \prod_{t=0}^{T} \pi(a_t|s_t) P(s_{t+1}|s_t, a_t)
$$

- Similarly, the probability of the same trajectory under the behavior policy $b$ is:

$$
P(\tau|b) = \prod_{t=0}^{T} b(a_t|s_t) P(s_{t+1}|s_t, a_t)
$$

- The importance sampling ratio for the trajectory $\tau$ is then given by:

$$
\rho(\tau) = \frac{P(\tau|\pi)}{P(\tau|b)} = \prod_{t=0}^{T} \frac{\pi(a_t|s_t)}{b(a_t|s_t)}
$$

- Notice that the state transition probabilities $P(s_{t+1}|s_t, a_t)$ cancel out in the importance sampling ratio, leaving only the ratio of the target and behavior policy probabilities. This is why the importance sampling ratio depends solely on the policies and not on the environment dynamics.

- Using this importance sampling ratio, we can obtain an unbiased estimate of the expected return under the target policy $\pi$ from episodes generated by the behavior policy $b$. Specifically, for a trajectory $\tau$ with return $G(\tau)$, the weighted return is given by:

$$
\hat{G}(\tau) = \rho(\tau) G(\tau)
$$

- The estimate of the action-value function $Q^\pi(s, a)$ can then be computed as the average of these weighted returns for all trajectories starting from the state-action pair $(s, a)$.

$$
Q^\pi(s, a) \approx \frac{1}{N} \sum_{i=1}^{N} \rho(\tau_i) G(\tau_i), \quad \tau_i \text{ starts from } (s, a)
$$

### Oridinary Importance Sampling




