# Shortcomings of Vanilla REINFORCE

While REINFORCE provides an unbiased Monte Carlo estimate of the policy gradient $\nabla_\theta J(\theta)$, it suffers from several practical limitations that make training slow and unstable on environments like `LunarLander-v3`.

---

## 1. Which Quantity Has High Variance?

The quantity that suffers from high variance is the **Monte Carlo policy gradient estimator** itself:

$$
\hat{g} = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i} \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)}) \, G_t^{(i)},
$$

where $G_t^{(i)} = \sum_{k=t}^{T_i} \gamma^{k-t} r_k^{(i)}$ is the sampled discounted return (reward-to-go) from timestep $t$, or in the simplest form, the total trajectory return $G(\tau^{(i)})$.

### Why Does $\hat{g}$ Have High Variance?

Each term in the estimator is the product of two random quantities: the **score function** $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ and the **Monte Carlo return** $G_t$.

1. **Return variance compounds over the horizon $T$:**
   $G_t$ sums stochastic rewards over all future timesteps $t, t+1, \dots, T$. Its variance grows with the remaining horizon because it accumulates randomness from:
   - **Policy stochasticity:** all future actions $a_{t+1}, \dots, a_T \sim \pi_\theta(\cdot \mid s_k)$.
   - **Environment stochasticity:** initial state $s_0$ (landing pad terrain, initial velocity/angle in `LunarLander-v3`) and transition dynamics $P(s_{t+1} \mid s_t, a_t)$.

   Even if action $a_t$ was optimal, unlucky future actions or transitions can make $G_t$ strongly negative, and vice versa.

2. **Variance scales with $\mathbb{E}[G_t^2]$ (the non-centering problem):**
   Because $\mathbb{E}_{a_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = 0$, adding any state-dependent constant (baseline) $b(s_t)$ to $G_t$ leaves the expected gradient unchanged:

   $$
   \mathbb{E}_{a_t \sim \pi_\theta}\left[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot b(s_t)\right] = b(s_t) \sum_a \nabla_\theta \pi_\theta(a \mid s_t) = b(s_t) \nabla_\theta (1) = 0.
   $$

   However, the **variance** of the estimator depends on the second moment $\mathbb{E}[G_t^2]$, not just $\text{Var}(G_t)$:

   $$
   \text{Var}\!\left(\nabla_\theta \log \pi_\theta(a_t \mid s_t) \, G_t\right)
   = \mathbb{E}\!\left[\|\nabla_\theta \log \pi_\theta(a_t \mid s_t)\|_2^2 \, G_t^2\right] - \|\nabla_\theta J(\theta)\|_2^2.
   $$

   If returns are shifted away from zero (for example, $G_t \in [-100, -20]$ or $[+100, +200]$), $G_t^2$ is large even when the difference between a good action and a bad action is small. Every sampled action gets pushed in proportion to its raw return rather than how much *better or worse* it was than expected.

3. **Score function amplification for rare actions:**
   Since $\nabla_\theta \log \pi_\theta(a_t \mid s_t) = \frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}$, whenever a low-probability action happens to be sampled ($\pi_\theta(a_t \mid s_t)$ small), the $1/\pi_\theta(a_t \mid s_t)$ factor amplifies any noise in $G_t$.

---

## 2. Why High Variance Becomes an Issue in Training

- **Conflicting gradient directions:** Single-episode gradient estimates $\hat{g}_i$ frequently point in completely different—or even *opposite*—directions from the true expected gradient $\nabla_\theta J(\theta)$.
- **Slow, noisy convergence & policy collapse:** Conflicting updates cause the policy parameters $\theta$ to oscillate. A single noisy update with a large return spike can push $\pi_\theta$ into a bad region from which it takes hundreds of episodes to recover.
- **Forced small learning rates or large batches:** To prevent divergence, vanilla REINFORCE requires small learning rates $\alpha$ or averaging gradients over many episodes (`UPDATE_POLICY_EVERY = 4` or `16`), which directly hurts learning speed.

---

## 3. Empirical Variance on `LunarLander-v3`

To see this concretely, we froze a mid-training `ActorMLP` policy on `LunarLander-v3` and rolled out $N = 100$ episodes under that exact same policy.

### A. Return Variance ($G(\tau)$ and $G_t$)

Across the 100 fixed-policy episodes, episode returns had **mean $-27.70$** and **standard deviation $59.92$** (ranging from $-289.17$ to $+54.41$), with an average episode length of $277.4$ steps.

![Episode Return and Reward-to-Go Variance](images/reinforce_return_variance.png)

- **Left:** Even with a fixed policy, `LunarLander-v3` returns span a wide range due to stochastic initial states and sampled actions.
- **Right:** Reward-to-go $G_t$ has both a large $\pm 1\sigma$ spread and a non-zero mean (e.g., drifting around $-35$ around $t=150$). Subtracting a learned state-value baseline $V(s_t)$ centers the weighting term around $0$ and tightens the spread.

### B. Gradient Estimator Variance ($\hat{g}$)

Using the same 100 fixed-policy episodes, we compared single-episode gradient vectors $\hat{g}_i$ across four weighting schemes:

| Estimator | Weighting Term | Total Gradient Variance $\sum_j \text{Var}(\hat{g}_{i,j})$ | Mean Cosine Sim. $\cos(\hat{g}_i, \bar{g})$ | Episodes Pointing Wrong Way ($\cos < 0$) |
| :--- | :--- | :---: | :---: | :---: |
| **Total Return** | $G(\tau)$ | $15.87$ | $0.067$ | **44.0%** |
| **Reward-to-Go** | $G_t$ | $137.62$ | $0.181$ | **35.0%** |
| **Global Normalization** | $(G_t - \mu_G)/\sigma_G$ | $0.08^*$ | $0.187$ | **33.0%** |
| **Value Baseline** | $G_t - V(s_t)$ | $74.59$ | **$0.249$** | **30.0%** |

> $^*$ **Note on Global Normalization:** `REINFORCEAgent.update_policy()` normalizes returns across the collected batch via `(discounted_returns - mean) / (std + 1e-8)`. Dividing by $\sigma_G$ shrinks the *magnitude* of the gradient vector (hence the $0.08$ raw variance), **not** its directional noise: the mean cosine similarity ($0.187$ vs. $0.181$) and fraction of wrong-direction episodes ($33\%$ vs. $35\%$) are nearly identical to unnormalized $G_t$. Because it subtracts a single global constant $\mu_G$ rather than a state-dependent $V(s_t)$, it cannot distinguish a good action in a bad state from a bad action in a good state.

![Policy Gradient Variance Across Estimators](images/reinforce_gradient_variance.png)

- With **Total Return $G(\tau)$**, **44% of single-episode gradients have negative cosine similarity** with the 100-episode mean gradient $\bar{g}$—meaning nearly half the updates pull the policy *away* from the true ascent direction.
- Switching to **Reward-to-Go $G_t$** removes past-reward noise, and subtracting a **State-Value Baseline $V(s_t)$** nearly halves the raw gradient variance ($137.62 \to 74.59$) while raising gradient alignment.

### C. Effect on Training Curves

![LunarLander-v3 Training Noise](images/reinforce_training_noise.png)

- Updating after every episode (`UPDATE_POLICY_EVERY = 1`) produces large update-to-update spikes in gradient norm $\|\hat{g}\|_2$ and oscillating 50-episode moving averages.
- Increasing the batch size (`UPDATE_POLICY_EVERY = 4` or `16`) smooths the gradient norm by averaging out episode-to-episode variance, at the cost of performing fewer policy updates per environment step.

---

## 4. Other Shortcomings of Vanilla REINFORCE

Beyond high gradient variance, vanilla REINFORCE has three structural weaknesses that motivate Actor-Critic, TRPO, and PPO:

1. **Poor Sample Efficiency (On-Policy & Episodic):**
   - **No bootstrapping:** Because $G_t$ is a full Monte Carlo return, the agent must wait until the episode terminates or truncates before computing a single update.
   - **No data reuse:** Each trajectory can only be used for one gradient step under the current policy $\pi_\theta$, after which it must be discarded.

2. **Credit Assignment Problem:**
   - Even with reward-to-go $G_t$, an action $a_t$ early in a `LunarLander-v3` episode is credited for the final $+100$ landing or $-100$ crash hundreds of steps later, even if that outcome was mostly determined by later engine firings.
   - This is resolved by **Advantage functions** $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$ and **Generalized Advantage Estimation (GAE)**, which trade a small amount of bias for massive variance reduction.

3. **Unconstrained Policy Updates (Step-Size Sensitivity):**
   - A fixed step size $\alpha$ in *parameter space* ($\theta \leftarrow \theta + \alpha \hat{g}$) can cause arbitrarily large changes in *policy space* ($\pi_\theta(\cdot \mid s)$).
   - Combined with high-variance gradients, a single bad update can collapse the policy's action distribution. **TRPO** and **PPO** address this by constraining policy changes via KL divergence or a clipped surrogate objective.
