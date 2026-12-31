# Asynchronous Actor-Critic (A3C) Algorithm

## Resources

- [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783)
    - The original paper introducing the A3C algorithm.
- [Gymanisum - Training A2C in Vectorized Environments](https://gymnasium.farama.org/v1.1.1/tutorials/gymnasium_basics/vector_envs_tutorial/)


## Overview

- In this framework, multiple agents (workers) interact with their own copies of the environment in parallel, each maintaining its own policy and value networks.
- The agents asynchronously update a shared global network, which stabilizes training and improves exploration efficiency.
- Each worker computes gradients based on its own experience and applies them to the global network, allowing for more diverse updates and faster learning.
- The asynchronous nature of the updates helps to decorrelate the experiences, reducing the variance of the gradient estimates and improving training stability.

## How A3C differs from the A2C implemented so far

| | A2C (current notebook) | A3C |
|---|---|---|
| Environments | One environment, one agent | $K$ workers, each with its own environment copy |
| Networks | One actor and one critic | One **global** actor-critic plus a **local** copy per worker |
| Updates | The agent computes and applies its own gradients | Workers compute gradients locally and apply them to the global network |
| Synchronization | None needed | Each worker re-copies the global weights before every rollout |
| Hardware | CPU or GPU | Designed for multi-core CPU (small networks) |

Two details of the paper to keep in mind:

- Workers apply their gradients **without locking** (Hogwild-style), so a worker may overwrite another worker's update. This is accepted as noise.
- The optimizer statistics (e.g., RMSprop's running average of squared gradients) are **shared** across workers, which the paper found to be the most robust choice.

## Steps to implement

1. **Merge the actor and critic into one `ActorCritic` module.**
   - One module with a shared torso and two heads (policy logits and state value) makes copying weights and sharing gradients simple. Separate networks are also fine; the steps below then apply to both.
   - Have the policy head return logits and build `Categorical(logits=...)` for numerical stability.
2. **Create the global network in shared memory.**
   - Call `global_net.share_memory()` so every worker process sees the same parameter tensors.
   - Set `torch.set_num_threads(1)` in each worker, otherwise the processes compete for CPU cores.
3. **Create a shared optimizer.**
   - Build a single optimizer over the **global** parameters (RMSprop as in the paper, or Adam) and make its state tensors shared as well (e.g., `share_memory_()` on each state tensor). Without this, every worker would keep private optimizer statistics.
4. **Write a `Worker` process.** Each worker owns:
   - its own environment (`gym.make(...)`, seeded differently, e.g., `seed + worker_id`);
   - a local `ActorCritic` network with the same architecture as the global network;
   - a rollout buffer (log-probs, values, rewards, dones, entropies) holding up to $t_{\max}$ steps.
5. **Implement the worker's loop** (see the pseudo-code below):
   1. Copy the global weights into the local network.
   2. Roll out up to $t_{\max}$ steps (or until the episode ends) with the local policy.
   3. Compute bootstrapped $n$-step returns backward, starting from $V(s_{t_{\max}})$, or from $0$ if the episode terminated. Reuse your existing `compute_discounted_returns`, but treat time-limit truncation differently from true termination: bootstrap from $V(s)$ on truncation.
   4. Compute the A2C loss (policy + value + entropy) on the local network.
   5. Call `backward()` on the **local** loss and clip the gradient norm.
   6. Copy each local gradient onto the corresponding global parameter's `.grad` and call the shared optimizer's `step()`.
   7. Repeat.
6. **Log from the workers.**
   - Send finished-episode scores to the main process through a `torch.multiprocessing.Queue` (or a shared counter plus a lock) and log to W&B from the main process only. Do not call `wandb.log` from several workers.
   - Track a global episode counter in shared memory so the stopping criterion is shared.
7. **Launch and join.**
   - Use `torch.multiprocessing` with the `spawn` start method (required if CUDA or Jupyter is involved). Define the worker function in a `.py` module (not in the notebook), since spawned processes must import it.
   - Start $K$ workers (e.g., 4 to the number of physical cores) and `join()` them.
8. **Evaluate and checkpoint.**
   - After training, evaluate the **global** network greedily or by sampling, and save its `state_dict` to `checkpoints/`.
9. **Validate against your A2C baseline.**
   - Compare score versus total environment steps (not wall-clock or episodes), and also versus wall-clock time. A3C should reach a similar score in less wall-clock time but is not necessarily more sample-efficient.
   - Try $K = 1$ first. It should behave like your A2C, which is a good correctness check.
10. **Common pitfalls.**
    - Forgetting to re-sync local weights from the global network at the start of every rollout.
    - Calling `.grad = ...` on global parameters without detaching or cloning the local gradients.
    - Each worker creating its own optimizer (private statistics).
    - Too many threads per process, which slows everything down.
    - Logging or rendering from worker processes.
    - Using the same random seed in every worker, which makes them collect identical experience.

## Pseudo-code

**Hyperparameters:** number of workers $K$, rollout length $t_{\max}$, discount $\gamma$, entropy coefficient $\beta$, value-loss coefficient $c_v$, learning rate $\alpha$, maximum total steps $T_{\max}$.

**Shared (global):** parameters $\theta$ (actor) and $\theta_v$ (critic), shared optimizer state, and step counter $T \leftarrow 0$.

---

**Algorithm: A3C, pseudo-code for each worker thread/process (run $K$ of them in parallel)**

1. Initialize the local environment, the local networks $\theta' , \theta_v'$ and the state $s \leftarrow$ `env.reset()`.
2. **repeat**
    1. Reset the local gradients: $d\theta \leftarrow 0$, $d\theta_v \leftarrow 0$.
    2. Synchronize the local parameters: $\theta' \leftarrow \theta$, $\theta_v' \leftarrow \theta_v$.
    3. $t_{\text{start}} \leftarrow t$
    4. **repeat** (collect a rollout)
        1. Sample $a_t \sim \pi(\cdot \mid s_t; \theta')$.
        2. Execute $a_t$; observe $r_t$, $s_{t+1}$, and the flags `terminated` and `truncated`.
        3. Store $(s_t, a_t, r_t)$ and set $t \leftarrow t + 1$; $T \leftarrow T + 1$ (shared counter).
        4. $s \leftarrow s_{t+1}$.
    5. **until** `terminated` or `truncated` or $t - t_{\text{start}} = t_{\max}$
    6. Bootstrap value:
        - $R \leftarrow 0$ if `terminated` (a true terminal state),
        - $R \leftarrow V(s_t; \theta_v')$ otherwise (including time-limit truncation and a rollout cut at $t_{\max}$).
    7. **for** $i \in \{t - 1, \dots, t_{\text{start}}\}$ **do**
        1. $R \leftarrow r_i + \gamma R$
        2. Advantage: $A_i \leftarrow R - V(s_i; \theta_v')$
        3. Accumulate the actor gradient (including the entropy bonus):
        $$
        d\theta \leftarrow d\theta + \nabla_{\theta'} \log \pi(a_i \mid s_i; \theta') \, A_i + \beta \, \nabla_{\theta'} H\big(\pi(\cdot \mid s_i; \theta')\big)
        $$
        4. Accumulate the critic gradient:
        $$
        d\theta_v \leftarrow d\theta_v + c_v \, \nabla_{\theta_v'} \big(R - V(s_i; \theta_v')\big)^2
        $$
        (here $A_i$ is treated as a constant in the actor term, i.e., `advantage.detach()`).
    8. Clip the gradient norm of $d\theta$ and $d\theta_v$.
    9. **Asynchronous update:** apply $d\theta$, $d\theta_v$ to the **global** parameters $\theta$, $\theta_v$ using the shared optimizer (no locks).
    10. **If** the episode ended: report the episode score to the main process and set $s \leftarrow$ `env.reset()`.
3. **until** $T > T_{\max}$

---

**Main process**

1. Create the global actor-critic and the shared optimizer; move their tensors to shared memory.
2. Launch $K$ workers (each with a different seed) and a score queue.
3. Read scores from the queue and log them (W&B, moving average).
4. Join the workers, evaluate the global network, and save the checkpoint.

### Note on the loss

Per rollout, the quantity minimized (equivalent to the gradients above) is

$$
\mathcal{L} = -\frac{1}{n}\sum_{i} \log \pi(a_i \mid s_i)\, \text{sg}[A_i] \;+\; c_v \,\frac{1}{n}\sum_i A_i^2 \;-\; \beta \,\frac{1}{n}\sum_i H\big(\pi(\cdot \mid s_i)\big),
$$

where $\text{sg}[\cdot]$ denotes stop-gradient and $n$ is the rollout length. This is the same loss your A2C agent already uses, so most of the existing `a2c_agent.py` can be reused inside the worker.


