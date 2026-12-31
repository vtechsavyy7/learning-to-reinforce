# Fundamentals of Reinforcement Learning

Reinforcement learning (RL) is a type of machine learning where an agent learns to make decisions by interacting with an environment. The agent receives feedback in the form of rewards and aims to maximize the cumulative reward over time.

## Problem Formulation

In reinforcement learning, the problem is typically formulated as a Markov Decision Process (MDP), which consists of:

- A set of states $S$ representing all possible situations the agent can encounter.
- A set of actions $A$ available to the agent.
- A transition function $P(s'|s, a)$ defining the probability of reaching state $s'$ from state $s$ after taking action $a$.
- A reward function $R(s, a)$ specifying the immediate reward received after taking action $a$ in state $s$.
- A discount factor $\gamma \in [0, 1]$ that determines the importance of future rewards.