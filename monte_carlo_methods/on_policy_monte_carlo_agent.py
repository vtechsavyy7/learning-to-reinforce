import numpy as np
from common.utils import SAR, SA, MonteCarloType


class OnPolicyMonteCarloAgent:
    """ 
    On-Policy Monte Carlo Agent for Reinforcement Learning.

    This agent uses Monte Carlo methods to learn the action-value function and improve its policy.
    The policy generating the episodes and the policy being improved are the same (hence on-policy).
    It supports both first-visit and every-visit Monte Carlo updates.
    """
    def __init__(self, num_states, num_actions, gamma :float, epsilon: float, mc_type: MonteCarloType = MonteCarloType.FIRST_VISIT):

        self.gamma = gamma
        self.epsilon = epsilon
        self.mc_type = mc_type
        self.num_states = num_states
        self.num_actions = num_actions

        # Initialize the policy and action-value function for all state-action pairs as numpy arrays
        self.policy = np.ones((num_states, num_actions)) / num_actions   # initialize the policy to be uniform for all state-action pairs
        self.action_value_func = np.zeros((num_states, num_actions))     # initialize the action-value function to be zero for all state-action pairs

        # Initialize the returns dictionary
        # Create a dictionary that stores the cumulative return and count of visits for each state-action pair
        # This makes it easy to compute the average return for each state-action pair without storing all individual returns.
        self.returns: dict[SA, tuple[float, int]] = {}   

        # Initialize the list to store the state-action-reward tuples for the current episode
        self.sars : list[SAR] = []

        # Dictionary to store the first occurrence of each state-action pair in the current episode
        self.state_action_to_first_occurence: dict[SA, int] = {}

        # Step counter for the current episode
        self.step_count = 0

    def reset_memory(self):
        self.sars = []
        self.step_count = 0
        self.state_action_to_first_occurence = {}

    def step(self, state, action, reward):
        """Record a step in the current episode.
        
        Args:
            state: The current state.
            action: The action taken in the current state.
            reward: The reward received after taking the action.
        """
        self.sars.append(SAR(state, action, reward))
        sa = SA(state, action)
        if sa not in self.state_action_to_first_occurence:
            self.state_action_to_first_occurence[sa] = self.step_count
        self.step_count += 1

    def select_action(self, state, is_eval: bool = False):
        """Select an action based on the current policy for the given state.

        Args:
            state: The current state.

        Returns:
            The action selected according to the current policy.
        """
        if is_eval:
            return np.argmax(self.policy[state])
        else:
            return np.random.choice(self.num_actions, p=self.policy[state])

    def update(self):
        """Update the action-value function and policy based on the episode."""
        G = 0
        for t in reversed(range(self.step_count)):
            sar = self.sars[t]
            # Compute the return G for this time step
            G = self.gamma * G + sar.reward

            # Check if this is the first occurrence of the state-action pair in the episode
            sa = SA(sar.state, sar.action)
            if self.mc_type == MonteCarloType.FIRST_VISIT and self.state_action_to_first_occurence.get(sa, t) != t:
                continue

            # If this state-action pair has not been encountered before in this episode, 
            # initialize its accumulated return and count
            if sa not in self.returns:
                self.returns[sa] = (0.0, 0)  # (accumulated_return for this state-action pair, count of visits)
            
            # Update the accumulated return for this state-action pair and average them to get the new action-value estimate
            # **NOTE**: The accumulated return for the state-action pair is across visits, not just the current episode.
            #           The return G on the other hand is the return for the current episode starting from this time step.
            accumulated_return, count = self.returns[sa]
            accumulated_return += G
            count += 1
            self.returns[sa] = (accumulated_return, count)

            # Update the action-value function for this state-action pair based on the accumulated return and count.
            self.action_value_func[sa.state, sa.action] = accumulated_return / count

            # Update the policy to be epsilon-soft with respect to the current action-value function
            best_action = np.argmax(self.action_value_func[sa.state])
            for a in range(self.num_actions):
                if a == best_action:
                    self.policy[sa.state, a] = 1 - self.epsilon + self.epsilon / self.num_actions
                else:
                    self.policy[sa.state, a] = self.epsilon / self.num_actions
