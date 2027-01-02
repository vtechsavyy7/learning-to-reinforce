from common.utils import SAR, SA, MonteCarloType
import numpy as np

class OffPolicyMonteCarloAgent:
    """
    Off-Policy Monte Carlo Agent for Reinforcement Learning.
    
    This agent uses Monte Carlo methods to learn the action-value function for a target policy
    while following a different behavior policy to generate episodes (hence off-policy).
    It supports both first-visit and every-visit Monte Carlo updates.
    """

    def __init__(self, behavior_policy, num_states, num_actions, gamma :float, epsilon: float = 0.1, mc_type: MonteCarloType = MonteCarloType.FIRST_VISIT):
        """Initialize the off-policy Monte Carlo predictor.
        
        Args:
            behavior_policy (callable): the behavior policy to generate episodes
            num_states (int): the number of states in the environment
            num_actions (int): the number of actions in the environment
            gamma (float): the discount factor
            mc_type (MonteCarloType): the type of Monte Carlo algorithm to use
            epsilon (float): the epsilon value for the epsilon-greedy target policy
        """
        self.behavior_policy = behavior_policy
        self.num_states = num_states
        self.num_actions = num_actions
        self.gamma = gamma
        self.mc_type = mc_type
        self.epsilon = epsilon

        # Initialize the target policy and action-value function for all state-action pairs as numpy arrays
        self.target_policy = np.ones((num_states, num_actions)) / num_actions   # initialize the policy to be uniform for all state-action pairs
        self.action_value_func = np.zeros((num_states, num_actions))     # initialize the action-value function to be zero (arbitrary) for all state-action pairs  

        # Initialize the cumulative importance sampling ratios for the current episode. 
        # *Note*: This is only needed for weighted importance sampling.
        self.cumulative_importance_sampling_ratios: dict[SA, float] = {}

        # Initialize the list to store the state-action-reward tuples for the current episode
        self.sars : list[SAR] = []

        # Dictionary to store the first occurrence of each state-action pair in the current episode
        self.state_action_to_first_occurence: dict[SA, int] = {}

        # Step counter for the current episode
        self.step_count = 0

    
    def step(self, state, action, reward):
        """Store a step in the current episode.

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
        """Select an action: 
             - Use behavior policy during training (is_eval=False).
             - Use target policy when evaluating the policy (is_eval=True).
        
        Args:
            state: The current state.

        Returns:
            The action selected according to the policy.
        """
        if is_eval:
            return np.argmax(self.target_policy[state])
        else:
            return np.random.choice(self.num_actions, p=self.behavior_policy[state])

    def reset_memory(self):
        self.sars = []
        self.step_count = 0
        self.state_action_to_first_occurence = {}

    def update(self):
        """Update the action-value function and the target policy based on the episode."""
        G = 0.0
        W = 1.0
        for t in reversed(range(self.step_count)):
            sar = self.sars[t]
            # Compute the return G for this time step
            G = self.gamma * G + sar.reward

            # Check if this is the first occurrence of the state-action pair in the episode
            sa = SA(sar.state, sar.action)
            if self.mc_type == MonteCarloType.FIRST_VISIT and self.state_action_to_first_occurence.get(sa, t) != t:
                # Compute the importance sampling ratio for this time step
                rho = self.target_policy[sar.state, sar.action] / self.behavior_policy[sar.state, sar.action]
                W *= rho
                continue

            # If this state-action pair has not been encountered before in this episode, 
            # initialize its accumulated importance sampling ratio
            if sa not in self.cumulative_importance_sampling_ratios:
                self.cumulative_importance_sampling_ratios[sa] = 0.0  # initialize the cumulative importance sampling ratio for this state-action pair
            
            # Add the current importance sampling ratio to the cumulative importance sampling ratio for this state-action pair
            self.cumulative_importance_sampling_ratios[sa] += W

            # Update the action-value function for this state-action pair based on the episode return and the
            # accumulated importance sampling ratio for this state-action pair.
            self.action_value_func[sa.state, sa.action] = self.action_value_func[sa.state, sa.action] + (W / self.cumulative_importance_sampling_ratios[sa]) * (G - self.action_value_func[sa.state, sa.action])

            # Compute the importance sampling ratio for this time step
            rho = self.target_policy[sar.state, sar.action] / self.behavior_policy[sar.state, sar.action]
            W *= rho

            # Update the target policy to be epsilon-greedy with respect to the current action-value function
            best_action = np.argmax(self.action_value_func[sa.state])
            for a in range(self.num_actions):
                if a == best_action:
                    self.target_policy[sa.state, a] = 1 - self.epsilon + self.epsilon / self.num_actions
                else:
                    self.target_policy[sa.state, a] = self.epsilon / self.num_actions
        