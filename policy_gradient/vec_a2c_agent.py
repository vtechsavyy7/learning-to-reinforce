# A class to represent an agent that uses Vectorized Advantage Actor-Critic (A2C) algorithm to learn a policy for an environment. 

# - The agent uses a neural network to represent the policy, which takes in the state of the environment 
# and outputs a probability distribution over the possible actions. 
# - The agent also uses a neural network to estimate the value function for the current state,
#    which is used as a baseline to reduce the variance of the policy gradient updates.
# - The critic network uses bootstrapping to estimate the value of the next state, 
#   which allows the agent to learn from incomplete episodes and improve sample efficiency.
# - The agent uses vectorized environments to collect experiences from multiple environments simultaneously, 
#   which improves sample efficiency and stabilizes training.
# - The main benefit of using vectorized environments is that it decorrelates the experiences collected from different environments, 
#   which leads to more stable and efficient learning.

import torch
import torch.optim as optim
import numpy as np

class VecA2CAgent:
    def __init__(self, policy_net, value_net, device, actor_learning_rate, critic_learning_rate, gamma, n_steps, n_envs):
        """Initialize the A2C agent with the given parameters
        
        Args:
            policy_net (nn.Module): The neural network representing the policy (actor)
            value_net (nn.Module): The neural network representing the value function (critic)
            device (torch.device): The device to store the tensors on
            actor_learning_rate (float): The learning rate for the actor (policy) optimizer
            critic_learning_rate (float): The learning rate for the critic (value) optimizer
            gamma (float): The discount factor for future rewards
            n_steps (int): The number of steps to collect before updating the policy and value networks
            n_envs (int): The number of parallel environments
        """
        self.device = device
        self.gamma = gamma
        self.n_steps = n_steps
        self.n_envs = n_envs

        # Initialize the policy network (Actor) and its optimizer
        self.policy_net = policy_net.to(device)
        self.policy_net.train()  # Set the policy network to training mode
        self.policy_optimizer = optim.RMSprop(self.policy_net.parameters(), lr=actor_learning_rate)

        # Initialize the value network (Critic) and its optimizer
        self.value_net = value_net.to(device)
        self.value_net.train()  # Set the value network to training mode
        self.value_optimizer = optim.RMSprop(self.value_net.parameters(), lr=critic_learning_rate)

        # Memory: 
        # Use tensors to store the memory for efficient computation during updates

        # Log probabilities of the actions used for calculating the policy gradient loss when updating the policy network
        self.log_probs = torch.zeros(n_steps, n_envs, device=device)

        # The rewards received. Used for calculating the discounted returns for the policy gradient update when updating the networks
        self.rewards = torch.zeros(n_steps, n_envs, device=device)

        # The done masks for each time step. Used for resetting the discounted returns at episode boundaries
        self.dones = torch.zeros(n_steps, n_envs, device=device)

        # The estimated values of the states visited. Used for calculating the advantage function which in turn is used for the policy and value network updates
        self.state_values = torch.zeros(n_steps, n_envs, device=device)

        # The entropies of the action distributions for each time step. Used for calculating the entropy loss when updating the policy network
        self.entropies = torch.zeros(n_steps, n_envs, device=device)

        # Step counter to keep track of how many steps have been taken since the last update of the networks
        self.step_counter = 0

    
    def reset_memory(self):
        self.log_probs = torch.zeros(self.n_steps, self.n_envs, device=self.device)
        self.rewards = torch.zeros(self.n_steps, self.n_envs, device=self.device)
        self.dones = torch.zeros(self.n_steps, self.n_envs, device=self.device)
        self.state_values = torch.zeros(self.n_steps, self.n_envs, device=self.device)
        self.entropies = torch.zeros(self.n_steps, self.n_envs, device=self.device)

    
    def select_action(self, states, is_eval=False):
        """Select an action based on the current state and the policy network's action probabilities
        
        Args:
            states (numpy array): The current state representations for all environments [num_envs, state_dim]
        
        Returns:
            torch.Tensor: The indices of the selected actions for all environments [num_envs]
            torch.Tensor: The log probabilities of the selected actions for all environments [num_envs]
            torch.Tensor: The entropies of the action distributions for all environments [num_envs]
        """
        states_tensor = torch.tensor(states, dtype=torch.float32, device=self.device)  # [num_envs, state_dim]

        # In evaluation mode, move the policy network to evaluation mode 
        # to disable dropout and batch normalization during action selection
        if is_eval:
            self.policy_net.eval()

        # Get the action probabilities from the policy network
        action_probs = self.policy_net(states_tensor)  # [num_envs, num_actions]

        # Move the policy network back to training mode if it was in evaluation mode
        if is_eval:
            self.policy_net.train()
    
        # Sample an action from the action probabilities using the Categorical distribution
        actions = action_probs.sample()  # Sample an action index from the distribution  [shape: (num_envs,)]

        # Get the log probability of the selected action, used for calculating the policy gradient loss during training
        log_probs = action_probs.log_prob(actions)  # [num_envs]

        # Compute the entropy of the action distribution, used for calculating the entropy loss during training
        entropy = action_probs.entropy() # [num_envs]

        return actions, log_probs, entropy

    def step(self, step_idx, states, log_probs, entropy, rewards, done_masks):
        """Store the log probabilities of the actions taken, the entropies of the action distributions, the rewards received,
            and the done masks for the current time step. This information will be used later to update the policy and value networks.
        
        Args:
            states (numpy array): The current state representations for all environments # Shape: [num_envs, state_dim]
            log_probs (torch.Tensor): The log probabilities of the actions taken, used for calculating the policy gradient loss during training
            entropy (torch.Tensor): The entropy of the action distribution, used for calculating the entropy loss during training
            rewards (numpy array): The rewards received after taking the actions for all environments
            done_masks (numpy array): Whether the episodes have ended after taking the actions for all environments
        """

        # Compute the estimated value of the current state using the value network (Critic)
        estimated_value = self.value_net(torch.tensor(states, dtype=torch.float32, device=self.device)).squeeze(-1)  # Shape: [num_envs, ]

        # Store the log probability, entropy, reward, done mask, and estimated value for the current time step
        self.log_probs[step_idx] = log_probs
        self.entropies[step_idx] = entropy
        self.rewards[step_idx] = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        self.dones[step_idx] = torch.tensor(done_masks, dtype=torch.float32, device=self.device)
        self.state_values[step_idx] = estimated_value  # Store the estimated value of the current state


    def update_policy_and_value(self, advantages):
        """Update the policy and value networks using the collected log probabilities, rewards, done masks, state values, and entropies, 
        and the advantages computed for each time step and environment.
        
        Args:
            advantages (torch.Tensor): The computed advantages for each time step and environment.
                                        Shape: [num_steps, num_envs]

        Returns:
            float: The total loss for the update, used for logging purposes 
        """

        # Compute the policy loss using the log probabilities and advantages.
        # The policy loss is the negative of the expected value of the log probabilities weighted by the advantages, which encourages actions that lead to higher returns.
        policy_loss = -1.0 * (self.log_probs * advantages.detach()).mean() # Shape: [1]

        # Compute the value loss using the mean squared error between the discounted returns and the estimated state values.
        # The value loss encourages the value network to produce accurate estimates of the state values, which are used as a baseline for the policy gradient updates.
        value_loss = advantages.pow(2).mean()  # Shape: [1]

        # Compute the entropy loss using the mean of the entropies of the action distributions.
        # The entropy loss encourages exploration by penalizing low-entropy action distributions, which helps prevent premature convergence to suboptimal policies.
        # We take the negative of the mean entropy because we want to maximize entropy (encourage exploration), but the optimizer minimizes the loss.
        entropy_loss = -1.0 * self.entropies.mean()  # Shape [1]

        # Combine the policy loss, value loss, and entropy loss into a single total loss for the update.
        # The total loss is a weighted sum of the policy loss, value loss, and entropy loss
        # TODO: How to tune the weights for the value loss and entropy loss to balance exploration and exploitation?
        total_loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss  # Shape: [1]

        # Update the policy network (Actor) and value network (Critic) using the total loss
        self.policy_optimizer.zero_grad()  # Clear the gradients of the policy network's parameters
        self.value_optimizer.zero_grad()  # Clear the gradients of the value network's parameters
        total_loss.backward()  # Backpropagate the total loss to compute gradients for the policy and value networks
        # Add gradient clipping to prevent exploding gradients (optional)
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=0.5)
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=0.5)
        self.policy_optimizer.step()  # Update the policy network's parameters
        self.value_optimizer.step()  # Update the value network's parameters

        return total_loss.item()  # Return the scalar value of the total loss for logging purposes

    def compute_advantages(self, next_states):
        """Compute the discounted returns for each time step in the batch, taking into account the done masks to reset the return when an episode ends.
        
        Args:
            next_states (numpy array): The next state representations for all environments after taking the actions. # Shape: [num_envs, state_dim]
        
        Returns:
            list: A list of tensors, each of shape [num_envs,], containing discounted returns for each time step.
        """
        # Estimate the value of the next states using the value network
        # Wrap with torch.no_grad() to prevent gradients from policy loss flowing into the value network
        with torch.no_grad():
            next_state_values = self.value_net(torch.tensor(next_states, dtype=torch.float32, device=self.device)).squeeze(-1)  # Shape: [num_envs,]
        
        
        discounted_returns = torch.zeros_like(self.rewards)  # Shape: [n_steps, num_envs]

        # Initialize the cumulative reward with the estimated value of the next state
        # This is the bootstrapping which allows the networks to be updated mid-episode, 
        # rather than waiting for the episode to terminate.
        cumulative_reward = next_state_values  # [num_envs,]

        # Iterate over the rewards and done masks in reverse order to compute the discounted returns
        for rev_step in reversed(range(self.n_steps)):
            # Compute the discounted return, resetting it to zero if the episode ended
            cumulative_reward = self.rewards[rev_step] + self.gamma * cumulative_reward * (1.0 - self.dones[rev_step])  
            # Append the computed cumulative reward to the list of discounted returns
            discounted_returns[rev_step] = cumulative_reward  # [n_steps, num_envs]


        # Compute the advantages by subtracting the estimated state values from the discounted returns
        advantages = discounted_returns - self.state_values  # Shape: [n_steps, num_envs]

        return advantages