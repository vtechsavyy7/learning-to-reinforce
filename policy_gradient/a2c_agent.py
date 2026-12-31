# A class to represent an agent that uses Advantage Actor-Critic (A2C) algorithm to learn a policy for an environment. 

# - The agent uses a neural network to represent the policy, which takes in the state of the environment 
# and outputs a probability distribution over the possible actions. 
# - The agent also uses a neural network to estimate the value function for the current state,
#    which is used as a baseline to reduce the variance of the policy gradient updates.
# - The critic network uses bootstrapping to estimate the value of the next state, 
#   which allows the agent to learn from incomplete episodes and improve sample efficiency.

# NOTE: Theoretically the Actor & Critic networks can be updated after every step, but in practice it is often more stable to update them after a batch of steps or at the end of an episode.
#  This is because updating the networks too frequently can lead to high variance in the updates and make learning unstable.
#  By accumulating gradients over multiple steps or episodes, we can reduce the variance and improve the stability of learning.
#  Hence, we introduce a parameter `update_every` to control how often the networks are updated.

import torch
import torch.optim as optim
import numpy as np

class A2CAgent:
    def __init__(self, policy_net, value_net, device, actor_learning_rate, critic_learning_rate, gamma, update_every):
        """Initialize the A2C agent with the given parameters
        
        Args:
            policy_net (nn.Module): The neural network representing the policy (actor)
            value_net (nn.Module): The neural network representing the value function (critic)
            device (torch.device): The device to store the tensors on
            actor_learning_rate (float): The learning rate for the actor (policy) optimizer
            critic_learning_rate (float): The learning rate for the critic (value) optimizer
            gamma (float): The discount factor for future rewards
            update_every (int): The number of steps to wait before updating the policy and value networks
        """
        self.device = device
        self.gamma = gamma
        self.update_every = update_every

        # Initialize the policy network (Actor) and its optimizer
        self.policy_net = policy_net.to(device)
        self.policy_net.train()  # Set the policy network to training mode
        self.policy_optimizer = optim.RMSprop(self.policy_net.parameters(), lr=actor_learning_rate)

        # Initialize the value network (Critic) and its optimizer
        self.value_net = value_net.to(device)
        self.value_net.train()  # Set the value network to training mode
        self.value_optimizer = optim.RMSprop(self.value_net.parameters(), lr=critic_learning_rate)

        # Add gradient clipping to the optimizers to prevent exploding gradients during training
        for optimizer in [self.policy_optimizer, self.value_optimizer]:
            for param_group in optimizer.param_groups:
                param_group['clip_grad'] = 0.5  # Clip gradients to a maximum norm of 0.5

        # Memory
        # A list to store the log probabilities of the actions taken during an episode, used for calculating the policy gradient loss when updating the policy network
        self.log_probs = []

        # A list to store the rewards received during an episode, used for calculating the discounted returns for the policy gradient update when updating the networks
        self.rewards = []

        # A list to store the done masks for each time step in the episode, used for calculating the discounted returns for the policy gradient update when updating the networks
        self.dones = []

        # A list to store the estimated values of the states visited during an episode, used for calculating the advantage function for the policy gradient update when updating the networks
        self.state_values = []

        # A list to store the entropies of the action distributions for each time step in the episode, used for calculating the entropy loss when updating the policy network
        self.entropies = []

        # Step counter to keep track of how many steps have been taken since the last update of the networks
        self.step_counter = 0

    
    def reset_memory(self):
        """Reset the memory of the agent. This is called at the end of each update to clear the stored log probabilities, rewards, done masks, state values, and entropies"""
        del self.log_probs[:]
        del self.rewards[:]
        del self.dones[:]
        del self.state_values[:]
        del self.entropies[:]

    
    def select_action(self, state, is_eval=False):
        """Select an action based on the current state and the policy network's action probabilities
        
        Args:
            state (numpy array): The current state representation (e.g., a queue of 4 preprocessed frames)
        
        Returns:
            int: The index of the selected action
            torch.Tensor: The log probability of the selected action, used for calculating the policy gradient loss during training
            torch.Tensor: The entropy of the action distribution, used for calculating the entropy loss during training
        """
        state_tensor = torch.tensor(np.array([state]), dtype=torch.float32, device=self.device)  # Add batch dimension

        # In evaluation mode, move the policy network to evaluation mode 
        # to disable dropout and batch normalization during action selection
        if is_eval:
            self.policy_net.eval()

        # Get the action probabilities from the policy network
        action_probs = self.policy_net(state_tensor) 

        # Move the policy network back to training mode if it was in evaluation mode
        if is_eval:
            self.policy_net.train()
    
        # Sample an action from the action probabilities using the Categorical distribution
        action = action_probs.sample()  # Sample an action index from the distribution  [shape: (1,)]

        # Get the log probability of the selected action, used for calculating the policy gradient loss during training
        log_prob = action_probs.log_prob(action)  # [(1,)]

        # Compute the entropy of the action distribution, used for calculating the entropy loss during training
        entropy = action_probs.entropy() # [(1,)]

        return action.item(), log_prob, entropy

    def step(self, state, next_state, log_prob, entropy, reward, done):
        """Store the log probability of the action taken, the entropy of the action distribution, the reward received, and the done mask for the current time step. 
        This information will be used later to update the policy and value networks.
        
        Args:
            state (numpy array): The current state representation (e.g., a queue of 4 preprocessed frames)
            next_state (numpy array): The next state representation after taking the action
            log_prob (torch.Tensor): The log probability of the action taken, used for calculating the policy gradient loss during training
            entropy (torch.Tensor): The entropy of the action distribution, used for calculating the entropy loss during training
            reward (float): The reward received after taking the action
            done (bool): Whether the episode has ended after taking the action
        Returns:
            float: The total loss for the update, used for logging purposes. Returns None if the networks have not been updated yet (i.e., if the step counter has not reached `update_every`)
        """

        # Compute the estimated value of the current state using the value network (CriticCNN)
        estimated_value = self.value_net(torch.tensor(np.array([state]), dtype=torch.float32, device=self.device))  # Get the estimated value of the current state. Shape: [1, 1]

        # Store the log probability, entropy, reward, done mask, and estimated value for the current time step
        self.log_probs.append(log_prob)
        self.entropies.append(entropy)
        self.rewards.append(torch.tensor(reward, dtype=torch.float32, device=self.device))
        self.dones.append(torch.tensor(done, dtype=torch.int16, device=self.device))
        self.state_values.append(estimated_value)  # Store the estimated value of the current state

        # If we have collected enough steps, update the policy and value networks
        self.step_counter = (self.step_counter + 1) % self.update_every

        if self.step_counter == 0:
            loss = self.update_policy_and_value(next_state)  # Update the policy and value networks after every `update_every` steps
            self.reset_memory()  # Reset the memory after updating the networks
            return loss
        else: 
            return None  # Return None if we haven't updated the networks yet


    def update_policy_and_value(self, next_state):
        """Update the policy and value networks using the collected log probabilities, rewards, done masks, state values, and entropies. 
        This is called after every `update_every` steps to perform a batch update of the networks.
        
        Args:
            next_state (numpy array): The next state representation after taking the last action in the batch, used to compute the bootstrapped value for the last time step.

        Returns:
            float: The total loss for the update, used for logging purposes 
        """

        # Compute the bootstrapped value of the next state using the value network (Critic)
        next_state_value = self.value_net(torch.tensor(np.array([next_state]), dtype=torch.float32, device=self.device))  # Get the estimated value of the next state. Shape: [1, 1]

        # Use the next state value to compute the discounted returns for each time step in the batch, taking into account the done masks to reset the return when an episode ends
        discounted_returns = self.compute_discounted_returns(next_state_value)

        # Convert the lists to tensors for batch processing
        discounted_returns = torch.cat(discounted_returns).squeeze(-1).detach()  # Shape: [batch_size, 1]
        log_probs = torch.cat(self.log_probs)  # Shape: [batch_size, 1]
        entropies = torch.cat(self.entropies)  # Shape: [batch_size, 1]
        state_values = torch.cat(self.state_values).squeeze(-1)  # Shape: [batch_size, 1]

        # Compute the advantages for each time step in the batch by subtracting the estimated state values from the discounted returns
        advantages = discounted_returns - state_values  # Shape: [batch_size, 1]

        # Compute the policy loss using the log probabilities and advantages.
        # The policy loss is the negative of the expected value of the log probabilities weighted by the advantages, which encourages actions that lead to higher returns.
        policy_loss = -1.0 * (log_probs * advantages.detach()).mean() # Shape: [1]

        # Compute the value loss using the mean squared error between the discounted returns and the estimated state values.
        # The value loss encourages the value network to produce accurate estimates of the state values, which are used as a baseline for the policy gradient updates.
        value_loss = advantages.pow(2).mean()  # Shape: [1]

        # Compute the entropy loss using the mean of the entropies of the action distributions.
        # The entropy loss encourages exploration by penalizing low-entropy action distributions, which helps prevent premature convergence to suboptimal policies.
        # We take the negative of the mean entropy because we want to maximize entropy (encourage exploration), but the optimizer minimizes the loss.
        entropy_loss = -1.0 * entropies.mean()  # Shape [1]

        # Combine the policy loss, value loss, and entropy loss into a single total loss for the update.
        # The total loss is a weighted sum of the policy loss, value loss, and entropy loss
        total_loss = policy_loss + 0.5 * value_loss + 0.2 * entropy_loss  # Shape: [1]

        # Update the policy network (Actor) and value network (Critic) using the total loss
        self.policy_optimizer.zero_grad()  # Clear the gradients of the policy network's parameters
        self.value_optimizer.zero_grad()  # Clear the gradients of the value network's parameters
        total_loss.backward()  # Backpropagate the total loss to compute gradients for the policy and value networks
        self.policy_optimizer.step()  # Update the policy network's parameters
        self.value_optimizer.step()  # Update the value network's parameters

        return total_loss.item()  # Return the scalar value of the total loss for logging purposes

    def compute_discounted_returns(self, next_state_value):
        """Compute the discounted returns for each time step in the batch, taking into account the done masks to reset the return when an episode ends.
        
        Args:
            next_state_value (torch.Tensor): The estimated value of the next state after taking the last action in the batch, used to compute the bootstrapped return for the last time step.
        
        Returns:
            list: A list of tensors containing the discounted returns for each time step in the batch, in reverse order (from last to first).
        """
        discounted_returns = []
        # Initialize the cumulative reward with the estimated value of the next state
        # This is the bootstrapping which allows the networks to be updated mid-episode, 
        # rather than waiting for the episode to terminate.
        cumulative_reward = next_state_value  

        # Iterate over the rewards and done masks in reverse order to compute the discounted returns
        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            # Compute the discounted return, resetting it to zero if the episode ended
            cumulative_reward = reward + self.gamma * cumulative_reward * (1 - done)  
            # Append the computed cumulative reward to the list of discounted returns
            discounted_returns.append(cumulative_reward)

        # Reverse the list of discounted returns to match the original order of the time steps
        discounted_returns.reverse()

        return discounted_returns