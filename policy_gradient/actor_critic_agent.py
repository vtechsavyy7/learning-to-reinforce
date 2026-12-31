# A class to represent an agent that uses an Actor-Critic approach to learn a policy for selecting actions in an environment.

# The agent has a policy network (Actor) that outputs a probability distribution over actions given the current state.
#  - The weights of the policy network are updated using the policy gradient loss (Ref: Policy Gradient Theorem)
# The agent also has a value network (Critic) that estimates the value function for the current state. 
#  - The estimated value of the current state is used as a baseline to reduce the variance of the policy gradient updates.

import torch
from torch import optim
import numpy as np


class ActorCriticAgent:
    def __init__(self, policy_network, value_network, device, actor_learning_rate, critic_learning_rate, gamma):
        """Initialize the Actor-Critic agent with the given parameters
        
        Args:
            policy_network (torch.nn.Module): The policy network (Actor) that outputs action probabilities given the current state
            value_network (torch.nn.Module): The value network (Critic) that estimates the value function for the current state
            device (torch.device): The device to store the tensors on
            actor_learning_rate (float): The learning rate for the actor (policy) optimizer
            critic_learning_rate (float): The learning rate for the critic (value) optimizer
            gamma (float): The discount factor for future rewards
            update_every (int): The number of steps to wait before updating the policy and value networks
        """
        self.device = device
        self.gamma = gamma

        # Initialize the policy network (Actor) and its optimizer
        self.policy_net = policy_network.to(device)
        self.policy_net.train()  # Set the policy network to training mode
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=actor_learning_rate)

        # Initialize the value network (Critic) and its optimizer
        self.value_net = value_network.to(device)
        self.value_net.train()  # Set the value network to training mode
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=critic_learning_rate)

        # A list to store the log probabilities of the actions taken during an episode, used for calculating the policy gradient loss at the end of the episode
        self.log_probs = [] 
        # A list to store the rewards received during an episode, used for calculating the discounted returns for the policy gradient update at the end of the episode
        self.rewards = []
        # A list to store the done masks for each time step in the episode, used for calculating the discounted returns for the policy gradient update at the end of the episode
        self.dones = []
        # A list to store the estimated values of the states visited during an episode.
        self.state_values = []


    def select_action(self, state, is_eval=False):
        """Select an action based on the current state and the policy network's action probabilities
        
        Args:
            state (numpy array): The current state representation (e.g., a queue of 4 preprocessed frames)
            is_eval (bool): Whether the action selection is for evaluation (inference) or training
        
        Returns:
            int: The index of the selected action
            torch.Tensor: The log probability of the selected action, used for calculating the policy gradient loss during training
        """
        state_tensor = torch.tensor(np.array([state]), dtype=torch.float32, device=self.device)  # Add batch dimension

        # If in evaluation mode, move the policy network to evaluation mode to 
        # disable dropout and batch normalization during action selection
        if is_eval:
            self.policy_net.eval()

        # Get the action probabilities from the policy network
        action_probs = self.policy_net(state_tensor)  

        # Sample an action from the categorical distribution defined by the action probabilities
        action = action_probs.sample()  # Sample an action index from the distribution

        # Set the policy network back to training mode after inference
        if is_eval:
            self.policy_net.train() 

        # Return the selected action index and its log probability
        return action.item(), action_probs.log_prob(action) 
    

    def step(self, state, log_prob, reward, done):
        """Update the policy network based on the log probability of the action taken and the reward received
        
        Args:
            state (numpy array): The current state representation (e.g., a queue of 4 preprocessed frames)
            log_prob (torch.Tensor): The log probability of the action taken, used for calculating the policy gradient loss
            reward (float): The reward received after taking the action, used for calculating the discounted return for the policy gradient update
            done (bool): Whether the episode has ended after taking the action
        """

        # Compute the estimated value of the current state using the value network (CriticCNN)
        estimated_value = self.value_net(torch.tensor(np.array([state]), dtype=torch.float32, device=self.device))  # Get the estimated value of the current state. Shape: [1, 1]

        # Store the log probability, reward and done mask for the current time step, which will be used for calculating the policy gradient loss at the end of the episode
        self.log_probs.append(log_prob)
        self.rewards.append(torch.tensor(reward, dtype=torch.float32, device=self.device))
        self.dones.append(torch.tensor(done, dtype=torch.int16, device=self.device))
        self.state_values.append(estimated_value)  # Store the estimated value of the current state

    def update_policy_and_value(self):
        """Update the policy and value networks at the end of an episode using the collected log probabilities and rewards"""

        # Calculate the discounted returns for each time step in the episode
        discounted_returns = self.compute_discounted_returns()  # [cumulative_traj_length]

        # Get the estimated values of the states from the value network
        # Note: We squeeze the last dimension to avoid Torch broadcasting issues when computing the advantage.
        estimated_values = torch.cat(self.state_values).squeeze(-1)  # [cumulative_traj_length]

        # Compute the advantage as: < advantage = discounted_return - estimated_value >
        # Note: We detach the estimated values from the computation graph to prevent gradients 
        #       from flowing into the value network when computing the policy loss.
        advantages = (discounted_returns - estimated_values.detach()) # [cumulative_traj_length]

        # Convert the list of log probabilities to a tensor for calculating the policy gradient loss
        log_probs_tensor = torch.cat(self.log_probs)  # [cumulative_traj_length]

        # Calculate the policy gradient loss as the negative of the sum of the log probabilities of the actions taken multiplied by their corresponding discounted returns
        # We take negative because we want to maximize the expected return, which is equivalent to minimizing the negative expected return.
        policy_loss = -1.0 * torch.mean(log_probs_tensor * advantages)  # Scalar loss value

        # Calculate the value loss as the mean squared error between the estimated values and the discounted returns
        value_loss = torch.mean((estimated_values - discounted_returns) ** 2)  # Scalar loss value

        # Calculate the total loss as the sum of the policy loss and the value loss
        # Note: Using a total loss that combines both the policy loss and the value loss 
        #       is helpful when both networks share a common backbone since the gradients from both losses 
        #       will be propagated through the shared layers.
        total_loss = policy_loss + value_loss  # Scalar loss value

        # Perform a backward pass to calculate the gradients of the total loss with respect to the networks' parameters
        self.policy_optimizer.zero_grad()  # Clear any existing gradients
        self.value_optimizer.zero_grad()  # Clear any existing gradients
        total_loss.backward()  # Backpropagate the loss to compute gradients
        self.policy_optimizer.step()  # Update the policy network's parameters using the computed gradients
        self.value_optimizer.step()  # Update the value network's parameters using the computed gradients

        # Clear the log probabilities, rewards and estimated state values for the next episode
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.state_values.clear()


        return total_loss.item()  # Return the scalar loss value for logging purposes

    def compute_discounted_returns(self):
        """Compute the discounted returns for each time step in the episode, used for calculating the policy gradient update at the end of the episode. 
        
        Returns:
            torch.Tensor: A tensor containing the discounted returns for each time step in the episode, used for calculating the policy gradient update at the end of the episode. 
            The discounted return at each time step is calculated as the sum of the rewards from that time step until the end of the episode, discounted by the factor gamma.
            Shape: [episode_length]
        """
        discounted_returns = []
        # Initialize the discounted return to 0 since we only update the policy 
        # and value networks at the end of an episode
        cumulative_reward = 0   
        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            # Only include future rewards if the episode has not ended at this time step
            # The equation below has the effect of resetting the cumulative reward to zero whenever a terminal state is encountered,
            #  ensuring that future rewards are not included beyond the end of an episode.
            cumulative_reward = reward + self.gamma * cumulative_reward * (1 - done)  
            # Append to the list of discounted returns for the episode
            discounted_returns.append(cumulative_reward)  

        # Reverse the list to match the original order of the episode
        discounted_returns.reverse()

        return torch.stack(discounted_returns)