# A class to represent an agent that uses the REINFORCE policy gradient algorithm along with a baselineto learn a policy for selecting actions in an environment.
# The agent uses an ActorCNN neural network to represent the policy, which takes in the state of the environment and outputs a probability distribution over the possible actions.
# The agent also uses a CriticCNN neural network to estimate the value function for the current state, which is used as a baseline to reduce the variance of the policy gradient updates. 

from actor_cnn import ActorCNN
from critic_cnn import CriticCNN
import torch
from torch import optim
import numpy as np


class REINFORCEWithBaselineAgent:
    def __init__(self, input_shape, action_size, device, actor_learning_rate, critic_learning_rate, gamma):
        """Initialize the REINFORCE with baseline agent with the given parameters
        
        Args:
            input_shape (tuple): The shape of the input state representation (e.g., (4, 84, 84) for a queue of 4 grayscale frames)
            action_size (int): The number of possible actions in the environment (e.g., 6 for Space Invaders)
            device (torch.device): The device to store the tensors on
            actor_learning_rate (float): The learning rate for the actor (policy) optimizer
            critic_learning_rate (float): The learning rate for the critic (value) optimizer
            gamma (float): The discount factor for future rewards
            update_every (int): The number of steps to wait before updating the policy and value networks
        """
        self.device = device
        self.gamma = gamma

        # Initialize the policy network (ActorCNN) and its optimizer
        self.policy_net = ActorCNN(input_shape, action_size).to(device)
        self.policy_net.train()  # Set the policy network to training mode
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=actor_learning_rate)

        # Initialize the value network (CriticCNN) and its optimizer
        self.value_net = CriticCNN(input_shape).to(device)
        self.value_net.train()  # Set the value network to training mode
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=critic_learning_rate)

        # A list to store the log probabilities of the actions taken during an episode, used for calculating the policy gradient loss at the end of the episode
        self.log_probs = [] 
        # A list to store the rewards received during an episode, used for calculating the discounted returns for the policy gradient update at the end of the episode
        self.rewards = []
        # A list to store the done masks for each time step in the episode, used for calculating the discounted returns for the policy gradient update at the end of the episode
        self.dones = []
        # A list to store the estimated values of the states visited during an episode, used for calculating the advantage function for the policy gradient update at the end of the episode
        self.state_values = []


    def select_action(self, state):
        """Select an action based on the current state and the policy network's action probabilities
        
        Args:
            state (numpy array): The current state representation (e.g., a queue of 4 preprocessed frames)
        
        Returns:
            int: The index of the selected action
            torch.Tensor: The log probability of the selected action, used for calculating the policy gradient loss during training
        """
        state_tensor = torch.tensor(np.array([state]), dtype=torch.float32, device=self.device)  # Add batch dimension

        # Move the policy network to evaluation mode to disable dropout and batch normalization during action selection
        # NOTE: Make sure that the policy network is in training mode during training, 
        # and set to evaluation mode during action selection in inference to ensure consistent behavior of the network.
        action_probs = self.policy_net(state_tensor)  # Get the action probabilities from the policy network

        # Sample an action from the categorical distribution defined by the action probabilities
        action = action_probs.sample()  # Sample an action index from the distribution

        return action.item(), action_probs.log_prob(action)  # Return the selected action index and its log probability
    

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

    def update_policy(self):
        """Update the policy network at the end of an episode using the collected log probabilities and rewards"""

        # Calculate the discounted returns for each time step in the episode
        discounted_returns = self.compute_discounted_returns()  # [episode_length]

        # Normalize the discounted returns for better training stability
        discounted_returns_with_baseline = (discounted_returns - torch.cat(self.state_values)) # [episode_length]

        # Convert the list of log probabilities to a tensor for calculating the policy gradient loss
        log_probs_tensor = torch.cat(self.log_probs)  # [episode_length]

        # Calculate the policy gradient loss as the negative of the sum of the log probabilities of the actions taken multiplied by their corresponding discounted returns
        # We take negative because we want to maximize the expected return, which is equivalent to minimizing the negative expected return.
        policy_loss = -1.0 * torch.mean(log_probs_tensor * discounted_returns_with_baseline)  # Scalar loss value

        # Calculate the value loss as the mean squared error between the estimated values and the discounted returns
        value_loss = torch.mean((torch.cat(self.state_values) - discounted_returns) ** 2)  # Scalar loss value

        # Calculate the total loss as the sum of the policy loss and the value loss
        total_loss = policy_loss + 0.75 * value_loss  # Scalar loss value

        # Perform a backward pass to calculate the gradients of the loss with respect to the policy network's parameters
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
        R = 0   # Initialize the discounted return to 0 since we only learn at the end of the episode, and there are no future rewards to consider at the last time step.
        for reward, done in zip(reversed(self.rewards), reversed(self.dones)):
            R = reward + self.gamma * R * (1 - done)  # Only include future rewards if the episode has not ended at this time step
            discounted_returns.insert(0, R)  # Insert at the beginning to maintain correct order

        return torch.stack(discounted_returns)