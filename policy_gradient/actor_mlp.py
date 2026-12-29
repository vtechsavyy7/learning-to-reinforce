## Actor MLP for Policy Gradient in Lunar Lander-V3

### Description:

# - This module defines an Actor Multi-Layer Perceptron (MLP) for implementing policy gradient methods in the Lunar Lander-V3 environment.
# - The Actor network takes the current state of the environment as input and outputs a probability distribution over possible actions.
# - The network is trained to maximize the expected cumulative reward by adjusting its parameters based on the policy gradient.

import torch
from torch import nn

class ActorMLP(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        """
        Initialize the ActorMLP network.

        Args:
            state_dim (int): Dimension of the state space.
            action_dim (int): Dimension of the action space.
            hidden_dim (int, optional): Number of hidden units in each layer. Defaults to 128.
        """
        super(ActorMLP, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        """
        Forward pass through the ActorMLP network.

        Args:
            state (torch.Tensor): Current state of the environment. [batch_size, state_dim]

        Returns:
            torch.Tensor: Probability distribution over actions. [batch_size, action_dim]
        """
        x = torch.relu(self.fc1(state))  # [batch_size, hidden_dim]
        x = torch.relu(self.fc2(x))  # [batch_size, hidden_dim]

        action_scores = torch.softmax(self.fc3(x), dim=-1) # [batch_size, action_dim]

        # Create a categorical distribution over the action probabilities
        # This is useful for sampling actions during training and for calculating 
        # the log probabilities for the policy gradient update.
        action_probs = torch.distributions.Categorical(action_scores)

        return action_probs