## Critic MLP for Lunar Lander-V3

### Description:

# - This module defines a Critic Multi-Layer Perceptron (MLP) for implementing Actor-Critic methods in the Lunar Lander-V3 environment.
# - The Critic network takes the current state of the environment as input and outputs an estimated value of that state.
# - The network is trained to minimize the mean squared error between the estimated state values and the observed returns.

import torch
from torch import nn

class CriticMLP(nn.Module):
    def __init__(self, state_dim, hidden_dim=128):
        """
        Initialize the CriticMLP network.

        Args:
            state_dim (int): Dimension of the state space.
            action_dim (int): Dimension of the action space.
            hidden_dim (int, optional): Number of hidden units in each layer. Defaults to 128.
        """
        super(CriticMLP, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        """
        Forward pass through the CriticMLP network.

        Args:
            state (torch.Tensor): Current state of the environment. [batch_size, state_dim]

        Returns:
            torch.Tensor: Estimated state value. [batch_size, 1]
        """
        x = torch.relu(self.fc1(state))  # [batch_size, hidden_dim]
        x = torch.relu(self.fc2(x))  # [batch_size, hidden_dim]

        state_value = self.fc3(x)  # [batch_size, 1]

        return state_value