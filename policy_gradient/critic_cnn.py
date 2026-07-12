# A CNN based neural network to estimate the value function for the agent. 
# This network takes in a state (which is a queue of 4 preprocessed frames) 
# and outputs a single scalar value representing the estimated value of that state.
import torch
from torch import nn


class CriticCNN(nn.Module):
    def __init__(self, input_shape):
        """Initialize the CriticCNN model.
        Args:
            input_shape (tuple): The shape of the input state (C, H, W).
        """
        super(CriticCNN, self).__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Calculate the size of the output from the convolutional layers to determine the input size for the fully connected layer
        conv_output_size = self._get_conv_output_size(input_shape)

        self.fc1 = nn.Linear(conv_output_size, 512)  # Adjusted for the output size of the conv layers
        self.fc2 = nn.Linear(512, 1)  # Output a single value

    def forward(self, x):
        """Forward pass of the CriticCNN model.
        Args:
            x (torch.Tensor): The input state tensor of shape (batch_size, C, H, W). 
                            (Eg. (batch_size, 4, 84, 84) for a queue of 4 frames of size 84x84)
        Returns:
            torch.Tensor: The estimated value of the input state."""
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = torch.relu(self.fc1(x))
        value = self.fc2(x)
        return value

    def _get_conv_output_size(self, shape):
        """Helper function to compute the output size of the conv layers."""
        with torch.no_grad():
            input = torch.zeros(1, *shape)
            output = torch.relu(self.conv1(input))
            output = torch.relu(self.conv2(output))
            output = torch.relu(self.conv3(output))
            return output.view(1, -1).size(1)