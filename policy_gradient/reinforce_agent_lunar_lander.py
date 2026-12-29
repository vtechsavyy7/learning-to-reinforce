# A class to represent an agent that uses the REINFORCE policy gradient algorithm to learn a policy for selecting actions in the Lunar-Lander-V3 environment.
# The agent uses an ActorMLP neural network to represent the policy, which takes in the state of the Lunar-Lander-V3 environment and outputs a probability distribution over the possible actions. 
# The agent also uses an optimizer to update the weights of the ActorCNN based on the policy gradient loss, which is calculated using the log probabilities of the actions taken and the discounted rewards received.
from actor_mlp import ActorMLP
import torch
from torch import optim
import numpy as np

class REINFORCEAgent:
    def __init__(self, input_shape, action_size, device, learning_rate, gamma):
        pass


    def select_action(self, state):
        """Select an action based on the current state and the policy network's action probabilities
        """
    

    def step(self, log_prob, reward, done):
        """Update the policy network based on the log probability of the action taken and the reward received
        """

    def update_policy(self):
        """Update the policy network at the end of an episode using the collected log probabilities and rewards"""


    def compute_discounted_returns(self):
        """Compute the discounted returns for each time step in the episode, used for calculating the policy gradient update at the end of the episode. 
        """