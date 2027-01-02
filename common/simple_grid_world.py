import gymnasium as gym
from gymnasium import spaces
import numpy as np
from matplotlib import pyplot as plt

# Utility functions for creating the reward matrix for the grid
def create_reward_matrix(grid_size: int, r_barrier: float, p_barrier: float, terminal_state: np.ndarray, seed_val=None):
    """
    Create a reward matrix for the grid world environment. 
    All cells have reward of -1 except for barrier cells which have reward `r_barrier`.
    The terminal state has a reward of +100

    Parameters:
    - grid_size (int): The size of the grid.
    - r_barrier (float): The reward for stepping on a barrier cell.
    - p_barrier (float): The probability of a cell being a barrier.
    - terminal_state (np.ndarray): The 2D coordinates of the terminal state.  # Shape should be (2,)
    - seed_val (int, optional): Seed for random number generation.

    Returns:
    - rewards (np.ndarray): The reward matrix for the grid.  # Shape should be (grid_size, grid_size)
    """
    if seed_val is not None:
        np.random.seed(seed_val)
    rewards = -1.0 * np.ones((grid_size, grid_size))
    barriers = np.random.rand(grid_size, grid_size) < p_barrier
    rewards[barriers] = r_barrier
    rewards[terminal_state[0], terminal_state[1]] = 100.0
    return rewards

class SimpleGridWorld(gym.Env):
    """
    Simple 2D Grid World environment.

    The environment consists of a 2D grid of size `grid_size` x `grid_size`. 
    The agent can take 4 actions at each grid location: up (0), down (1), left (2), and right (3).
    Except at boundaries of the grid, where some actions may not be possible and those actions will have no effect.
    The episode terminates when the agent reaches the `terminal_state`.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, grid_size :int, terminal_state : np.ndarray, rewards: np.ndarray, render_mode=None):
        """
        Initialize the SimpleGridWorld environment.

        Parameters:
        - grid_size (int): The size of the grid.
        - terminal_state (np.ndarray): The 2D coordinates of the terminal state.  # Shape should be (2,)
        - rewards (np.ndarray): The reward matrix for the grid. i.e reward for being in each cell.  # Shape should be (grid_size, grid_size)
        - render_mode (str, optional): The render mode for the environment.
        """
        super().__init__()
        self.render_mode = render_mode
        self.agent_position = np.array([0, 0])  # initialize agent position
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(4)  # [up, down, left, right]
        self.observation_space = spaces.Discrete(grid_size * grid_size)  # agent's position in the grid as a single integer

        # Store grid size, terminal state, and rewards
        self.grid_size = grid_size
        self.terminal_state = terminal_state
        self.rewards = rewards

        # Initialize a list to store the agent's trajectory for rendering
        self.trajectory = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_position = np.array([0, 0])  # start at top-left corner
        observation = self.agent_position[0] * self.grid_size + self.agent_position[1]
        info = {}
        self.trajectory = [self.agent_position.copy()]
        return observation, info

    def step(self, action):
        """
        Take an action in the environment.

        Parameters:
        - action (int): The action to take (0: up, 1: down, 2: left, 3: right)

        Returns:
        - observation (int): The new observation after taking the action.
        - reward (float): The reward received after taking the action.
        - terminated (bool): Whether the episode has terminated.
        - truncated (bool): Whether the episode was truncated.
        - info (dict): Additional information.
        """

        # Update agent position based on action
        if action == 0 and self.agent_position[0] > 0:  # up
            self.agent_position[0] -= 1
        elif action == 1 and self.agent_position[0] < self.grid_size - 1:  # down
            self.agent_position[0] += 1
        elif action == 2 and self.agent_position[1] > 0:  # left
            self.agent_position[1] -= 1
        elif action == 3 and self.agent_position[1] < self.grid_size - 1:  # right
            self.agent_position[1] += 1

        # Compute observation as a single integer representing the agent's position in the grid
        observation = self.agent_position[0] * self.grid_size + self.agent_position[1]

        # Get the reward for the current agent's position 
        reward = self.rewards[self.agent_position[0], self.agent_position[1]]

        # Check if the episode has terminated (agent reached the terminal state)
        terminated = np.array_equal(self.agent_position, self.terminal_state)

        # No truncation in this environment
        truncated = False

        info = {}

        # Append the current agent position to the trajectory for rendering
        self.trajectory.append(self.agent_position.copy())

        return observation, reward, terminated, truncated, info

    def render(self, mode='human'):
        return self.agent_position.copy()