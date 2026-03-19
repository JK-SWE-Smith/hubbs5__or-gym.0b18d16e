'''
Example taken from Balaji et al.
Paper: https://arxiv.org/abs/1911.10641
GitHub: https://github.com/awslabs/or-rl-benchmarks
'''
import numpy as np
import gym
from gym import spaces, logger
from gym.utils import seeding
from or_gym.utils import assign_env_config
import copy

BIG_NEG_REWARD = -100
BIG_POS_REWARD = 10

class BinPackingEnv(gym.Env):
    """
    Small Bin Packing with Bounded Waste
    Env Registration: BinPacking-v0

    The Bin Packing Problem (BPP) is a combinatorial optimization problem which
    requires the user to select from a range of goods of different values and
    weights in order to maximize the value of the selected items within a 
    given weight limit. This version is online meaning each item is randonly
    presented to the algorithm one at a time, at which point the algorithm 
    can either accept or reject the item. After seeing a fixed number of 
    items are shown, the episode terminates. If the weight limit is reached
    before the episode ends, then it terminates early.

    Observation:
        If mask == False:
            Type: Discrete
            0 - bin_capacity: Count of bins at a given level h
            -1: Current item size
        if mask == True:
            Type: Dict
            'state': vector of bins where 0 to bin capacity is the count of
                bins at that load level h and the last entry is the current
                item size.
            'action_mask': binary vector where 0 indicates infeasible
                actions and 1 feasible actions.
            'avail_actions': vector of values to be combined with mask.

    Actions:
        Type: Discrete
        0: Open a new bin and place item into bin
        1+: Attempt to place item into bin at the corresponding level

    Reward:
        Negative of the waste, which is the difference between the current
        size and excess space of the bin.

    Starting State:
        No available bins and random starting item
        
    Episode Termination:
        When invalid action is selected (e.g. attempt to place item in non-existent
        bin), bin limits are exceeded, or step limit is reached.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the Bin Packing environment."""
        # Assign environment configuration from kwargs
        assign_env_config(self, kwargs)
        
        # Set default parameters
        self.bin_capacity = getattr(self, 'bin_capacity', 10)
        self.item_probs = getattr(self, 'item_probs', [1.0])
        self.item_sizes = getattr(self, 'item_sizes', np.arange(1, len(self.item_probs) + 1))
        self.step_limit = getattr(self, 'step_limit', 100)
        self.mask = getattr(self, 'mask', False)
        
        # Build observation space
        self._build_obs_space()
        
        # Check settings
        self._check_settings()
        
        # Seed for reproducibility
        self.seed()
        
        # Initialize state
        self.state = self.reset()

    def _STEP(self, action):
        """Execute one step in the environment.
        
        Args:
            action: Integer action (0 = new bin, 1+ = place in bin at level action-1)
            
        Returns:
            state: New state
            reward: Reward for the action
            done: Whether episode is finished
            info: Additional information
        """
        done = False
        info = {}
        
        # Get current item size
        item_size = self.current_item_size
        
        # Action 0: Open a new bin and place item
        if action == 0:
            # Place item in new bin
            self.bins.append(item_size)
            # Reward is negative waste (bin_capacity - item_size)
            reward = -(self.bin_capacity - item_size)
        else:
            # Action corresponds to bin index (action 1 = bin 0, action 2 = bin 1, etc.)
            bin_idx = action - 1
            
            # Check if bin exists
            if bin_idx >= len(self.bins):
                # Invalid action - bin doesn't exist
                reward = BIG_NEG_REWARD
                done = True
                info['error'] = 'Invalid action: bin does not exist'
                return self._update_state(), reward, done, info
            
            # Check if item fits in bin
            current_load = self.bins[bin_idx]
            if current_load + item_size > self.bin_capacity:
                # Item doesn't fit
                reward = BIG_NEG_REWARD
                done = True
                info['error'] = 'Item does not fit in bin'
                return self._update_state(), reward, done, info
            
            # Place item in bin
            self.bins[bin_idx] += item_size
            # Reward is negative waste
            reward = -(self.bin_capacity - self.bins[bin_idx])
        
        # Increment step counter
        self.step_count += 1
        
        # Check if step limit reached
        if self.step_count >= self.step_limit:
            done = True
            info['terminated'] = 'Step limit reached'
        
        # Get next item
        self.get_item()
        
        # Update state
        state = self._update_state()
        
        return state, reward, done, info

    def _update_state(self):
        """Update and return the current state.
        
        Returns:
            state: Current state (either dict with mask or simple array)
        """
        if self.mask:
            # Build state with mask
            state = self._get_obs_masked()
        else:
            # Build simple state
            state = self._get_obs()
        
        return state

    def _get_obs(self):
        """Get observation without mask.
        
        Returns:
            obs: Array where first bin_capacity+1 elements are bin counts,
                 last element is current item size
        """
        # Count bins at each load level
        bin_counts = np.zeros(self.bin_capacity + 1, dtype=np.float32)
        for load in self.bins:
            if load <= self.bin_capacity:
                bin_counts[load] += 1
        
        # Add current item size as last element
        obs = np.append(bin_counts, self.current_item_size)
        
        return obs

    def _get_obs_masked(self):
        """Get observation with action mask.
        
        Returns:
            obs: Dict with 'state', 'action_mask', and 'avail_actions'
        """
        # Get base observation
        state = self._get_obs()
        
        # Build action mask
        # Action 0 is always valid (can always open new bin)
        # Actions 1+ are valid only if item fits in corresponding bin
        n_bins = len(self.bins)
        action_mask = np.zeros(n_bins + 1, dtype=np.int8)
        action_mask[0] = 1  # Can always open new bin
        
        item_size = self.current_item_size
        for i, load in enumerate(self.bins):
            if load + item_size <= self.bin_capacity:
                action_mask[i + 1] = 1
        
        # Available actions are 0 to n_bins
        avail_actions = np.arange(n_bins + 1, dtype=np.int32)
        
        obs = {
            'state': state,
            'action_mask': action_mask,
            'avail_actions': avail_actions
        }
        
        return obs

    def get_item(self):
        """Get a new random item based on item probabilities."""
        self.current_item_size = self.np_random.choice(
            self.item_sizes, p=self.item_probs
        )

    def sample_action(self):
        """Sample a random valid action.
        
        Returns:
            action: Random valid action
        """
        if self.mask:
            obs = self._get_obs_masked()
            valid_actions = obs['avail_actions'][obs['action_mask'] == 1]
            return self.np_random.choice(valid_actions)
        else:
            # Random action between 0 and number of bins
            n_bins = len(self.bins)
            return self.np_random.randint(0, n_bins + 1)

    def _RESET(self):
        """Reset the environment to initial state.
        
        Returns:
            state: Initial state
        """
        # Reset bins
        self.bins = []
        
        # Reset step count
        self.step_count = 0
        
        # Get first item
        self.get_item()
        
        # Update and return state
        state = self._update_state()
        
        return state

    def _build_obs_space(self):
        """Build the observation space."""
        if self.mask:
            # Dict observation space with mask
            # State: bin_capacity + 1 counts + 1 item size = bin_capacity + 2
            state_space = spaces.Box(
                low=0, 
                high=self.step_limit, 
                shape=(self.bin_capacity + 2,), 
                dtype=np.float32
            )
            
            # Action mask: 0 to n_bins (dynamic, but we set a reasonable max)
            # We'll use bin_capacity + 1 as the max number of actions
            action_mask_space = spaces.Box(
                low=0, 
                high=1, 
                shape=(self.bin_capacity + 1,), 
                dtype=np.int8
            )
            
            # Available actions
            avail_actions_space = spaces.Box(
                low=0, 
                high=self.bin_capacity + 1, 
                shape=(self.bin_capacity + 1,), 
                dtype=np.int32
            )
            
            self.observation_space = spaces.Dict({
                'state': state_space,
                'action_mask': action_mask_space,
                'avail_actions': avail_actions_space
            })
        else:
            # Simple discrete observation space
            # bin_capacity + 1 bin counts + 1 item size = bin_capacity + 2
            self.observation_space = spaces.Box(
                low=0, 
                high=self.step_limit, 
                shape=(self.bin_capacity + 2,), 
                dtype=np.float32
            )
        
        # Action space: 0 (new bin) to n_bins (place in bin n_bins-1)
        # We set max to bin_capacity + 1 to handle dynamic number of bins
        self.action_space = spaces.Discrete(self.bin_capacity + 1)

    def _check_settings(self):
        """Check that environment settings are valid."""
        # Check item_probs sums to 1
        if abs(sum(self.item_probs) - 1.0) > 1e-6:
            raise ValueError(f"item_probs must sum to 1, got {sum(self.item_probs)}")
        
        # Check item_sizes and item_probs have same length
        if len(self.item_sizes) != len(self.item_probs):
            raise ValueError(
                f"item_sizes and item_probs must have same length, "
                f"got {len(self.item_sizes)} and {len(self.item_probs)}"
            )
        
        # Check all item sizes are valid
        for size in self.item_sizes:
            if size <= 0 or size > self.bin_capacity:
                raise ValueError(
                    f"Item size {size} must be between 1 and bin_capacity {self.bin_capacity}"
                )
        
        # Check step_limit is positive
        if self.step_limit <= 0:
            raise ValueError(f"step_limit must be positive, got {self.step_limit}")

    def reset(self):
        """Reset the environment.
        
        Returns:
            state: Initial state
        """
        return self._RESET()

    def step(self, action):
        """Take a step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            observation: New observation
            reward: Reward received
            done: Whether episode is finished
            info: Additional information
        """
        return self._STEP(action)

class BinPackingLW1(BinPackingEnv):
    '''
    Large Bin Packing Probem with Bounded Waste
    Env Registration: BinPacking-v1
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.bin_capacity = 100
        self.item_probs = [0.14, 0.1, 0.06, 0.13, 0.11, 0.13, 0.03, 0.11, 0.19]
        self.item_sizes = np.arange(1, 10)
        self.step_limit = 1000
        assign_env_config(self, kwargs)
        self._build_obs_space()
        self._check_settings()
        self.seed()
        self.state = self.reset()

class BinPackingPP0(BinPackingEnv):
    '''
    Small Perfectly Packable Bin Packing with Linear Waste
    Env Registration: BinPacking-v2
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.item_probs = [0.75, 0.25]
        assign_env_config(self, kwargs)
        self._build_obs_space()
        self._check_settings()
        self.seed()
        self.state = self.reset()

class BinPackingPP1(BinPackingPP0):
    '''
    Large Bin Packing Probem with Bounded Waste
    Env Registration: BinPacking-v3
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.bin_capacity = 100
        self.item_probs = [0.06, 0.11, 0.11, 0.22, 0, 0.11, 0.06, 0, 0.33]
        self.item_sizes = np.arange(1, 10)
        self.step_limit = 1000
        assign_env_config(self, kwargs)
        self._build_obs_space()
        self._check_settings()
        self.seed()
        self.state = self.reset()

class BinPackingBW0(BinPackingEnv):
    '''
    Small Perfectly Packable Bin Packing Problem with Bounded Waste
    Env Registration: BinPacking-v4
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.item_probs = [0.5, 0.5]
        assign_env_config(self, kwargs)
        self._build_obs_space()
        self._check_settings()
        self.seed()
        self.state = self.reset()

class BinPackingBW1(BinPackingBW0):
    '''
    Large Perfectly Packable Bin Packing Problem with Bounded Waste
    Env Registration: BinPacking-v5
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.bin_capacity = 100
        self.item_probs = [0, 0, 0, 1/3, 0, 0, 0, 0, 2/3]
        self.item_sizes = np.arange(1, 10)
        self.step_limit = 1000
        assign_env_config(self, kwargs)
        self._build_obs_space()
        self._check_settings()
        self.seed()
        self.state = self.reset()