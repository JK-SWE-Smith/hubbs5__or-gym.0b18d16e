'''
Example taken from Balaji et al.
Paper: https://arxiv.org/abs/1911.10641
GitHub: https://github.com/awslabs/or-rl-benchmarks
'''
import gym
from gym import spaces
import itertools
import numpy as np
from collections.abc import Iterable
from or_gym.utils import assign_env_config

class NewsvendorEnv(gym.Env):
    """
    Multi-Period Newsvendor with Lead Times

    The MPNV requires meeting stochastic demand by having sufficient
    inventory on hand to satisfy customers. The inventory orders are not
    instantaneous and have multi-period leadtimes. Additionally, there are
    costs associated with holding unsold inventory, however unsold inventory
    expires at the end of each period.

    Observation:
        Type: Box 
        State Vector: S = (p, c, h, k, mu, x_l, x_l-1)
        p = price
        c = cost
        h = holding cost
        k = lost sales penalty
        mu = mean of demand distribution
        x_l = order quantities in the queue

    Actions:
        Type: Box
        Amount of product to order.

    Reward:
        Sales minus discounted purchase price, minus holding costs for
        unsold product or penalties associated with insufficient inventory.

    Initial State:
        Parameters p, c, h, k, and mu, with no inventory in the pipeline.

    Episode Termination:
        Termination occurs after the maximum number of time steps is reached
        (40 by default).
    """

    def __init__(self, *args, **kwargs):
        """TODO: Implement this function"""
        # Assign configuration parameters
        assign_env_config(kwargs, self)
        
        # Default parameters
        self.price = kwargs.get('price', 1.0)
        self.cost = kwargs.get('cost', 0.5)
        self.holding_cost = kwargs.get('holding_cost', 0.1)
        self.lost_sales_penalty = kwargs.get('lost_sales_penalty', 0.1)
        self.mu = kwargs.get('mu', 10)  # mean demand
        self.lead_time = kwargs.get('lead_time', 1)
        self.max_time = kwargs.get('max_time', 40)
        self.seed = kwargs.get('seed', None)
        
        # Set random seed if provided
        if self.seed is not None:
            np.random.seed(self.seed)
        
        # Action space: order quantity (continuous)
        # Maximum order is set to 2*mu to allow for high demand periods
        self.action_space = spaces.Box(
            low=0, 
            high=2 * self.mu, 
            shape=(1,), 
            dtype=np.float32
        )
        
        # Observation space: parameters + pipeline inventory
        # State: (p, c, h, k, mu, x_l, x_l-1, ..., x_1)
        # where x_l is the order that will arrive in lead_time periods
        obs_dim = 5 + self.lead_time  # 5 parameters + lead_time pipeline values
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(obs_dim,), 
            dtype=np.float32
        )
        
        # Initialize state variables
        self.t = 0
        self.inventory = 0
        self.pipeline = np.zeros(self.lead_time, dtype=np.float32)
        
        self._reset()

    def _STEP(self, action):
        """Execute one time step of the environment."""
        # Get order quantity (ensure non-negative)
        order_quantity = float(np.maximum(action[0], 0))
        
        # Add new order to the front of the pipeline
        # Shift existing orders forward in time
        self.pipeline = np.roll(self.pipeline, 1)
        self.pipeline[0] = order_quantity
        
        # Receive inventory from orders that have arrived
        # Orders arrive after lead_time periods
        if self.lead_time > 0:
            received = self.pipeline[self.lead_time - 1]
            self.pipeline[self.lead_time - 1] = 0
        else:
            # No lead time, order arrives immediately
            received = order_quantity
        
        # Add received inventory to on-hand inventory
        self.inventory += received
        
        # Generate stochastic demand (Poisson distribution)
        demand = np.random.poisson(self.mu)
        
        # Calculate sales (cannot sell more than demand or inventory)
        sales = min(self.inventory, demand)
        
        # Update inventory
        self.inventory -= sales
        
        # Calculate lost sales (unmet demand)
        lost_sales = demand - sales
        
        # Calculate reward components
        revenue = sales * self.price
        purchase_cost = order_quantity * self.cost
        holding_cost = self.inventory * self.holding_cost
        penalty = lost_sales * self.lost_sales_penalty
        
        # Total reward: revenue - costs - penalties
        reward = revenue - purchase_cost - holding_cost - penalty
        
        # Inventory expires at end of period (unsold inventory is lost)
        self.inventory = 0
        
        # Increment time step
        self.t += 1
        
        # Check termination
        done = self.t >= self.max_time
        
        # Additional info
        info = {
            'demand': demand,
            'sales': sales,
            'lost_sales': lost_sales,
            'inventory': self.inventory,
            'order_quantity': order_quantity,
            'revenue': revenue,
            'purchase_cost': purchase_cost,
            'holding_cost': holding_cost,
            'penalty': penalty
        }
        
        return self._get_state(), reward, done, info

    def _RESET(self):
        """Reset the environment to initial state."""
        self.t = 0
        self.inventory = 0
        self.pipeline = np.zeros(self.lead_time, dtype=np.float32)
        return self._get_state()
    
    def _get_state(self):
        """Get the current state observation."""
        # State: (p, c, h, k, mu, x_l, x_l-1, ..., x_1)
        state = np.array([
            self.price,
            self.cost,
            self.holding_cost,
            self.lost_sales_penalty,
            self.mu
        ], dtype=np.float32)
        
        # Add pipeline orders
        # Pipeline[0] is the most recent order, pipeline[-1] arrives soonest
        # We want x_l (arrives in lead_time periods) to x_1 (arrives next period)
        if self.lead_time > 0:
            # Reverse to get x_l, x_l-1, ..., x_1 order
            pipeline_state = self.pipeline[::-1]
            state = np.concatenate([state, pipeline_state])
        
        return state

    def reset(self):
        """TODO: Implement this function"""
        return self._RESET()

    def step(self, action):
        """TODO: Implement this function"""
        return self._STEP(action)