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
    '''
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
    '''
    def __init__(self, *args, **kwargs):
            """TODO: Implement this function"""
            # Environment configuration
            self.lead_time = kwargs.get('lead_time', 1)
            self.periods = kwargs.get('periods', 40)
            self.max_inventory = kwargs.get('max_inventory', 100)
        
            # Cost parameters
            self.p_max = kwargs.get('p_max', 10)
            self.h_max = kwargs.get('h_max', 5)
            self.k_max = kwargs.get('k_max', 10)
            self.mu_max = kwargs.get('mu_max', 50)
            self.gamma = kwargs.get('gamma', 0.9)
        
            # Observation dimension: (p, c, h, k, mu, x_l, x_l-1, ..., x_1)
            self.obs_dim = 5 + self.lead_time
        
            # Define action and observation spaces
            self.action_space = spaces.Box(
                low=0, 
                high=self.max_inventory, 
                shape=(1,), 
                dtype=np.float32
            )
            self.observation_space = spaces.Box(
                low=-np.inf, 
                high=np.inf, 
                shape=(self.obs_dim,), 
                dtype=np.float32
            )
        
            # Initialize state variables
            self.step_count = 0
            self.step_limit = self.periods
            self.state = None
        
            # Seed for reproducibility
            self.seed(kwargs.get('seed', None))
        
            # Assign environment config if provided
            assign_env_config(kwargs, self)

    def _STEP(self, action):
        done = False
        order_qty = max(0, # Ensure order > 0
            min(action, self.max_inventory - self.state[5:].sum())) # Cap inventory
        demand = np.random.poisson(self.mu)
        inventory = self.state[5:]
        if self.lead_time == 0: # No lead time -> instant fulfillment
            inv_on_hand = order_qty
        else:
            inv_on_hand = inventory[0]
        sales = min(inv_on_hand, demand) * self.price
        excess_inventory = max(0, inv_on_hand - demand)
        short_inventory = max(0, demand - inv_on_hand)
        purchase_cost = excess_inventory * self.cost * order_qty * \
            self.gamma ** self.lead_time
        holding_cost = excess_inventory * self.h
        lost_sales_penalty = short_inventory * self.k
        reward = sales - purchase_cost - holding_cost - lost_sales_penalty

        # Update state, note inventory on hand expires at each time step
        new_inventory = np.zeros(self.lead_time)
        new_inventory[:-1] += inventory[1:]
        new_inventory[-1] += order_qty
        self.state = np.hstack([self.state[:5], new_inventory] , dtype=np.float32)

        self.step_count += 1
        if self.step_count >= self.step_limit:
            done = True
        if isinstance(reward, Iterable):
            # TODO: Sometimes reward is np.array with one entry
            reward = sum(reward)

        return self.state, reward, done, {}

    def _RESET(self):
        # Randomize costs
        self.price = max(1, np.random.rand() * self.p_max)
        self.cost = max(1, np.random.rand() * self.price)
        self.h = np.random.rand() * min(self.cost, self.h_max)
        self.k = np.random.rand() * self.k_max
        self.mu = np.random.rand() * self.mu_max
        self.state = np.zeros(self.obs_dim, dtype=np.float32)
        self.state[:5] = np.array([self.price, self.cost, self.h,
            self.k, self.mu])

        self.step_count = 0

        return self.state

    def reset(self):
        return self._RESET()

    def step(self, action):
        return self._STEP(action)