'''
Multi-period inventory management
Hector Perez, Christian Hubbs, Owais Sarwar
4/14/2020
'''

import gym
import itertools
import numpy as np
from scipy.stats import *
from or_gym.utils import assign_env_config
from collections import deque

class InvManagementMasterEnv(gym.Env):
    """
    The supply chain environment is structured as follows:
    
    It is a multi-period multi-echelon production-inventory system for a single non-perishable product that is sold only
    in discrete quantities. Each stage in the supply chain consists of an inventory holding area and a production area.
    The exception are the first stage (retailer: only inventory area) and the last stage (raw material transformation
    plant: only production area, with unlimited raw material availability). The inventory holding area holds the inventory
    necessary to produce the material at that stage. One unit of inventory produces one unit of product at each stage.
    There are lead times between the transfer of material from one stage to the next. The outgoing material from stage i 
    is the feed material for production at stage i-1. Stages are numbered in ascending order: Stages = {0, 1, ..., M} 
    (i.e. m = 0 is the retailer). Production at each stage is bounded by the stage's production capacity and the available
    inventory.
        
    At the beginning of each time period, the following sequence of events occurs:
    
    0) Stages 0 through M-1 place replenishment orders to their respective suppliers. Replenishment orders are filled
        according to available production capacity and available inventory at the respective suppliers.
    1) Stages 0 through M-1 receive incoming inventory replenishment shipments that have made it down the product pipeline
        after the stage's respective lead time.
    2) Customer demand occurs at stage 0 (retailer). It is sampled from a specified discrete probability distribution.
    3) Demand is filled according to available inventory at stage 0.
    4) Option: one of the following occurs,
        a) Unfulfilled sales and replenishment orders are backlogged at a penalty. 
            Note: Backlogged sales take priority in the following period.
        b) Unfulfilled sales and replenishment orders are lost with a goodwill loss penalty. 
    5) Surpluss inventory is held at each stage at a holding cost.
        
    """

    def __init__(self, *args, **kwargs):
        """
        periods = [positive integer] number of periods in simulation.
        I0 = [non-negative integer; dimension |Stages|-1] initial inventories for each stage.
        p = [positive float] unit price for final product.
        r = [non-negative float; dimension |Stages|] unit cost for replenishment orders at each stage.
        k = [non-negative float; dimension |Stages|] backlog cost or goodwill loss (per unit) for unfulfilled orders (demand or replenishment orders).
        h = [non-negative float; dimension |Stages|-1] unit holding cost for excess on-hand inventory at each stage.
            (Note: does not include pipeline inventory).
        c = [positive integer; dimension |Stages|-1] production capacities for each suppliers (stages 1 through |Stage|).
        L = [non-negative integer; dimension |Stages|-1] lead times in betwen stages.
        backlog = [boolean] are unfulfilled orders backlogged? True = backlogged, False = lost sales.
        dist = [integer] value between 1 and 4. Specifies distribution for customer demand.
            1: poisson distribution
            2: binomial distribution
            3: uniform random integer
            4: geometric distribution
            5: user supplied demand values
        dist_param = [dictionary] named values for parameters fed to statistical distribution.
            poisson: {'mu': <mean value>}
            binom: {'n': <mean value>, 'p': <probability between 0 and 1 of getting the mean value>}
            raindint: {'low' = <lower bound>, 'high': <upper bound>}
            geom: {'p': <probability. Outcome is the number of trials to success>}
        alpha = [float in range (0,1]] discount factor to account for the time value of money
        seed_int = [integer] seed for random state.
        user_D = [list] user specified demand for each time period in simulation
        """
        # Assign configuration parameters
        env_config = kwargs.get('env_config', {})
        assign_env_config(self, env_config, kwargs)
        
        # Set default parameters
        self.periods = getattr(self, 'periods', 30)
        self.num_stages = getattr(self, 'num_stages', 4)
        self.I0 = getattr(self, 'I0', np.zeros(self.num_stages-1, dtype=int))
        self.p = getattr(self, 'p', 1.0)
        self.r = getattr(self, 'r', np.zeros(self.num_stages))
        self.k = getattr(self, 'k', np.zeros(self.num_stages))
        self.h = getattr(self, 'h', np.zeros(self.num_stages-1))
        self.c = getattr(self, 'c', np.ones(self.num_stages-1, dtype=int) * 10)
        self.L = getattr(self, 'L', np.zeros(self.num_stages-1, dtype=int))
        self.backlog = getattr(self, 'backlog', True)
        self.dist = getattr(self, 'dist', 1)
        self.dist_param = getattr(self, 'dist_param', {'mu': 10})
        self.alpha = getattr(self, 'alpha', 1.0)
        self.seed_int = getattr(self, 'seed_int', None)
        self.user_D = getattr(self, 'user_D', None)
        
        # Derived parameters
        self.num_periods = self.periods
        self.supply_capacity = self.c.copy()
        self.pipeline_length = np.sum(self.L) + (self.num_stages - 1)
        
        # Action space: number of units to order from each supplier (stages 0 to M-1)
        # Each action is the number of units to request
        self.action_space = gym.spaces.Box(
            low=0,
            high=self.supply_capacity,
            dtype=np.int32
        )
        
        # Observation space: inventory position at each stage + pipeline inventory
        # State includes: on-hand inventory, pipeline inventory, and backlog at each stage
        if self.backlog:
            self.observation_space = gym.spaces.Box(
                low=-np.ones(self.pipeline_length + self.num_stages - 1) * self.num_periods * self.supply_capacity.max(),
                high=np.ones(self.pipeline_length + self.num_stages - 1) * self.num_periods * self.supply_capacity.max(),
                dtype=np.int32
            )
        else:
            self.observation_space = gym.spaces.Box(
                low=np.zeros(self.pipeline_length + self.num_stages - 1),
                high=np.ones(self.pipeline_length + self.num_stages - 1) * self.num_periods * self.supply_capacity.max(),
                dtype=np.int32
            )
        
        # Initialize state variables
        self.t = 0  # Current time period
        self.state = None
        self.I = None  # On-hand inventory
        self.T = None  # Pipeline inventory
        self.R = None  # Replenishment orders
        self.D = None  # Customer demand
        self.S = None  # Sales
        self.B = None  # Backlog
        self.LS = None  # Lost sales
        self.P = None  # Profit
        self.inventory_position = None
        
        # For user-specified demand
        self.user_D_ptr = 0
        
        # Random state
        self.rs = np.random.RandomState(self.seed_int)

    def seed(self, seed=None):
        """
        Set random number generation seed
        """
        self.seed_int = seed
        self.rs = np.random.RandomState(seed)
        return [seed]

    def _RESET(self):
        """
        Create and initialize all variables and containers.
        Nomenclature:
            I = On hand inventory at the start of each period at each stage (except last one).
            T = Pipeline inventory at the start of each period at each stage (except last one).
            R = Replenishment order placed at each period at each stage (except last one).
            D = Customer demand at each period (at the retailer)
            S = Sales performed at each period at each stage.
            B = Backlog at each period at each stage.
            LS = Lost sales at each period at each stage.
            P = Total profit at each stage.
        """
        self.t = 0
        self.user_D_ptr = 0
        
        # Initialize on-hand inventory (stages 0 to M-1)
        self.I = self.I0.copy().astype(float)
        
        # Initialize pipeline inventory
        # Pipeline inventory is tracked per stage and per time step in lead time
        self.T = np.zeros((self.num_stages - 1, np.max(self.L) + 1) if np.max(self.L) > 0 else 1)
        
        # Initialize other tracking variables
        num_periods = self.periods
        num_stages = self.num_stages
        
        self.R = np.zeros((num_periods, num_stages - 1))
        self.D = np.zeros(num_periods)
        self.S = np.zeros((num_periods, num_stages))
        self.B = np.zeros((num_periods, num_stages))
        self.LS = np.zeros((num_periods, num_stages))
        self.P = np.zeros(num_periods)
        
        # Initialize state
        self._update_state()
        
        return self.state

    def _update_state(self):
        """Update the current state representation"""
        # State includes: on-hand inventory, pipeline inventory, and backlog
        # Flatten pipeline inventory
        pipeline_vec = self.T.flatten()
        
        # Get backlog (only for backlog case)
        if self.backlog:
            backlog_vec = self.B[self.t] if self.t > 0 else np.zeros(self.num_stages)
        else:
            backlog_vec = np.zeros(self.num_stages)
        
        # Combine on-hand inventory, pipeline, and backlog
        # On-hand inventory is for stages 0 to M-1
        on_hand = self.I[:self.num_stages-1]
        
        self.state = np.concatenate([on_hand, pipeline_vec, backlog_vec[:self.num_stages-1]])
        self.state = self.state.astype(np.int32)
        
        # Update inventory position for base-stock policy
        self._update_base_stock_policy_state()

    def _update_base_stock_policy_state(self):
        """
        Get current state of the system: Inventory position at each echelon
        Inventory at hand + Pipeline inventory - backlog up to the current stage 
        (excludes last stage since no inventory there, nor replenishment orders placed there).
        """
        # Inventory position = on-hand inventory + pipeline inventory - backlog
        pipeline_sum = np.sum(self.T, axis=1) if self.T.size > 0 else np.zeros(self.num_stages - 1)
        
        # Backlog at current period (if any)
        current_backlog = self.B[self.t] if self.t > 0 else np.zeros(self.num_stages)
        
        # Inventory position for stages 0 to M-1
        self.inventory_position = self.I[:self.num_stages-1] + pipeline_sum - current_backlog[:self.num_stages-1]

    def _STEP(self, action):
        """
        Take a step in time in the multiperiod inventory management problem.
        action = [integer; dimension |Stages|-1] number of units to request from suppliers (last stage makes no requests)
        """
        t = self.t
        
        # Ensure action is an array
        action = np.array(action, dtype=int).flatten()
        
        # Clip action to be within capacity
        action = np.clip(action, 0, self.supply_capacity)
        
        # Store the action
        self.R[t] = action
        
        # Step 1: Receive incoming inventory from pipeline (after lead time)
        # For each stage, receive inventory that has completed the lead time
        received = np.zeros(self.num_stages - 1)
        for i in range(self.num_stages - 1):
            if self.L[i] > 0 and self.T[i, self.L[i]] > 0:
                received[i] = self.T[i, self.L[i]]
                self.T[i, self.L[i]] = 0
        
        # Add received inventory to on-hand inventory
        self.I += received
        
        # Step 2: Generate customer demand
        if self.user_D is not None and self.user_D_ptr < len(self.user_D):
            demand = self.user_D[self.user_D_ptr]
            self.user_D_ptr += 1
        else:
            demand = self._sample_demand()
        
        self.D[t] = demand
        
        # Step 3: Process demand at stage 0 (retailer)
        # First, try to fill demand from on-hand inventory
        sales = min(demand, self.I[0])
        self.I[0] -= sales
        self.S[t, 0] = sales
        
        # Remaining demand
        unmet_demand = demand - sales
        
        # Step 4: Handle unfulfilled demand (backlog or lost sales)
        if self.backlog:
            # Backlog the unfulfilled demand
            self.B[t, 0] = unmet_demand
        else:
            # Lost sales
            self.LS[t, 0] = unmet_demand
        
        # Step 5: Process replenishment orders for stages 1 to M-1
        # Each stage i orders from stage i+1
        for i in range(self.num_stages - 1):
            # Get the order quantity for this stage
            order = action[i]
            
            # Determine how much can be fulfilled
            # Available = on-hand inventory + production capacity
            available = self.I[i+1] + self.c[i] if i+1 < self.num_stages - 1 else self.c[i]
            
            # Actually, for stage i+1 (supplier), it uses its inventory to fulfill the order
            # The supplier's inventory is at stage i+1
            if i+1 < self.num_stages - 1:
                supplier_inventory = self.I[i+1]
            else:
                # Last stage (raw material) has unlimited raw material
                supplier_inventory = float('inf')
            
            # Fulfill what we can
            fulfilled = min(order, supplier_inventory)
            
            # Update supplier inventory
            if i+1 < self.num_stages - 1:
                self.I[i+1] -= fulfilled
            
            # Remaining order unfilled
            unfilled_order = order - fulfilled
            
            # Record sales at this stage
            self.S[t, i+1] = fulfilled
            
            # Handle unfilled replenishment orders
            if self.backlog:
                self.B[t, i+1] = unfilled_order
            else:
                self.LS[t, i+1] = unfilled_order
        
        # Step 6: Place new orders into pipeline
        # For each stage, the ordered quantity goes into the pipeline
        for i in range(self.num_stages - 1):
            if self.L[i] > 0:
                # Add to pipeline at position 0
                self.T[i, 0] += action[i]
            else:
                # Immediate delivery
                self.I[i] += action[i]
        
        # Step 7: Calculate costs and profits
        # Revenue from sales at retailer
        revenue = self.S[t, 0] * self.p
        
        # Production/replenishment costs
        replenishment_cost = 0
        for i in range(self.num_stages - 1):
            replenishment_cost += action[i] * self.r[i]
        
        # Holding costs (on-hand inventory)
        holding_cost = np.sum(self.I * self.h)
        
        # Backlog or lost sales penalty
        if self.backlog:
            penalty = np.sum(self.B[t] * self.k)
        else:
            penalty = np.sum(self.LS[t] * self.k)
        
        # Total profit (or cost, negative profit)
        self.P[t] = revenue - replenishment_cost - holding_cost - penalty
        
        # Step 8: Advance time
        self.t += 1
        
        # Update state
        self._update_state()
        
        # Check if done
        done = self.t >= self.periods
        
        # Info dictionary
        info = {
            'period': t,
            'revenue': revenue,
            'replenishment_cost': replenishment_cost,
            'holding_cost': holding_cost,
            'penalty': penalty,
            'profit': self.P[t],
            'demand': demand,
            'sales': self.S[t, 0],
            'backlog': self.B[t, 0] if self.backlog else 0,
            'lost_sales': self.LS[t, 0] if not self.backlog else 0
        }
        
        return self.state, self.P[t], done, info

    def _sample_demand(self):
        """Sample demand from the specified distribution"""
        if self.dist == 1:  # Poisson
            mu = self.dist_param.get('mu', 10)
            return poisson.rvs(mu, random_state=self.rs)
        elif self.dist == 2:  # Binomial
            n = self.dist_param.get('n', 20)
            p = self.dist_param.get('p', 0.5)
            return binom.rvs(n, p, random_state=self.rs)
        elif self.dist == 3:  # Uniform random integer
            low = self.dist_param.get('low', 1)
            high = self.dist_param.get('high', 20)
            return self.rs.randint(low, high + 1)
        elif self.dist == 4:  # Geometric
            p = self.dist_param.get('p', 0.5)
            return geom.rvs(p, random_state=self.rs)
        elif self.dist == 5:  # User supplied - handled elsewhere
            return 0
        else:
            return 10  # Default

    def sample_action(self):
        """
        Generate an action by sampling from the action_space
        """
        return self.action_space.sample()

    def base_stock_action(self, z):
        """
        Sample action (number of units to request) based on a base-stock policy (order up to z policy)
        z = [integer list; dimension |Stages| - 1] base stock level (no inventory at the last stage)
        """
        z = np.array(z, dtype=int).flatten()
        
        # Ensure z has the right size
        if len(z) < self.num_stages - 1:
            z = np.pad(z, (0, self.num_stages - 1 - len(z)), mode='constant')
        
        # Calculate order up to policy
        # Order = base stock level - inventory position
        order = np.maximum(z - self.inventory_position, 0)
        
        # Clip to capacity
        order = np.clip(order, 0, self.supply_capacity)
        
        return order

    def step(self, action):
        """TODO: Implement this function"""
        return self._STEP(action)

    def reset(self):
        """TODO: Implement this function"""
        return self._RESET()
        
class InvManagementBacklogEnv(InvManagementMasterEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
class InvManagementLostSalesEnv(InvManagementMasterEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backlog = False
        self.observation_space = gym.spaces.Box(
            low=np.zeros(self.pipeline_length), # Never goes negative without backlog
            high=np.ones(self.pipeline_length)*self.supply_capacity.max()*self.num_periods, dtype=np.int32)