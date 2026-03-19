import numpy as np
import gym
from gym import spaces, logger
from gym.utils import seeding
from or_gym.utils import assign_env_config
import copy

class VMPackingEnv(gym.Env):
    """
    Online VM Packing Problem

    The VM Packing Problem (VMPP) is a combinatorial optimization problem which
    requires the user to select from a series of physical machines (PM's) to
    send a virtual machine process to. Each VM process is characterized by
    two values, the memory and compute of the process. These are normalized
    by the PM capacities to range between 0-1. 

    Observation:
        Type: Tuple, Discrete
        [0][:, 0]: Binary indicator for open PM's
        [0][:, 1]: CPU load of PM's
        [0][:, 2]: Memory load of PM's
        [1][0]: Current CPU demand
        [1][1]: Current memory demand

    Actions:
        Type: Discrete
        Integer of PM number to send VM to that PM

    Reward:
        Negative of the waste, which is the difference between the current
        size and excess space on the PM.

    Starting State:
        No open PM's and random starting item
        
    Episode Termination:
        When invalid action is selected, attempt to overload VM, or step
        limit is reached.
    """

    def __init__(self, *args, **kwargs):
        """TODO: Implement this function"""
        # Assign environment configuration
        assign_env_config(self, kwargs)
        
        # Set default parameters
        self.n_pms = getattr(self, 'n_pms', 10)
        self.step_limit = getattr(self, 'step_limit', 100)
        self.tol = getattr(self, 'tol', 1e-5)
        self.mask = getattr(self, 'mask', True)
        
        # Load indices for CPU and memory (columns 1 and 2)
        self.load_idx = [1, 2]
        
        # Action space: discrete choice of PMs
        self.action_space = spaces.Discrete(self.n_pms)
        
        # Observation space
        # PM state: n_pms x 3 (indicator, CPU, memory)
        # Demand: 2 (CPU, memory)
        pm_obs_space = spaces.Box(low=0, high=1, shape=(self.n_pms, 3), dtype=np.float32)
        demand_obs_space = spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Tuple((pm_obs_space, demand_obs_space))
        
        # Seed for reproducibility
        self.seed()
        
        # Initialize state
        self.state = None
        self.current_step = 0
        self.assignment = {}
        self.demand = None
        self.durations = None

    def seed(self, seed=None):
        """Set random seed"""
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def _RESET(self):
        """TODO: Implement this function"""
        self.current_step = 0
        self.assignment = {}
        self.demand = self.generate_demand()
        self.durations = generate_durations(self.demand)
        
        # Initial state: no open PMs, all zeros
        pm_state = np.zeros((self.n_pms, 3), dtype=np.float32)
        demand = self.demand[0]
        
        self.state = {
            "state": (pm_state, demand),
            "action_mask": np.ones(self.n_pms),
            "avail_actions": np.ones(self.n_pms)
        }
        
        # Update action mask for initial state
        self._update_action_mask(pm_state, demand)
        
        return self.state["state"]

    def _STEP(self, action):
        """TODO: Implement this function"""
        pm_state = self.state["state"][0].copy()
        demand = self.state["state"][1].copy()
        
        done = False
        reward = 0
        
        # Check for invalid action
        if action < 0 or action >= self.n_pms:
            logger.warn("Invalid action: {}".format(action))
            reward = -1000
            done = True
        # Check if VM would exceed PM capacity
        elif any(pm_state[action, 1:] + demand > 1 + self.tol):
            logger.warn("VM does not fit in PM {}".format(action))
            reward = -1000
            done = True
        else:
            # Assign VM to PM
            if pm_state[action, 0] == 0:
                # Open PM if closed
                pm_state[action, 0] = 1
            
            # Add load to PM
            pm_state[action, self.load_idx] += demand
            
            # Calculate reward: negative of waste
            # Waste is the difference between used space and ideal packing
            # Using the formula from TempVMPackingEnv
            reward = np.sum(pm_state[:, 0] * (pm_state[:, 1:].sum(axis=1) - 2))
            
            # Record assignment
            self.assignment[self.current_step] = action
        
        # Remove processes whose duration has ended
        if self.current_step in self.durations.values():
            for process, duration in self.durations.items():
                if duration == self.current_step:
                    # Find PM where process was assigned
                    pm = self.assignment.get(process)
                    if pm is not None:
                        # Remove process from PM
                        pm_state[pm, self.load_idx] -= self.demand[process]
                        # Shut down PMs if empty
                        if pm_state[pm, 1:].sum() == 0:
                            pm_state[pm, 0] = 0
        
        # Increment step
        self.current_step += 1
        
        # Check step limit
        if self.current_step >= self.step_limit:
            done = True
        
        # Update state
        self.update_state(pm_state)
        
        return self.state["state"], reward, done, {}

    def update_state(self, pm_state):
        """TODO: Implement this function"""
        # Get current demand
        step = self.current_step if self.current_step < self.step_limit else self.step_limit - 1
        demand = self.demand[step]
        
        # Stack PM state and demand for observation
        data_center = np.vstack([pm_state, demand])
        data_center = np.where(data_center > 1, 1, data_center)  # Fix rounding errors
        
        self.state["state"] = (pm_state, demand)
        
        # Update action mask
        self._update_action_mask(pm_state, demand)
        
        # Available actions are all PMs
        self.state["avail_actions"] = np.ones(self.n_pms)

    def _update_action_mask(self, pm_state, demand):
        """Update action mask based on PM capacity"""
        if self.mask:
            # Check which PMs can accommodate the demand
            action_mask = (pm_state[:, 1:] + demand) <= 1
            self.state["action_mask"] = (action_mask.sum(axis=1) == 2).astype(int)
        else:
            self.state["action_mask"] = np.ones(self.n_pms)

    def sample_action(self):
        """TODO: Implement this function"""
        if self.mask:
            # Sample only from valid actions
            valid_actions = np.where(self.state["action_mask"] == 1)[0]
            if len(valid_actions) > 0:
                return self.np_random.choice(valid_actions)
            else:
                # No valid actions - return random
                return self.np_random.randint(0, self.n_pms)
        else:
            return self.np_random.randint(0, self.n_pms)

    def generate_demand(self):
        """TODO: Implement this function"""
        # Generate random VM demands
        # Each VM has CPU and memory requirements normalized to [0, 1]
        demands = np.random.uniform(low=0.05, high=0.4, size=(self.step_limit, 2))
        demands = demands.astype(np.float32)
        return demands

    def step(self, action):
        """TODO: Implement this function"""
        return self._STEP(action)

    def reset(self):
        """TODO: Implement this function"""
        return self._RESET()

class TempVMPackingEnv(VMPackingEnv):
    '''
    Online Temporary VM Packing Problem

    The VM Packing Problem (VMPP) is a combinatorial optimization problem which
    requires the user to select from a series of physical machines (PM's) to
    send a virtual machine process to. Each VM process is characterized by
    two values, the memory and compute of the process. These are normalized
    by the PM capacities to range between 0-1. 

    Observation:
        Type: Tuple, Discrete
        [0][:, 0]: Binary indicator for open PM's
        [0][:, 1]: CPU load of PM's
        [0][:, 2]: Memory load of PM's
        [1][0]: Current CPU demand
        [1][1]: Current memory demand

    Actions:
        Type: Discrete
        Integer of PM number to send VM to that PM

    Reward:
        Negative of the waste, which is the difference between the current
        size and excess space on the PM.

    Starting State:
        No open PM's and random starting item
        
    Episode Termination:
        When invalid action is selected, attempt to overload VM, or step
        limit is reached.
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()       
        self.state = self.reset()

    def step(self, action):
        done = False
        pm_state = self.state["state"][:-1]
        demand = self.state["state"][-1, 1:]
        
        if action < 0 or action >= self.n_pms:
            raise ValueError("Invalid action: {}".format(action))
            
        elif any(pm_state[action, 1:] + demand > 1 + self.tol):
            # Demand doesn't fit into PM
            reward = -1000
            done = True
        else:
            if pm_state[action, 0] == 0:
                # Open PM if closed
                pm_state[action, 0] = 1
            pm_state[action, self.load_idx] += demand
            reward = np.sum(pm_state[:, 0] * (pm_state[:,1:].sum(axis=1) - 2))
            self.assignment[self.current_step] = action

        # Remove processes
        if self.current_step in self.durations.values():
            for process in self.durations.keys():
                # Remove process from PM
                if self.durations[process] == self.current_step:
                    pm = self.assignment[process] # Find PM where process was assigned
                    pm_state[pm, self.load_idx] -= self.demand[process]
                    # Shut down PM's if state is 0
                    if pm_state[pm, self.load_idx].sum() == 0:
                        pm_state[pm, 0] = 0
            
        self.current_step += 1
        if self.current_step >= self.step_limit:
            done = True
        self.update_state(pm_state)
        return self.state, reward, done, {}
    
    def update_state(self, pm_state):
        # Make action selection impossible if the PM would exceed capacity
        step = self.current_step if self.current_step < self.step_limit else self.step_limit-1
        data_center = np.vstack([pm_state, self.demand[step]])
        data_center = np.where(data_center>1,1,data_center) # Fix rounding errors
        self.state["state"] = data_center
        self.state["action_mask"] = np.ones(self.n_pms)
        self.state["avail_actions"] = np.ones(self.n_pms)
        if self.mask:
            action_mask = (pm_state[:, 1:] + self.demand[step, 1:]) <= 1
            self.state["action_mask"] = (action_mask.sum(axis=1)==2).astype(int)
        
    def _RESET(self):
        self.current_step = 0
        self.assignment = {}
        self.demand = self.generate_demand()
        self.durations = generate_durations(self.demand)
        self.state = (np.zeros((self.n_pms, 3)), self.demand[0])
        return self.state

    def step(self, action):
        return self._STEP(action)

    def reset(self):
        return self._RESET()

def generate_durations(demand):
    # duration_params = np.array([ 6.53563303e-02,  5.16222242e+01,  4.05028032e+06, -4.04960880e+06])
    return {i: np.random.randint(low=i+1, high=len(demand)+1)
        for i, j in enumerate(demand)}

def gaussian_model(params, x):
    return params[2] * np.exp(-0.5*((x - params[0]) / params[1]) ** 2) + params[3]