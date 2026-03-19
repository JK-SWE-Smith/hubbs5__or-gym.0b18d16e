import numpy as np
import gym
from gym import spaces
from or_gym import utils
from copy import copy, deepcopy
import matplotlib.pyplot as plt

class TSPEnv(gym.Env):
    """
    Bi-directional connections and uniform cost

    This version of the TSP uses a sparse graph with uniform cost.
    The goal is to minimize the cost to traverse all of the nodes in the
    network. All connections are bi-directional meaning if a connection
    between nodes n and m exist, then the agent can move in either direction.
    The network is randomly generated with N nodes when the environment is
    initialized using or_gym.make(). 
    
    TSP-v0 allows repeat visits to nodes with no additional penalty beyond
    the nominal movement cost.

    Observation:
        

    Actions:
        Type: Discrete
        0: move to node 0
        1: move to node 1
        2: ...

    Action Masking (optional):
        Masks non-existent connections, otherwise a large penalty is imposed
        on the agent.

    Reward:
        Cost of moving from node to node or large negative penalty for
        attempting to move to a node via a non-existent connection.

    Starting State:
        Random node

    Episode Termination:
        All nodes have been visited or the maximimum number of steps (2N)
        have been reached.
    """

    def __init__(self, *args, **kwargs):
        """TODO: Implement this function"""
        self.N = 50
        self.invalid_action_cost = -100
        self.mask = False
        self.connection_prob = 0.5  # Probability of connection between nodes
        self.move_cost = 1  # Uniform cost for valid moves
        utils.assign_env_config(self, kwargs)
        
        self.nodes = np.arange(self.N)
        self.coords = self._generate_coordinates()
        self.adjacency_matrix = self._generate_adjacency_matrix()
        
        self.obs_dim = 1 + self.N
        obs_space = spaces.Box(-1, self.N, shape=(self.obs_dim,), dtype=np.int32)
        if self.mask:
            self.observation_space = spaces.Dict({
                "action_mask": spaces.Box(0, 1, shape=(self.N,), dtype=np.int8),
                "avail_actions": spaces.Box(0, 1, shape=(self.N,), dtype=np.int8),
                "state": obs_space
            })
        else:
            self.observation_space = obs_space

        self.action_space = spaces.Discrete(self.N)
        
        self.reset()

    def _STEP(self, action):
        done = False
        # Check if the action is valid (connection exists)
        if self.adjacency_matrix[self.current_node, action] == 0:
            # Invalid connection
            reward = self.invalid_action_cost
            done = True
        else:
            # Valid move
            reward = self.move_cost
            self.current_node = action
            self.visit_log[self.current_node] = 1
            
        self.state = self._update_state()
        self.step_count += 1
        
        # Check if all nodes have been visited
        unique_visits = self.visit_log.sum()
        if unique_visits == self.N:
            done = True
        
        # Check if maximum steps reached
        if self.step_count >= 2 * self.N:
            done = True
            
        return self.state, reward, done, {}

    def _RESET(self):
        self.step_count = 0
        self.current_node = np.random.choice(self.nodes)
        self.visit_log = np.zeros(self.N)
        self.visit_log[self.current_node] = 1
        
        self.state = self._update_state()
        return self.state

    def _update_state(self):
        mask = np.where(self.visit_log == 0, 0, 1)
        # For TSPEnv, we also want to mask non-existent connections
        if self.current_node is not None:
            connection_mask = self.adjacency_matrix[self.current_node].astype(np.int8)
            mask = mask * connection_mask
        
        obs = np.hstack([self.current_node, mask])
        if self.mask:
            state = {
                "avail_actions": np.ones(self.N),
                "action_mask": mask,
                "state": obs
            }
        else:
            state = obs.copy()
        return state

    def _generate_connections(self):
        """Generate random sparse connections between nodes"""
        connections = []
        for i in range(self.N):
            for j in range(i + 1, self.N):
                if np.random.rand() < self.connection_prob:
                    connections.append((i, j))
        return connections

    def _generate_adjacency_matrix(self):
        """Create adjacency matrix from connections"""
        connections = self._generate_connections()
        adj = np.zeros((self.N, self.N), dtype=np.int8)
        for i, j in connections:
            adj[i, j] = 1
            adj[j, i] = 1  # Bi-directional
        return adj

    def _generate_coordinates(self):
        """Generate random 2D coordinates for each node"""
        return np.vstack([np.random.rand(self.N), np.random.rand(self.N)])

    def _get_node_distance(self, N0, N1):
        """Calculate Euclidean distance between two nodes"""
        if isinstance(N0, (int, np.integer)):
            N0 = self.coords[:, N0]
        if isinstance(N1, (int, np.integer)):
            N1 = self.coords[:, N1]
        return np.sqrt(np.sum((N0 - N1) ** 2))

    def plot_network(self, offset=(0.02, 0.02)):
        """Plot the network graph"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Plot nodes
        ax.scatter(self.coords[0], self.coords[1], s=100, zorder=5)
        
        # Label nodes
        for i in range(self.N):
            ax.annotate(str(i), (self.coords[0, i] + offset[0], 
                                 self.coords[1, i] + offset[1]),
                       fontsize=8)
        
        # Plot edges
        for i in range(self.N):
            for j in range(i + 1, self.N):
                if self.adjacency_matrix[i, j] == 1:
                    ax.plot([self.coords[0, i], self.coords[0, j]],
                           [self.coords[1, i], self.coords[1, j]],
                           'b-', alpha=0.3, linewidth=1)
        
        # Highlight visited nodes
        visited = np.where(self.visit_log == 1)[0]
        if len(visited) > 0:
            ax.scatter(self.coords[0, visited], self.coords[1, visited], 
                      s=200, c='green', zorder=6, alpha=0.5)
        
        # Highlight current node
        ax.scatter(self.coords[0, self.current_node], self.coords[1, self.current_node],
                  s=300, c='red', zorder=7, marker='*')
        
        ax.set_title(f'TSP Network - Step: {self.step_count}, Visited: {self.visit_log.sum()}/{self.N}')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.tight_layout()
        return fig, ax

    def step(self, action):
        """TODO: Implement this function"""
        return self._STEP(action)

    def reset(self):
        """TODO: Implement this function"""
        return self._RESET()

class TSPDistCost(TSPEnv):
    '''
    Fully connected network with distance-based cost.

    This environment enables travel between all nodes in the network and 
    incurs cost based on the Euclidean distance between nodes. The goal is to
    minimize the cost to traverse all of the nodes in the network exactly 
    once. The agent incurs a large penalty and ends the episode if it moves to 
    a node more than once. All connections are bi-directional meaning if a 
    connection between nodes n and m exist, then the agent can move in either 
    direction. The network is randomly generated with N nodes when the 
    environment is initialized using or_gym.make(). 
    
    Observation:
        Type: Box
        0: Current Node
        1: 0 or 1 if node 0 has been visited or not
        2: 0 or 1 if node 1 has been visited or not
        3: ...

    Actions:
        Type: Discrete
        0: move to node 0
        1: move to node 1
        2: ...

    Action Masking (optional):
        Masks visited nodes.

    Reward:
        Cost of moving from node to node.

    Starting State:
        Random node

    Episode Termination:
        All nodes have been visited or a node has been visited again.
    '''
    def __init__(self, *args, **kwargs):
        self.N = 50
        self.invalid_action_cost = -100
        self.mask = False
        utils.assign_env_config(self, kwargs)
        self.nodes = np.arange(self.N)
        self.coords = self._generate_coordinates()
        self.distance_matrix = self._get_distance_matrix()

        self.obs_dim = 1+self.N
        obs_space = spaces.Box(-1, self.N, shape=(self.obs_dim,), dtype=np.int32)
        if self.mask:
            self.observation_space = spaces.Dict({
                "action_mask": spaces.Box(0, 1, shape=(self.N,), dtype=np.int8),
                "avail_actions": spaces.Box(0, 1, shape=(self.N,), dtype=np.int8),
                "state": obs_space
            })
        else:
            self.observation_space = obs_space

        self.action_space = spaces.Discrete(self.N)
        
        self.reset()

    def _STEP(self, action):
        done = False
        if self.visit_log[action] > 0:
            # Node already visited
            reward = self.invalid_action_cost
            done = True
        else:
            reward = self.distance_matrix[self.current_node, action]
            self.current_node = action
            self.visit_log[self.current_node] = 1
            
        self.state = self._update_state()
        # See if all nodes have been visited
        unique_visits = self.visit_log.sum()
        if unique_visits == self.N:
            done = True
            
        return self.state, reward, done, {}

    def _RESET(self):
        self.step_count = 0
        self.current_node = np.random.choice(self.nodes)
        self.visit_log = np.zeros(self.N)
        self.visit_log[self.current_node] += 1
        
        self.state = self._update_state()
        return self.state

    def _generate_coordinates(self):
        return np.vstack([np.random.rand(self.N), np.random.rand(self.N)])

    def _get_distance_matrix(self):
        # Distance matrix
        distance_matrix = np.zeros((self.N, self.N))
        for i in range(self.N):
            # Take advantage of symmetrical matrix
            for j in range(self.N):
                if j <= i:
                    continue
                d = self._get_node_distance(self.coords[:, i], self.coords[:, j])
                distance_matrix[i, j] += d
                
        distance_matrix += distance_matrix.T
        return distance_matrix

    def _update_state(self):
        mask = np.where(self.visit_log==0, 0 , 1)
        obs = np.hstack([self.current_node, mask])
        if self.mask:
            state = {
                "avail_actions": np.ones(self.N),
                "action_mask": mask,
                "state": obs
            }
        else:
            state = obs.copy()
        return state

    def step(self, action):
        return self._STEP(action)

    def reset(self):
        return self._RESET()
    