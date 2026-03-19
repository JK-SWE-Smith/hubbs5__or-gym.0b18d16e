'''
Multi-period inventory management
Hector Perez, Christian Hubbs, Can Li
9/14/2020
'''

import gym
import itertools
import numpy as np
import networkx as nx
import pandas as pd
from scipy.stats import *
from or_gym.utils import assign_env_config
from collections import deque
import matplotlib.pyplot as plt

class NetInvMgmtMasterEnv(gym.Env):
    """
    The supply network environment is structured as follows:
    
    It is a multi-period multi-node production-inventory system for 
    a single non-perishable product that is sold in discrete quantities. 
    Two main types of nodes exist: 1) production nodes (which have an 
    inventory holding area and a manufacturing area), and 2) distribution
    nodes (which only have an inventory holding area). Retail nodes are
    considered distribution nodes. Other node types in the network include 
    1) raw material nodes (source nodes), which have unlimited supply
    of raw materials, and 2) market nodes (sink nodes), which generate an 
    uncertain demand on their respective retailers in each period. 

    Within production nodes, the inventory holding area holds the inventory 
    necessary to produce the respective intermediate material at that node. 
    Yield ratios are specified at each production stage relating the amount 
    of material produced from one unit of inventory. Production at each node
    is bounded by the nodes's production capacity and the available inventory.

    Lead times between neighbor nodes exist and are associated with the edges
    connecting them.
        
    At the beginning of each time period, the following sequence of events occurs:
    
    0) Each node places replenishment orders to their immediate suppliers. 
       Replenishment orders are filled according to available production capacity 
       and available inventory at the suppliers. There is a cost associated with
       each order request.
    1) Incoming inventory replenishment shipments that have made it down network
       pipeline (after the associated lead time) are received at each node.
    2) Market demands occur at the retail nodes. Demands are sampled from a 
       specified discrete probability distribution. Demands are filled according 
       to available inventory at the retailers.
    4) Option: one of the following occurs,
        a) Unfulfilled sales are backlogged at a penalty. 
            Note: Backlogged orders are added to the next period's market demand.
        b) Unfulfilled sales and replenishment orders are lost with a 
           goodwill-loss penalty. 
    5) Surpluss inventory is held at each stage at a holding cost. 
        Pipeline inventories also incur a cost for each period in the pipeline.
        
    """

    def __init__(self, *args, **kwargs):
        """
        num_periods = number of periods in simulation.
        Node specific parameters:
            - I0 = initial inventory.
            - C = production capacity.
            - v = production yield in the range (0, 1].
            - o = unit operating cost (feed-based)
            - h = unit holding cost for excess on-hand inventory.
        Edge specific parameters:
            - L = lead times in betwen adjacent nodes.
            - p = unit price to send material between adjacent nodes (purchase price/reorder cost)
            - b = unit backlog cost or good-wil loss for unfulfilled market demand between adjacent retailer and market.
            - g = unit holding cost for pipeline inventory on a specified edge.
            - prob_dist = probability distribution function on a (retailer, market) edge.
            - demand_dist = demand distribution for (retailer, market) edge. Two options:
                - use scipy probability distribution: must be a lambda function calling the rvs method of the distribution
                    i.e. lambda: poisson.rvs(mu=20)
                - use a list of user specified demands for each period. 
        backlog = Are unfulfilled orders backlogged? True = backlogged, False = lost sales.
        demand_dist = distribution function for customer demand (e.g. poisson, binomial, uniform, geometric, etc.)
        dist_param = named values for parameters fed to statistical distribution.
            poisson: {'mu': <mean value>}
            binom: {'n': <mean value>, 
                    'p': <probability between 0 and 1 of getting the mean value>}
            raindint: {'low' = <lower bound>, 'high': <upper bound>}
            geom: {'p': <probability. Outcome is the number of trials to success>}
        alpha = discount factor in the range (0,1] that accounts for the time value of money
        seed_int = integer seed for random state.
        user_D = dictionary containing user specified demand (list) for each (retail, market) pair at
            each time period in the simulation. If all zeros, ignored; otherwise, demands will be taken from this list.
        sample_path = dictionary specifying if is user_D (for each (retail, market) pair) is sampled from demand_dist.
        """
        # Assign configuration parameters
        assign_env_config(self, kwargs)
        
        # Default parameters
        self.num_periods = kwargs.get('num_periods', 30)
        self.num_nodes = kwargs.get('num_nodes', 5)
        self.I0 = kwargs.get('I0', [0, 50, 100, 0, 0])  # Initial inventory
        self.C = kwargs.get('C', [200, 150, 100, 0, 0])  # Production capacity
        self.v = kwargs.get('v', [1, 1, 1, 1, 1])  # Production yield
        self.o = kwargs.get('o', [0, 5, 10, 0, 0])  # Operating cost
        self.h = kwargs.get('h', [0, 1, 2, 0, 0])  # Holding cost
        self.L = kwargs.get('L', {0: {1: 1}, 1: {2: 1}, 2: {3: 1}, 3: {4: 1}})  # Lead times
        self.p = kwargs.get('p', {0: {1: 5}, 1: {2: 10}, 2: {3: 15}, 3: {4: 20}})  # Purchase price
        self.b = kwargs.get('b', {3: {4: 50}})  # Backlog cost
        self.g = kwargs.get('g', {0: {1: 0.5}, 1: {2: 0.5}, 2: {3: 0.5}, 3: {4: 0.5}})  # Pipeline holding cost
        self.backlog = kwargs.get('backlog', True)
        self.alpha = kwargs.get('alpha', 1)
        self.seed_int = kwargs.get('seed_int', 0)
        
        # Demand distribution parameters
        self.demand_dist = kwargs.get('demand_dist', lambda: poisson.rvs(mu=20))
        self.dist_param = kwargs.get('dist_param', {'mu': 20})
        
        # User specified demand
        self.user_D = kwargs.get('user_D', {})
        self.sample_path = kwargs.get('sample_path', {})
        
        # Node types: 0=raw material, 1=production, 2=production, 3=distribution/retail, 4=market
        self.node_types = kwargs.get('node_types', [0, 1, 2, 3, 4])
        
        # Build the supply chain network structure
        self._build_network()
        
        # Initialize environment
        self._reset()
        
        # Define action and observation spaces
        self.action_space = self._get_action_space()
        self.observation_space = self._get_observation_space()

    def _build_network(self):
        """Build the supply chain network structure"""
        # Create node list
        self.nodes = list(range(self.num_nodes))
        
        # Identify node types
        self.production_nodes = [i for i in self.nodes if self.node_types[i] in [1, 2]]
        self.distribution_nodes = [i for i in self.nodes if self.node_types[i] == 3]
        self.retail_nodes = [i for i in self.nodes if self.node_types[i] == 3]
        self.market_nodes = [i for i in self.nodes if self.node_types[i] == 4]
        self.raw_material_nodes = [i for i in self.nodes if self.node_types[i] == 0]
        
        # Build edges (supplier -> purchaser)
        self.edges = []
        for supplier in self.L:
            for purchaser in self.L[supplier]:
                self.edges.append((supplier, purchaser))
        
        # Reorder links (edges excluding market nodes)
        self.reorder_links = [(s, p) for s, p in self.edges if self.node_types[p] != 4]
        
        # Demand edges (retail -> market)
        self.demand_edges = [(r, m) for r, m in self.edges if self.node_types[m] == 4]

    def _get_action_space(self):
        """Define action space"""
        # Action is the number of units to order from each supplier
        num_actions = len(self.reorder_links)
        # Maximum order quantity is the maximum production capacity
        max_order = max(self.C) if self.C else 100
        return gym.spaces.Box(low=0, high=max_order, shape=(num_actions,), dtype=np.int32)

    def _get_observation_space(self):
        """Define observation space"""
        # Observation includes: on-hand inventory, pipeline inventory, backlog
        num_nodes = self.num_nodes
        num_edges = len(self.edges)
        
        # Maximum values for scaling
        max_inv = max(self.C) * self.num_periods if self.C else 1000
        max_pipeline = max(self.C) * max([max(lt) for lt in self.L.values()]) if self.L else 100
        
        obs_dim = num_nodes + num_edges + num_nodes  # inventory + pipeline + backlog
        return gym.spaces.Box(low=0, high=max(max_inv, max_pipeline), shape=(obs_dim,), dtype=np.float32)

    def seed(self, seed=None):
        """
        Set random number generation seed
        """
        if seed is None:
            seed = self.seed_int
        self.np_random = np.random.RandomState(seed)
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
        # Initialize random state
        if not hasattr(self, 'np_random'):
            self.seed(self.seed_int)
        
        # Time period
        self.t = 0
        
        # On-hand inventory at each node (except market nodes)
        self.I = np.array([self.I0[i] if i < len(self.I0) else 0 for i in self.nodes])
        
        # Pipeline inventory: dictionary of deques for each edge
        # T[supplier][purchaser] is a deque representing shipments in transit
        self.T = {}
        for supplier in self.L:
            self.T[supplier] = {}
            for purchaser in self.L[supplier]:
                lead_time = self.L[supplier][purchaser]
                # Each element in deque is (arrival_period, quantity)
                self.T[supplier][purchaser] = deque(maxlen=lead_time + 1)
                for _ in range(lead_time + 1):
                    self.T[supplier][purchaser].append(0)
        
        # Replenishment orders placed at each period
        self.R = {edge: 0 for edge in self.reorder_links}
        
        # Customer demand at each period (at the retailer)
        self.D = {edge: 0 for edge in self.demand_edges}
        
        # Sales performed at each period at each stage
        self.S = {i: 0 for i in self.nodes}
        
        # Backlog at each period at each stage (retailer -> market)
        self.B = {edge: 0 for edge in self.demand_edges}
        
        # Lost sales at each period at each stage
        self.LS = {edge: 0 for edge in self.demand_edges}
        
        # Total profit at each stage
        self.P = {i: 0 for i in self.nodes}
        
        # Revenue from sales
        self.revenue = 0
        
        # Costs
        self.cost = 0
        self.holding_cost = 0
        self.backlog_cost = 0
        self.purchase_cost = 0
        self.pipeline_cost = 0
        self.operating_cost = 0
        
        # History for tracking
        self.history = {
            'I': [self.I.copy()],
            'T': [self._get_pipeline_inventory()],
            'R': [],
            'D': [],
            'S': [self.S.copy()],
            'B': [self.B.copy()],
            'LS': [self.LS.copy()],
            'P': [self.P.copy()],
            'cost': [],
            'revenue': []
        }
        
        # Get initial observation
        self.state = self._get_state()
        
        return self.state

    def _get_pipeline_inventory(self):
        """Get total pipeline inventory for each edge"""
        pipeline = {}
        for supplier in self.T:
            for purchaser in self.T[supplier]:
                pipeline[(supplier, purchaser)] = sum(self.T[supplier][purchaser])
        return pipeline

    def _update_state(self):
        """Update state variables after each period"""
        self.state = self._get_state()

    def _get_state(self):
        """Get current state as observation"""
        # On-hand inventory
        inv = self.I.copy()
        
        # Pipeline inventory
        pipeline = np.zeros(len(self.edges))
        for idx, (s, p) in enumerate(self.edges):
            if s in self.T and p in self.T[s]:
                pipeline[idx] = sum(self.T[s][p])
        
        # Backlog (only for demand edges)
        backlog = np.zeros(self.num_nodes)
        for edge in self.demand_edges:
            retailer, market = edge
            backlog[retailer] = self.B[edge]
        
        # Combine into state vector
        state = np.concatenate([inv, pipeline, backlog])
        return state.astype(np.float32)

    def _STEP(self, action):
        """
        Take a step in time in the multiperiod inventory management problem.
        action = number of units to request from each supplier.
            dictionary: keys are (supplier, purchaser) tuples
                        values are number of units requested from supplier
                        dimension = len(reorder_links) (number of edges joining all nodes, 
                                                        except market nodes)
        """
        # Initialize period costs and revenues
        period_revenue = 0
        period_cost = 0
        period_holding_cost = 0
        period_backlog_cost = 0
        period_purchase_cost = 0
        period_pipeline_cost = 0
        period_operating_cost = 0
        
        # Convert action to dictionary if it's an array
        if isinstance(action, np.ndarray):
            action = {edge: max(0, int(action[i])) for i, edge in enumerate(self.reorder_links)}
        
        # Step 0: Place replenishment orders
        self.R = action.copy()
        
        # Calculate purchase costs for orders placed
        for edge in self.R:
            supplier, purchaser = edge
            if supplier in self.p and purchaser in self.p[supplier]:
                period_purchase_cost += self.R[edge] * self.p[supplier][purchaser]
        
        # Step 1: Receive incoming shipments from pipeline
        self._receive_shipments()
        
        # Step 2: Generate and fulfill customer demand
        self._generate_demand()
        self._fulfill_demand(period_revenue, period_backlog_cost)
        
        # Step 3: Process production at production nodes
        self._process_production(period_operating_cost)
        
        # Step 4: Calculate holding costs
        period_holding_cost = self._calculate_holding_cost()
        
        # Step 5: Calculate pipeline holding costs
        period_pipeline_cost = self._calculate_pipeline_cost()
        
        # Sum up costs
        period_cost = (period_holding_cost + period_backlog_cost + 
                      period_purchase_cost + period_pipeline_cost + period_operating_cost)
        
        # Calculate profit (reward)
        reward = period_revenue - period_cost
        
        # Apply discount factor
        reward *= (self.alpha ** self.t)
        
        # Update cumulative costs and revenues
        self.revenue += period_revenue
        self.cost += period_cost
        self.holding_cost += period_holding_cost
        self.backlog_cost += period_backlog_cost
        self.purchase_cost += period_purchase_cost
        self.pipeline_cost += period_pipeline_cost
        self.operating_cost += period_operating_cost
        
        # Store period results
        self.history['R'].append(self.R.copy())
        self.history['D'].append(self.D.copy())
        self.history['I'].append(self.I.copy())
        self.history['T'].append(self._get_pipeline_inventory())
        self.history['S'].append(self.S.copy())
        self.history['B'].append(self.B.copy())
        self.history['LS'].append(self.LS.copy())
        self.history['P'].append(self.P.copy())
        self.history['cost'].append(period_cost)
        self.history['revenue'].append(period_revenue)
        
        # Increment time period
        self.t += 1
        
        # Check if done
        done = self.t >= self.num_periods
        
        # Update state
        self._update_state()
        
        info = {
            'period': self.t,
            'reward': reward,
            'revenue': period_revenue,
            'cost': period_cost,
            'holding_cost': period_holding_cost,
            'backlog_cost': period_backlog_cost,
            'purchase_cost': period_purchase_cost,
            'pipeline_cost': period_pipeline_cost,
            'operating_cost': period_operating_cost,
            'inventory': self.I.copy(),
            'demand': {str(k): v for k, v in self.D.items()},
            'sales': self.S.copy(),
            'backlog': {str(k): v for k, v in self.B.items()},
            'lost_sales': {str(k): v for k, v in self.LS.items()}
        }
        
        return self.state, reward, done, info

    def _receive_shipments(self):
        """Receive incoming shipments from pipeline"""
        for supplier in self.T:
            for purchaser in self.T[supplier]:
                # Get the shipment arriving this period (first element)
                arriving = self.T[supplier][purchaser].popleft()
                # Add to purchaser's inventory
                if purchaser < len(self.I):
                    self.I[purchaser] += arriving
                # Add new shipment to the end of the queue
                self.T[supplier][purchaser].append(0)

    def _generate_demand(self):
        """Generate customer demand at retail nodes"""
        for edge in self.demand_edges:
            retailer, market = edge
            # Check if user specified demand for this edge
            if self.user_D and edge in self.user_D:
                user_demands = self.user_D[edge]
                if self.t < len(user_demands):
                    self.D[edge] = user_demands[self.t]
                elif self.sample_path and self.sample_path.get(edge, False):
                    self.D[edge] = self.demand_dist()
                else:
                    self.D[edge] = 0
            else:
                # Sample from demand distribution
                self.D[edge] = self.demand_dist()
            
            # Add backlog from previous period to demand
            if self.backlog and self.B[edge] > 0:
                self.D[edge] += self.B[edge]
                self.B[edge] = 0

    def _fulfill_demand(self, period_revenue, period_backlog_cost):
        """Fulfill customer demand at retail nodes"""
        for edge in self.demand_edges:
            retailer, market = edge
            demand = self.D[edge]
            
            # Get available inventory at retailer
            available = self.I[retailer]
            
            # Determine selling price (use purchase price to next node as proxy)
            if retailer in self.p and market in self.p[retailer]:
                selling_price = self.p[retailer][market]
            else:
                selling_price = 20  # default
            
            if available >= demand:
                # Full demand fulfilled
                self.S[retailer] = demand
                self.I[retailer] -= demand
                period_revenue += demand * selling_price
                self.LS[edge] = 0
            else:
                # Partial fulfillment
                self.S[retailer] = available
                self.I[retailer] = 0
                period_revenue += available * selling_price
                
                unfulfilled = demand - available
                
                if self.backlog:
                    # Backlog unfulfilled demand
                    self.B[edge] = unfulfilled
                    if retailer in self.b and market in self.b[retailer]:
                        period_backlog_cost += unfulfilled * self.b[retailer][market]
                    else:
                        period_backlog_cost += unfulfilled * 50  # default backlog cost
                    self.LS[edge] = 0
                else:
                    # Lost sales
                    self.LS[edge] = unfulfilled
                    if retailer in self.b and market in self.b[retailer]:
                        period_backlog_cost += unfulfilled * self.b[retailer][market]
                    else:
                        period_backlog_cost += unfulfilled * 50  # default lost sales cost

    def _process_production(self, period_operating_cost):
        """Process production at production nodes"""
        for node in self.production_nodes:
            if node >= len(self.C):
                continue
            capacity = self.C[node]
            yield_ratio = self.v[node] if node < len(self.v) else 1
            operating_cost = self.o[node] if node < len(self.o) else 0
            
            # Available inventory for production
            available = self.I[node]
            
            # Production quantity is limited by capacity and available inventory
            production = min(capacity, available * yield_ratio) if yield_ratio > 0 else 0
            production = int(production)
            
            # Consume inventory
            if yield_ratio > 0:
                self.I[node] -= production / yield_ratio
            else:
                self.I[node] = 0
            
            # Add produced items to inventory
            self.I[node] += production
            
            # Operating cost (feed-based)
            if yield_ratio > 0:
                period_operating_cost += (production / yield_ratio) * operating_cost
            
            # Create shipments to downstream nodes
            if node in self.L:
                for purchaser in self.L[node]:
                    lead_time = self.L[node][purchaser]
                    # Add to pipeline
                    if len(self.T[node][purchaser]) > 0:
                        # Replace the last element (which represents shipments arriving after lead_time)
                        current = list(self.T[node][purchaser])
                        current[-1] += production
                        self.T[node][purchaser] = deque(current, maxlen=lead_time + 1)

    def _calculate_holding_cost(self):
        """Calculate holding cost for on-hand inventory"""
        holding = 0
        for node in self.nodes:
            if node < len(self.h):
                holding += self.I[node] * self.h[node]
        return holding

    def _calculate_pipeline_cost(self):
        """Calculate pipeline holding cost"""
        pipeline_cost = 0
        for supplier in self.T:
            for purchaser in self.T[supplier]:
                edge = (supplier, purchaser)
                pipeline_qty = sum(self.T[supplier][purchaser])
                if supplier in self.g and purchaser in self.g[supplier]:
                    pipeline_cost += pipeline_qty * self.g[supplier][purchaser]
                else:
                    pipeline_cost += pipeline_qty * 0.5  # default
        return pipeline_cost

    def sample_action(self):
        """
        Generate an action by sampling from the action_space
        """
        return self.action_space.sample()

    def step(self, action):
        """TODO: Implement this function"""
        return self._STEP(action)

    def reset(self):
        """TODO: Implement this function"""
        return self._RESET()

    def plot_network(self):
        """TODO: Implement this function"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Create directed graph
        G = nx.DiGraph()
        
        # Add nodes with positions
        pos = {}
        node_labels = {}
        node_colors = []
        
        for i, node_type in enumerate(self.node_types):
            if node_type == 0:
                pos[i] = (0, 2)
                node_labels[i] = f'Raw Material {i}'
                node_colors.append('gray')
            elif node_type == 1:
                pos[i] = (2, 2)
                node_labels[i] = f'Production {i}'
                node_colors.append('lightblue')
            elif node_type == 2:
                pos[i] = (4, 2)
                node_labels[i] = f'Production {i}'
                node_colors.append('lightblue')
            elif node_type == 3:
                pos[i] = (6, 2)
                node_labels[i] = f'Retail {i}'
                node_colors.append('lightgreen')
            elif node_type == 4:
                pos[i] = (8, 2)
                node_labels[i] = f'Market {i}'
                node_colors.append('orange')
        
        # Add edges
        for supplier in self.L:
            for purchaser in self.L[supplier]:
                G.add_edge(supplier, purchaser)
        
        # Draw network
        nx.draw(G, pos, ax=ax, with_labels=True, node_color=node_colors,
                node_size=2000, font_size=10, font_weight='bold',
                arrows=True, arrowsize=20, edge_color='black', width=2)
        
        # Add edge labels (lead times and costs)
        edge_labels = {}
        for supplier in self.L:
            for purchaser in self.L[supplier]:
                lead_time = self.L[supplier][purchaser]
                price = self.p.get(supplier, {}).get(purchaser, 0)
                edge_labels[(supplier, purchaser)] = f'L:{lead_time}\np:${price}'
        
        nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax, font_size=8)
        
        ax.set_title('Supply Chain Network', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
class NetInvMgmtBacklogEnv(NetInvMgmtMasterEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
class NetInvMgmtLostSalesEnv(NetInvMgmtMasterEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.backlog = False