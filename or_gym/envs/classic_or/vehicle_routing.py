'''
Example taken from Balaji et al.
Paper: https://arxiv.org/abs/1911.10641
GitHub: https://github.com/awslabs/or-rl-benchmarks
'''
import gym
from gym import spaces
import or_gym
from or_gym.utils import assign_env_config
import random
import numpy as np
from scipy.stats import truncnorm


class VehicleRoutingEnv(gym.Env):
    """
    Dynamic Vehicle Routing Problem

    This environment simulates a driver working with a food delivery app
    to move through a city, accept orders, pick them up from restaurants,
    and deliver them to waiting customers. Each order has a specific
    delivery value, restaurant, and delivery location, all of which are 
    known by the driver before he accepts the order. After accepting, the
    driver must navigate to the restaurant to collect the order and then
    deliver it. If an order isn't accepted, it may be taken by another
    driver. Additionally, the driver has 60 minutes to make a delivery
    from the time an order is created. 
    The city is represented as a grid with different zones that have
    different statistics for order creation and value. At each time step,
    new orders are created with a fixed probability unique to each zone.
    The driver's vehicle also has a finite capacity limiting the number of
    orders he can carry at a given time, although there is no limit on the
    number of accepted orders.
    The driver receives a penalty for time and distance spent during travel,
    but receives rewards for accepting and delivering orders.

    Observation:
        Type: Box
        State Vector: S = (p, h, c, l, w, e, v)
        p = pickup location
        h = driver's current position
        c = remaining vehicle capacity
        l = order location
        w = order status (open, accepted, picked up, delivered/inactive)
        e = time elapsed since order generation
        v = order value

    Action: 
        Type: Discrete
        0 = wait
        1:max_orders = accept order
        max_orders:2*max_orders = pickup order
        2*max_orders:3*max_orders = deliver order
        3*max_orders:3*max_orders + n_restaurants = go to restaurant

        Action masking is available for this environment. Set mask=True
        in the env_config dictionary.

    Reward:
        The agent recieves 1/3 of the order value for accepting an order,
        picking it up, and delivering the order. The cost is comprised of
        three elements: delivery time, delivery distance, and cost of failure
        (if the driver does not deliver the item). 

    Starting State:
        Restaurant and driver locations are randomized at the start of each
        episode. New orders are generated according to the order probability.

    Episode Terimantion:
        Episode termination occurs when the total time has elapsed.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the Vehicle Routing Environment."""
        # Default configuration
        self.default_config = {
            'grid_size': 10,
            'max_orders': 10,
            'vehicle_capacity': 3,
            'n_restaurants': 5,
            'max_time': 1000,
            'order_prob': 0.5,
            'order_timeout': 60,
            'mask': False,
            'zone_prob': None,
            'zone_value': None,
            'seed': None
        }
        
        # Assign environment config
        assign_env_config(self.default_config, kwargs)
        
        # Unpack configuration
        self.grid_size = self.default_config['grid_size']
        self.max_orders = self.default_config['max_orders']
        self.vehicle_capacity = self.default_config['vehicle_capacity']
        self.n_restaurants = self.default_config['n_restaurants']
        self.max_time = self.default_config['max_time']
        self.order_prob = self.default_config['order_prob']
        self.order_timeout = self.default_config['order_timeout']
        self.mask = self.default_config['mask']
        self.zone_prob = self.default_config['zone_prob']
        self.zone_value = self.default_config['zone_value']
        self.seed_val = self.default_config['seed']
        
        # Set random seed
        if self.seed_val is not None:
            random.seed(self.seed_val)
            np.random.seed(self.seed_val)
        
        # Define action space
        # 0 = wait, 1:max_orders = accept, max_orders:2*max_orders = pickup,
        # 2*max_orders:3*max_orders = deliver, 3*max_orders:3*max_orders+n_restaurants = go to restaurant
        self.action_space = spaces.Discrete(3 * self.max_orders + self.n_restaurants + 1)
        
        # Define observation space
        # State vector: S = (p, h, c, l, w, e, v)
        # p = pickup location (grid_size^2)
        # h = driver's current position (grid_size^2)
        # c = remaining vehicle capacity (vehicle_capacity + 1)
        # l = order location (grid_size^2)
        # w = order status (4: open, accepted, picked up, delivered/inactive)
        # e = time elapsed since order generation (order_timeout + 1)
        # v = order value (max order value + 1)
        self.observation_space = spaces.Box(
            low=0,
            high=max(self.grid_size**2, self.vehicle_capacity, self.order_timeout, 100),
            shape=(self.max_orders * 7,),
            dtype=np.float32
        )
        
        # Initialize state variables
        self.driver_pos = None
        self.restaurants = None
        self.orders = None
        self.current_time = None
        self.state = None
        self.action_mask = None
        self.done = False
        
        # Zone configuration
        self.zones = None
        self.zone_locs = None
        self.num_spaces_per_zone = None
        
        # Initialize the environment
        self._RESET()

    def _STEP(self, action):
        """Process one step of the environment."""
        reward = 0
        info = {}
        
        # Parse action
        if action == 0:
            # Wait
            reward += self.wait(action)
        elif 1 <= action <= self.max_orders:
            # Accept order
            order_idx = action - 1
            reward += self.accept_order(order_idx)
        elif self.max_orders < action <= 2 * self.max_orders:
            # Pickup order
            order_idx = action - self.max_orders - 1
            reward += self.pickup_order(order_idx)
        elif 2 * self.max_orders < action <= 3 * self.max_orders:
            # Deliver order
            order_idx = action - 2 * self.max_orders - 1
            reward += self.deliver_order(order_idx)
        elif 3 * self.max_orders < action <= 3 * self.max_orders + self.n_restaurants:
            # Go to restaurant
            restaurant_idx = action - 3 * self.max_orders - 1
            reward += self.return_to_restaurant(restaurant_idx)
        
        # Update order times
        self._update_order_times()
        
        # Update orders (check for expired orders)
        self._update_orders()
        
        # Remove delivered/expired orders
        self._remove_orders()
        
        # Update state
        self._update_state()
        
        # Update action mask
        if self.mask:
            self._update_mask(self.state)
        
        # Increment time
        self.current_time += 1
        
        # Check if episode is done
        if self.current_time >= self.max_time:
            self.done = True
            info['timeout'] = True
        
        return self.state, reward, self.done, info

    def wait(self, action):
        """Wait for one time step."""
        # Small penalty for waiting
        return -0.1

    def accept_order(self, action):
        """Accept an order."""
        order_idx = action
        reward = 0
        
        if order_idx >= len(self.orders):
            return -1  # Invalid order
        
        order = self.orders[order_idx]
        
        # Can only accept open orders
        if order['status'] != 0:  # 0 = open
            return -1
        
        # Accept the order
        order['status'] = 1  # 1 = accepted
        
        # Reward for accepting (1/3 of order value)
        reward += order['value'] / 3
        
        return reward

    def pickup_order(self, action):
        """Pick up an accepted order from the restaurant."""
        order_idx = action
        reward = 0
        
        if order_idx >= len(self.orders):
            return -1  # Invalid order
        
        order = self.orders[order_idx]
        
        # Can only pickup accepted orders
        if order['status'] != 1:  # 1 = accepted
            return -1
        
        # Check if driver is at the restaurant (pickup location)
        pickup_loc = order['pickup_loc']
        if self.driver_pos != pickup_loc:
            return -1  # Not at pickup location
        
        # Check vehicle capacity
        current_load = sum(1 for o in self.orders if o['status'] == 2)  # 2 = picked up
        if current_load >= self.vehicle_capacity:
            return -1  # Vehicle full
        
        # Pick up the order
        order['status'] = 2  # 2 = picked up
        
        # Reward for picking up (1/3 of order value)
        reward += order['value'] / 3
        
        return reward

    def deliver_order(self, action):
        """Deliver a picked up order to the customer."""
        order_idx = action
        reward = 0
        
        if order_idx >= len(self.orders):
            return -1  # Invalid order
        
        order = self.orders[order_idx]
        
        # Can only deliver picked up orders
        if order['status'] != 2:  # 2 = picked up
            return -1
        
        # Check if driver is at the delivery location
        delivery_loc = order['delivery_loc']
        if self.driver_pos != delivery_loc:
            return -1  # Not at delivery location
        
        # Check if order has expired
        if order['time_elapsed'] > self.order_timeout:
            # Penalty for expired order
            return -order['value']
        
        # Deliver the order
        order['status'] = 3  # 3 = delivered
        
        # Reward for delivering (1/3 of order value)
        reward += order['value'] / 3
        
        return reward

    def return_to_restaurant(self, action):
        """Go to a specific restaurant."""
        restaurant_idx = action
        reward = 0
        
        if restaurant_idx >= len(self.restaurants):
            return -1  # Invalid restaurant
        
        # Get restaurant location
        restaurant_loc = self.restaurants[restaurant_idx]
        
        # Move driver to restaurant
        distance = self._go_to_destination(restaurant_loc)
        
        # Cost for distance traveled
        reward -= distance * 0.1
        
        return reward

    def _update_orders(self):
        """Update order states (check for expired orders)."""
        for order in self.orders:
            if order['status'] == 3:  # Already delivered
                continue
            
            # Check if order has expired
            if order['time_elapsed'] > self.order_timeout:
                # Order expired - penalty
                pass  # Penalty is handled when trying to deliver expired orders

    def _remove_orders(self):
        """Remove delivered or expired orders and add new ones."""
        # Remove delivered orders
        self.orders = [o for o in self.orders if o['status'] != 3]
        
        # Generate new orders
        self._generate_orders()
        
        # Limit number of orders
        if len(self.orders) > self.max_orders:
            # Keep the oldest orders
            self.orders = self.orders[:self.max_orders]

    def _update_state(self):
        """Update the state representation."""
        # Build state vector
        # S = (p, h, c, l, w, e, v) for each order
        state = []
        
        # Current load
        current_load = sum(1 for o in self.orders if o['status'] == 2)
        remaining_capacity = self.vehicle_capacity - current_load
        
        for i in range(self.max_orders):
            if i < len(self.orders):
                order = self.orders[i]
                # p = pickup location
                state.append(order['pickup_loc'])
                # h = driver's current position
                state.append(self.driver_pos)
                # c = remaining vehicle capacity
                state.append(remaining_capacity)
                # l = order location (delivery location)
                state.append(order['delivery_loc'])
                # w = order status
                state.append(order['status'])
                # e = time elapsed since order generation
                state.append(order['time_elapsed'])
                # v = order value
                state.append(order['value'])
            else:
                # Pad with zeros for missing orders
                state.extend([0] * 7)
        
        self.state = np.array(state, dtype=np.float32)

    def _update_mask(self, state):
        """Update action mask for valid actions."""
        mask = np.ones(self.action_space.n, dtype=np.uint8)
        
        # 0 is always valid (wait)
        mask[0] = 1
        
        # Check accept actions
        for i in range(self.max_orders):
            if i < len(self.orders):
                order = self.orders[i]
                if order['status'] != 0:  # Can only accept open orders
                    mask[i + 1] = 0
            else:
                mask[i + 1] = 0
        
        # Check pickup actions
        for i in range(self.max_orders):
            action_idx = self.max_orders + 1 + i
            if i < len(self.orders):
                order = self.orders[i]
                if order['status'] != 1:  # Can only pickup accepted orders
                    mask[action_idx] = 0
                elif self.driver_pos != order['pickup_loc']:  # Must be at pickup location
                    mask[action_idx] = 0
                elif current_load >= self.vehicle_capacity:  # Must have capacity
                    mask[action_idx] = 0
            else:
                mask[action_idx] = 0
        
        # Check deliver actions
        for i in range(self.max_orders):
            action_idx = 2 * self.max_orders + 1 + i
            if i < len(self.orders):
                order = self.orders[i]
                if order['status'] != 2:  # Can only deliver picked up orders
                    mask[action_idx] = 0
                elif self.driver_pos != order['delivery_loc']:  # Must be at delivery location
                    mask[action_idx] = 0
            else:
                mask[action_idx] = 0
        
        # Check go to restaurant actions
        for i in range(self.n_restaurants):
            action_idx = 3 * self.max_orders + 1 + i
            # Restaurant actions are always valid
            mask[action_idx] = 1
        
        self.action_mask = mask

    def _RESET(self):
        """Reset the environment to initial state."""
        # Reset time
        self.current_time = 0
        self.done = False
        
        # Initialize zones
        self._get_zones()
        self._get_num_spaces_per_zone()
        
        # Randomize locations
        self.randomize_locations()
        
        # Initialize orders
        self.orders = []
        self._generate_orders()
        
        # Update state
        self._update_state()
        
        # Initialize action mask
        if self.mask:
            self.action_mask = np.ones(self.action_space.n, dtype=np.uint8)
            self._update_mask(self.state)
        
        return self.state

    def _update_order_times(self):
        """Update time elapsed for all orders."""
        for order in self.orders:
            if order['status'] != 3:  # Not delivered
                order['time_elapsed'] += 1

    def _generate_orders(self):
        """Generate new orders based on zone probabilities."""
        # Determine number of new orders to generate
        if self.zone_prob is not None:
            # Use zone-based probabilities
            for zone_idx, prob in enumerate(self.zone_prob):
                if random.random() < prob:
                    self._get_order_from_zone(zone_idx, 1)
        else:
            # Use uniform probability
            if random.random() < self.order_prob:
                # Generate an order in a random zone
                zone_idx = random.randint(0, len(self.zones) - 1)
                self._get_order_from_zone(zone_idx, 1)

    def _get_order_from_zone(self, zone, n):
        """Generate n orders from a specific zone."""
        for _ in range(n):
            if len(self.orders) >= self.max_orders:
                break
            
            # Get zone location
            zone_locs = self.zone_locs[zone]
            if len(zone_locs) == 0:
                continue
            
            # Select random location in zone for delivery
            delivery_loc = random.choice(zone_locs)
            
            # Select random restaurant for pickup
            restaurant_idx = random.randint(0, self.n_restaurants - 1)
            pickup_loc = self.restaurants[restaurant_idx]
            
            # Determine order value based on zone
            if self.zone_value is not None:
                base_value = self.zone_value[zone]
            else:
                base_value = 20
            
            # Add some variance to order value
            value = int(base_value + random.uniform(-5, 5))
            value = max(1, value)  # Minimum value of 1
            
            # Create order
            order = {
                'pickup_loc': pickup_loc,
                'delivery_loc': delivery_loc,
                'status': 0,  # 0 = open
                'time_elapsed': 0,
                'value': value
            }
            
            self.orders.append(order)

    def randomize_locations(self):
        """Randomize restaurant and driver locations."""
        self._place_restaurants()
        self._place_driver()

    def _place_restaurants(self):
        """Place restaurants in the grid."""
        self.restaurants = []
        
        # Get available locations (not in zones with high value)
        available_locs = list(range(self.grid_size * self.grid_size))
        
        # Remove restaurant locations from available
        if self.zone_locs is not None:
            available_locs = self._remove_restaurants_from_zone_locs(available_locs)
        
        # Place restaurants
        for _ in range(self.n_restaurants):
            if len(available_locs) == 0:
                # If no more available locations, place anywhere
                loc = random.randint(0, self.grid_size * self.grid_size - 1)
            else:
                loc = random.choice(available_locs)
                available_locs.remove(loc)
            
            self.restaurants.append(loc)

    def _place_driver(self):
        """Place driver in the grid."""
        # Place driver at a random location
        self.driver_pos = random.randint(0, self.grid_size * self.grid_size - 1)

    def _move_driver(self, direction):
        """Move driver in a direction (0=up, 1=right, 2=down, 3=left)."""
        current_row = self.driver_pos // self.grid_size
        current_col = self.driver_pos % self.grid_size
        
        new_row = current_row
        new_col = current_col
        
        if direction == 0:  # Up
            new_row = max(0, current_row - 1)
        elif direction == 1:  # Right
            new_col = min(self.grid_size - 1, current_col + 1)
        elif direction == 2:  # Down
            new_row = min(self.grid_size - 1, current_row + 1)
        elif direction == 3:  # Left
            new_col = max(0, current_col - 1)
        
        self.driver_pos = new_row * self.grid_size + new_col

    def _go_to_destination(self, destination):
        """Move driver to a destination and return the distance traveled."""
        # Calculate Manhattan distance
        current_row = self.driver_pos // self.grid_size
        current_col = self.driver_pos % self.grid_size
        dest_row = destination // self.grid_size
        dest_col = destination % self.grid_size
        
        distance = abs(current_row - dest_row) + abs(current_col - dest_col)
        
        # Move driver to destination
        self.driver_pos = destination
        
        return distance

    def _get_num_spaces_per_zone(self):
        """Get the number of spaces per zone."""
        self.num_spaces_per_zone = [len(locs) for locs in self.zone_locs]

    def _get_zones(self):
        """Define zones in the grid."""
        # Default: divide grid into 4 quadrants
        self.zones = []
        self.zone_locs = []
        
        half = self.grid_size // 2
        
        # Zone 0: top-left
        zone0_locs = []
        for r in range(half):
            for c in range(half):
                zone0_locs.append(r * self.grid_size + c)
        self.zones.append({'name': 'zone0', 'rows': (0, half), 'cols': (0, half)})
        self.zone_locs.append(zone0_locs)
        
        # Zone 1: top-right
        zone1_locs = []
        for r in range(half):
            for c in range(half, self.grid_size):
                zone1_locs.append(r * self.grid_size + c)
        self.zones.append({'name': 'zone1', 'rows': (0, half), 'cols': (half, self.grid_size)})
        self.zone_locs.append(zone1_locs)
        
        # Zone 2: bottom-left
        zone2_locs = []
        for r in range(half, self.grid_size):
            for c in range(half):
                zone2_locs.append(r * self.grid_size + c)
        self.zones.append({'name': 'zone2', 'rows': (half, self.grid_size), 'cols': (0, half)})
        self.zone_locs.append(zone2_locs)
        
        # Zone 3: bottom-right
        zone3_locs = []
        for r in range(half, self.grid_size):
            for c in range(half, self.grid_size):
                zone3_locs.append(r * self.grid_size + c)
        self.zones.append({'name': 'zone3', 'rows': (half, self.grid_size), 'cols': (half, self.grid_size)})
        self.zone_locs.append(zone3_locs)

    def _remove_restaurants_from_zone_locs(self, zones):
        """Remove restaurant locations from zone locations."""
        # This is a placeholder - in practice, we'd remove restaurant locations from zones
        return zones

    def step(self, action):
        """Execute one step in the environment."""
        return self._STEP(action)

    def reset(self):
        """Reset the environment."""
        return self._RESET()
