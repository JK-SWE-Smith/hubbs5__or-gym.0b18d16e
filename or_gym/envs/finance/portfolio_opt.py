import numpy as np
import gym
from gym import spaces, logger
from gym.utils import seeding
from or_gym.utils import assign_env_config
from copy import copy

class PortfolioOptEnv(gym.Env):
    """
    Portfolio Optimization Problem 

    Instance: Multi-Period Asset Allocation Problem, Dantzing & Infager, 1993 

    The Portfolio Optimization (PO) Problem is a problem that seeks to optimize 
    the distribution of assets in a financial portfolio to with respect to a desired 
    financial metric (e.g. maximal return, minimum risk, etc.). 

    In this particular instance by Dantzing & Infager, the optimizer begins with a 
    quantity of cash and has the opportunity to purchase or sell 3 other assets in each  
    of 10 different investement periods. Each transaction incurs a cost and prices of 
    the 3 assets are subject to change over time. Cash value is consant (price = 1). 
    The objective is to maximize the amount of wealth (i.e. the sum total of asset values)
    at the end of the total investment horizon.

    The episodes proceed by the optimizer deciding whether to buy or sell each asset
    in each time period. The episode ends when either all 10 periods have passed or 
    if the amount of any given asset held becomes negative.  

    Observation:
        Type: Box(9)
        "asset prices" (idx 0, 1, 2, 3): array of asset prices [cash, asset1, asset2, asset3]
        "asset quantities" (idx 4, 5, 6, 7): array of asset quantities [cash, asset1, asset2, asset3]
        "total wealth" (idx 8): current total wealth (sum of price*quantity for each asset)
    

    Actions:
        Type: Box (3)
        "asset 1 transaction amount" (idx 0): x in [-2000, 2000]: Buy (positive) or sell (negative) x shares of asset 1; 
        "asset 2 transaction amount" (idx 1): x in [-2000, 2000]: Buy (positive) or sell (negative) x shares of asset 2; 
        "asset 3 transaction amount" (idx 2): x in [-2000, 2000]: Buy (positive) or sell (negative) x shares of asset 3; 

    Reward:
        Change in total wealth from previous period or [-max(asset price of all assets) *  maximum transaction size]
        if an asset quantity becomes negative, at which 
        point the episode ends.

    Starting State:
        Starting amount of cash and wealth and prices. 

    Episode Termination:
        Negative asset quantity or traversal of investment horizon. 
    """

    def __init__(self, *args, **kwargs):
        """Initialize the portfolio optimization environment."""
        # Handle environment configuration
        self.env_config = kwargs.get('env_config', {})
        
        # Number of assets (cash + 3 assets)
        self.n_assets = self.env_config.get('n_assets', 4)
        
        # Number of time periods
        self.T = self.env_config.get('T', 10)
        
        # Initial cash/wealth
        self.initial_wealth = self.env_config.get('initial_wealth', 10000)
        
        # Transaction cost (as a fraction of transaction value)
        self.transaction_cost = self.env_config.get('transaction_cost', 0.01)
        
        # Maximum transaction size
        self.max_transaction = self.env_config.get('max_transaction', 2000)
        
        # Price volatility for generating asset prices
        self.price_volatility = self.env_config.get('price_volatility', 0.1)
        
        # Base prices for assets (for mean-reversion in price generation)
        self.base_prices = self.env_config.get('base_prices', [1.0, 50.0, 50.0, 50.0])
        
        # Set up action space: Box for 3 assets (excluding cash)
        self.action_space = spaces.Box(
            low=-self.max_transaction,
            high=self.max_transaction,
            shape=(self.n_assets - 1,),
            dtype=np.float32
        )
        
        # Set up observation space: Box for prices, quantities, and total wealth
        # Prices (4) + Quantities (4) + Total wealth (1) = 9
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_assets * 2 + 1,),
            dtype=np.float32
        )
        
        # Initialize state variables
        self.current_step = 0
        self.asset_prices = np.zeros(self.n_assets, dtype=np.float32)
        self.asset_quantities = np.zeros(self.n_assets, dtype=np.float32)
        self.total_wealth = 0
        self.prev_wealth = 0
        
        # For seeding
        self.seed()

    def _RESET(self):
        """Reset the environment to initial state."""
        # Reset time step
        self.current_step = 0
        
        # Initialize asset quantities: all wealth in cash initially
        self.asset_quantities = np.zeros(self.n_assets, dtype=np.float32)
        self.asset_quantities[0] = self.initial_wealth
        
        # Generate initial asset prices
        self._generate_asset_prices()
        
        # Calculate initial total wealth
        self.total_wealth = np.sum(self.asset_prices * self.asset_quantities)
        self.prev_wealth = self.total_wealth
        
        # Return initial observation
        return self._get_observation()

    def _generate_asset_prices(self):
        """Generate random asset prices for the current time period."""
        # Cash price is always 1
        self.asset_prices[0] = 1.0
        
        # Generate random prices for other assets using log-normal distribution
        # This simulates price evolution with volatility
        for i in range(1, self.n_assets):
            # Price change: log-normal distribution
            price_change = np.exp(
                -0.5 * self.price_volatility ** 2 + 
                self.price_volatility * self.np_random.randn()
            )
            # Use base price if this is the first step, otherwise evolve from previous
            if self.current_step == 0:
                self.asset_prices[i] = self.base_prices[i] * price_change
            else:
                self.asset_prices[i] = self.asset_prices[i] * price_change
        
        # Ensure minimum price to avoid numerical issues
        self.asset_prices = np.maximum(self.asset_prices, 0.01)

    def _STEP(self, action):
        """Execute one time step in the environment."""
        # Convert action to numpy array
        action = np.array(action, dtype=np.float32)
        
        # Store previous wealth for reward calculation
        self.prev_wealth = self.total_wealth
        
        # Calculate transaction values and costs
        # Transaction value = action * price
        # Transaction cost = |action| * price * transaction_cost
        transaction_values = action * self.asset_prices[1:]
        transaction_costs = np.abs(action) * self.asset_prices[1:] * self.transaction_cost
        
        total_transaction_cost = np.sum(transaction_costs)
        
        # Update cash quantity:
        # Cash decreases when buying (positive action), increases when selling (negative action)
        # Also deduct transaction costs
        cash_change = -np.sum(transaction_values) - total_transaction_cost
        self.asset_quantities[0] += cash_change
        
        # Update asset quantities
        self.asset_quantities[1:] += action
        
        # Check for negative quantities (invalid state)
        if np.any(self.asset_quantities < 0):
            # Penalty: negative of max asset price * max transaction size
            penalty = -np.max(self.asset_prices) * self.max_transaction
            done = True
            info = {'error': 'Negative asset quantity'}
            # Return current state with penalty
            return self._get_observation(), penalty, done, info
        
        # Move to next time period
        self.current_step += 1
        
        # Generate new asset prices for the next period
        self._generate_asset_prices()
        
        # Update total wealth
        self._update_state()
        
        # Calculate reward: change in total wealth
        reward = self.total_wealth - self.prev_wealth
        
        # Check if episode is done (all periods passed)
        done = self.current_step >= self.T
        
        info = {}
        
        return self._get_observation(), reward, done, info

    def _update_state(self):
        """Update the state after a step by calculating new total wealth."""
        self.total_wealth = np.sum(self.asset_prices * self.asset_quantities)

    def step(self, action):
        """Public method to take a step in the environment."""
        return self._STEP(action)

    def reset(self):
        """Public method to reset the environment."""
        return self._RESET()

    def seed(self, seed=None):
        """Set random seed for reproducibility."""
        self.np_random, seed = seeding.np_random(seed)
        return [seed]
