"""
AI Poker Bot - Neural Fictitious Self-Play (NFSP)
Deep RL implementation for Nash equilibrium approximation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque, namedtuple
import random
from typing import Tuple, List


# Experience replay buffers
Transition = namedtuple('Transition', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience replay buffer for RL training.
    Stores transitions and samples mini-batches.
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        """Add transition to buffer."""
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int) -> List[Transition]:
        """Sample random batch of transitions."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


class ReservoirBuffer:
    """
    Reservoir sampling buffer for average policy.
    Maintains uniform sample of past policies.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.total_added = 0

    def add(self, state: np.ndarray, action_probs: np.ndarray):
        """Add state-action pair using reservoir sampling."""
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action_probs))
        else:
            # Reservoir sampling: replace with probability capacity/total_added
            self.total_added += 1
            j = random.randint(0, self.total_added)
            if j < self.capacity:
                self.buffer[j] = (state, action_probs)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Sample batch from buffer."""
        if len(self.buffer) == 0:
            return np.array([]), np.array([])

        samples = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = np.array([s[0] for s in samples])
        actions = np.array([s[1] for s in samples])
        return states, actions

    def __len__(self):
        return len(self.buffer)


class DQNetwork(nn.Module):
    """
    Deep Q-Network for best response learning.
    Approximates Q-values for each action.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(DQNetwork, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

        # Initialize weights
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)

    def forward(self, x):
        """Forward pass through network."""
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class PolicyNetwork(nn.Module):
    """
    Policy network for average strategy.
    Outputs probability distribution over actions.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(PolicyNetwork, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)

    def forward(self, x):
        """Forward pass through network."""
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)


class NFSPAgent:
    """
    Neural Fictitious Self-Play agent.
    Combines Deep Q-Learning with supervised learning of average policy.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        rl_buffer_size: int = 200000,
        sl_buffer_size: int = 2000000,
        batch_size: int = 128,
        learning_rate: float = 0.0001,
        gamma: float = 0.99,
        epsilon_start: float = 0.06,
        epsilon_end: float = 0.001,
        epsilon_decay: int = 10000000,
        anticipatory_param: float = 0.1
    ):
        """
        Initialize NFSP agent.

        Args:
            state_dim: Dimension of state representation
            action_dim: Number of actions
            hidden_dim: Hidden layer size
            rl_buffer_size: Replay buffer size for RL
            sl_buffer_size: Reservoir buffer size for SL
            batch_size: Mini-batch size
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Epsilon decay steps
            anticipatory_param: Anticipatory parameter (η)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.gamma = gamma
        self.anticipatory_param = anticipatory_param

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Q-network for best response (RL)
        self.q_network = DQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_q_network = DQNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        self.q_optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # Policy network for average strategy (SL)
        self.policy_network = PolicyNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.policy_optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)

        # Experience buffers
        self.rl_buffer = ReplayBuffer(rl_buffer_size)
        self.sl_buffer = ReservoirBuffer(sl_buffer_size)

        # Epsilon-greedy exploration
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps = 0

        # Training statistics
        self.q_losses = []
        self.policy_losses = []

    def get_epsilon(self) -> float:
        """Get current epsilon for exploration."""
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-self.steps / self.epsilon_decay)
        return epsilon

    def select_action(self, state: np.ndarray, mode: str = 'best_response') -> int:
        """
        Select action using current policy.

        Args:
            state: Current state
            mode: 'best_response' (RL) or 'average_policy' (SL)

        Returns:
            Selected action index
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        if mode == 'best_response':
            # Epsilon-greedy with Q-network
            if random.random() < self.get_epsilon():
                return random.randint(0, self.action_dim - 1)
            else:
                with torch.no_grad():
                    q_values = self.q_network(state_tensor)
                    return q_values.argmax().item()

        else:  # average_policy
            # Sample from policy network
            with torch.no_grad():
                action_probs = self.policy_network(state_tensor)
                action_dist = torch.distributions.Categorical(action_probs)
                return action_dist.sample().item()

    def get_action_probabilities(self, state: np.ndarray) -> np.ndarray:
        """Get action probability distribution from policy network."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.policy_network(state_tensor)
        return probs.cpu().numpy()[0]

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        mode: str
    ):
        """
        Store transition in appropriate buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            mode: Which policy was used
        """
        # Store in RL buffer if using best response
        if mode == 'best_response':
            self.rl_buffer.push(state, action, reward, next_state, done)

        # Store in SL buffer regardless (for average policy)
        action_probs = np.zeros(self.action_dim)
        action_probs[action] = 1.0  # One-hot encoding
        self.sl_buffer.add(state, action_probs)

        self.steps += 1

    def train_q_network(self):
        """Train Q-network using experience replay (DQN)."""
        if len(self.rl_buffer) < self.batch_size:
            return

        # Sample batch
        transitions = self.rl_buffer.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        # Convert to tensors
        state_batch = torch.FloatTensor(np.array(batch.state)).to(self.device)
        action_batch = torch.LongTensor(batch.action).to(self.device)
        reward_batch = torch.FloatTensor(batch.reward).to(self.device)
        next_state_batch = torch.FloatTensor(np.array(batch.next_state)).to(self.device)
        done_batch = torch.FloatTensor(batch.done).to(self.device)

        # Compute current Q values
        current_q_values = self.q_network(state_batch).gather(1, action_batch.unsqueeze(1))

        # Compute target Q values using target network
        with torch.no_grad():
            next_q_values = self.target_q_network(next_state_batch).max(1)[0]
            target_q_values = reward_batch + self.gamma * next_q_values * (1 - done_batch)

        # Compute loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

        # Optimize
        self.q_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.q_optimizer.step()

        self.q_losses.append(loss.item())

    def train_policy_network(self):
        """Train policy network using supervised learning."""
        if len(self.sl_buffer) < self.batch_size:
            return

        # Sample batch from reservoir
        states, action_probs = self.sl_buffer.sample(self.batch_size)

        if len(states) == 0:
            return

        # Convert to tensors
        state_batch = torch.FloatTensor(states).to(self.device)
        target_probs = torch.FloatTensor(action_probs).to(self.device)

        # Predict probabilities
        predicted_probs = self.policy_network(state_batch)

        # Cross-entropy loss
        loss = F.cross_entropy(predicted_probs, target_probs)

        # Optimize
        self.policy_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), 1.0)
        self.policy_optimizer.step()

        self.policy_losses.append(loss.item())

    def update_target_network(self):
        """Update target Q-network with current Q-network weights."""
        self.target_q_network.load_state_dict(self.q_network.state_dict())

    def train_step(self):
        """
        Perform one training step.
        Trains both Q-network and policy network.
        """
        self.train_q_network()
        self.train_policy_network()

    def save(self, filepath: str):
        """Save agent networks."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_q_network': self.target_q_network.state_dict(),
            'policy_network': self.policy_network.state_dict(),
            'q_optimizer': self.q_optimizer.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'steps': self.steps
        }, filepath)
        print(f"Agent saved to {filepath}")

    def load(self, filepath: str):
        """Load agent networks."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network'])
        self.policy_network.load_state_dict(checkpoint['policy_network'])
        self.q_optimizer.load_state_dict(checkpoint['q_optimizer'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        self.steps = checkpoint['steps']
        print(f"Agent loaded from {filepath}")


def demo_nfsp():
    """Demonstrate NFSP training."""
    print("=== Neural Fictitious Self-Play (NFSP) ===\n")

    # Create agent
    state_dim = 52  # Simplified: one-hot encoding of card
    action_dim = 3  # Fold, Call, Raise

    agent = NFSPAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128,
        batch_size=128,
        learning_rate=0.0001
    )

    print(f"Agent initialized with {state_dim}-dim state, {action_dim} actions")
    print(f"Q-Network parameters: {sum(p.numel() for p in agent.q_network.parameters()):,}")
    print(f"Policy Network parameters: {sum(p.numel() for p in agent.policy_network.parameters()):,}")

    # Training loop (simplified demo)
    num_episodes = 1000
    target_update_freq = 100

    print(f"\nTraining for {num_episodes} episodes...\n")

    for episode in range(num_episodes):
        # Decide which policy to use (anticipatory parameter)
        if random.random() < agent.anticipatory_param:
            mode = 'average_policy'
        else:
            mode = 'best_response'

        # Simulate episode (simplified)
        state = np.random.randn(state_dim)
        done = False
        episode_reward = 0

        for _ in range(10):  # Max 10 steps per episode
            # Select action
            action = agent.select_action(state, mode=mode)

            # Simulate environment (dummy)
            next_state = np.random.randn(state_dim)
            reward = np.random.randn()
            done = random.random() < 0.1

            # Store transition
            agent.store_transition(state, action, reward, next_state, done, mode)

            # Train networks
            agent.train_step()

            episode_reward += reward
            state = next_state

            if done:
                break

        # Update target network periodically
        if episode % target_update_freq == 0:
            agent.update_target_network()

        if (episode + 1) % 100 == 0:
            avg_q_loss = np.mean(agent.q_losses[-100:]) if agent.q_losses else 0
            avg_policy_loss = np.mean(agent.policy_losses[-100:]) if agent.policy_losses else 0
            print(f"Episode {episode + 1}/{num_episodes} - "
                  f"Q Loss: {avg_q_loss:.4f}, "
                  f"Policy Loss: {avg_policy_loss:.4f}, "
                  f"Epsilon: {agent.get_epsilon():.4f}")

    print("\nTraining complete!")
    print(f"Total transitions: {len(agent.rl_buffer):,} (RL), {len(agent.sl_buffer):,} (SL)")


if __name__ == "__main__":
    demo_nfsp()
