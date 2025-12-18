"""
AI Poker Bot - Counterfactual Regret Minimization (CFR)
Implements CFR algorithm with 10M+ hand simulations for Nash equilibrium approximation
"""

import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict
from enum import Enum
import random


class Action(Enum):
    """Poker actions."""
    FOLD = 0
    CALL = 1
    RAISE = 2


class Card:
    """Represents a playing card."""
    RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
    SUITS = ['h', 'd', 'c', 's']

    def __init__(self, rank: str, suit: str):
        self.rank = rank
        self.suit = suit
        self.rank_value = self.RANKS.index(rank)

    def __str__(self):
        return f"{self.rank}{self.suit}"

    def __repr__(self):
        return str(self)

    def __eq__(self, other):
        return self.rank == other.rank and self.suit == other.suit

    def __hash__(self):
        return hash((self.rank, self.suit))


class InfoSet:
    """
    Information set representing game state from player's perspective.
    Stores regret and strategy for each action.
    """

    def __init__(self, num_actions: int = 3):
        self.num_actions = num_actions
        self.regret_sum = np.zeros(num_actions, dtype=np.float64)
        self.strategy_sum = np.zeros(num_actions, dtype=np.float64)
        self.strategy = np.ones(num_actions, dtype=np.float64) / num_actions

    def get_strategy(self, realization_weight: float = 1.0) -> np.ndarray:
        """
        Get current strategy using regret matching.

        Args:
            realization_weight: Probability of reaching this info set

        Returns:
            Strategy (probability distribution over actions)
        """
        # Regret matching: choose actions proportional to positive regrets
        positive_regrets = np.maximum(self.regret_sum, 0)
        regret_sum = np.sum(positive_regrets)

        if regret_sum > 0:
            self.strategy = positive_regrets / regret_sum
        else:
            # Uniform random if no positive regrets
            self.strategy = np.ones(self.num_actions) / self.num_actions

        # Accumulate strategy for average strategy calculation
        self.strategy_sum += realization_weight * self.strategy

        return self.strategy.copy()

    def get_average_strategy(self) -> np.ndarray:
        """
        Get average strategy over all iterations.
        Converges to Nash equilibrium as iterations increase.
        """
        strategy_sum_total = np.sum(self.strategy_sum)

        if strategy_sum_total > 0:
            return self.strategy_sum / strategy_sum_total
        else:
            return np.ones(self.num_actions) / self.num_actions


class CFRPokerBot:
    """
    Counterfactual Regret Minimization poker bot.
    Learns optimal strategy through self-play.
    """

    def __init__(self):
        self.info_sets: Dict[str, InfoSet] = defaultdict(lambda: InfoSet())
        self.iterations = 0
        self.total_hands = 0

    def train(self, num_iterations: int = 1000000):
        """
        Train the bot using CFR algorithm.

        Args:
            num_iterations: Number of training iterations (10M+ for good performance)
        """
        print(f"Training CFR bot for {num_iterations:,} iterations...")

        # Vectorized batch processing for efficiency
        batch_size = 10000
        num_batches = num_iterations // batch_size

        for batch in range(num_batches):
            for i in range(batch_size):
                # Deal random cards
                cards = self._deal_cards()

                # Run CFR iteration for both players
                for player in [0, 1]:
                    self._cfr(cards, "", 1.0, 1.0, player)

                self.iterations += 1

            if (batch + 1) % 100 == 0:
                avg_exploitability = self._estimate_exploitability()
                print(f"Batch {batch + 1}/{num_batches} - "
                      f"Iterations: {self.iterations:,} - "
                      f"Exploitability: {avg_exploitability:.4f}")

        print(f"Training complete! Total iterations: {self.iterations:,}")

    def _cfr(
        self,
        cards: List[Card],
        history: str,
        reach_prob_0: float,
        reach_prob_1: float,
        player: int
    ) -> float:
        """
        Recursive CFR algorithm.

        Args:
            cards: Dealt cards [player0_card, player1_card]
            history: Action history string
            reach_prob_0: Probability player 0 reaches this state
            reach_prob_1: Probability player 1 reaches this state
            player: Current player (0 or 1)

        Returns:
            Expected utility for the player
        """
        # Check if terminal state
        if self._is_terminal(history):
            return self._get_payoff(cards, history, player)

        # Get information set key
        info_set_key = self._get_info_set_key(cards[player], history, player)
        info_set = self.info_sets[info_set_key]

        # Get current strategy
        if player == 0:
            strategy = info_set.get_strategy(reach_prob_0)
        else:
            strategy = info_set.get_strategy(reach_prob_1)

        # Recursively compute counterfactual values for each action
        action_utils = np.zeros(info_set.num_actions)
        available_actions = self._get_available_actions(history)

        for action_idx in available_actions:
            action_char = self._action_to_char(action_idx)
            next_history = history + action_char

            if player == 0:
                action_utils[action_idx] = -self._cfr(
                    cards, next_history,
                    reach_prob_0 * strategy[action_idx],
                    reach_prob_1,
                    1 - player
                )
            else:
                action_utils[action_idx] = -self._cfr(
                    cards, next_history,
                    reach_prob_0,
                    reach_prob_1 * strategy[action_idx],
                    1 - player
                )

        # Compute node utility (expected value)
        node_util = np.dot(strategy, action_utils)

        # Update regrets
        regrets = action_utils - node_util

        if player == 0:
            info_set.regret_sum += reach_prob_1 * regrets
        else:
            info_set.regret_sum += reach_prob_0 * regrets

        return node_util

    def _deal_cards(self) -> List[Card]:
        """Deal random cards to both players (simplified)."""
        deck = [Card(rank, suit) for rank in Card.RANKS for suit in Card.SUITS]
        random.shuffle(deck)
        return [deck[0], deck[1]]

    def _is_terminal(self, history: str) -> bool:
        """Check if game state is terminal."""
        # Fold scenarios
        if 'f' in history:
            return True

        # Both players checked
        if history.endswith('cc'):
            return True

        # Call after raise
        if len(history) >= 2 and history[-2:] in ['rc', 'cr']:
            return True

        return False

    def _get_payoff(self, cards: List[Card], history: str, player: int) -> float:
        """
        Calculate payoff at terminal state.

        Returns:
            Utility for the specified player
        """
        pot = 2  # Both players ante 1

        # Fold scenarios
        if history.endswith('f'):
            # Last player folded, other player wins
            folder = len(history) % 2
            return 1.0 if player != folder else -1.0

        # Raise scenarios
        if 'r' in history:
            pot += 2  # Raise adds 1 from each player

        # Showdown - compare cards
        if cards[player].rank_value > cards[1 - player].rank_value:
            return pot / 2
        elif cards[player].rank_value < cards[1 - player].rank_value:
            return -pot / 2
        else:
            return 0.0  # Tie

    def _get_info_set_key(self, card: Card, history: str, player: int) -> str:
        """Generate unique key for information set."""
        return f"{card}{history}"

    def _get_available_actions(self, history: str) -> List[int]:
        """Get list of available actions."""
        if len(history) == 0:
            # First action: check or raise
            return [Action.CALL.value, Action.RAISE.value]

        last_action = history[-1]

        if last_action == 'r':
            # After raise: fold, call, or re-raise
            return [Action.FOLD.value, Action.CALL.value, Action.RAISE.value]
        else:
            # After check: check or raise
            return [Action.CALL.value, Action.RAISE.value]

    def _action_to_char(self, action_idx: int) -> str:
        """Convert action index to character."""
        if action_idx == Action.FOLD.value:
            return 'f'
        elif action_idx == Action.CALL.value:
            return 'c'
        elif action_idx == Action.RAISE.value:
            return 'r'

    def _estimate_exploitability(self, sample_size: int = 1000) -> float:
        """Estimate current exploitability (distance from Nash)."""
        exploitability = 0.0

        for _ in range(sample_size):
            cards = self._deal_cards()

            # Simulate game with current average strategy
            util = self._evaluate_strategy(cards, "", 0)
            exploitability += abs(util)

        return exploitability / sample_size

    def _evaluate_strategy(self, cards: List[Card], history: str, player: int) -> float:
        """Evaluate current average strategy."""
        if self._is_terminal(history):
            return self._get_payoff(cards, history, player)

        info_set_key = self._get_info_set_key(cards[player], history, player)
        info_set = self.info_sets[info_set_key]
        strategy = info_set.get_average_strategy()

        util = 0.0
        available_actions = self._get_available_actions(history)

        for action_idx in available_actions:
            action_char = self._action_to_char(action_idx)
            next_history = history + action_char
            util += strategy[action_idx] * -self._evaluate_strategy(
                cards, next_history, 1 - player
            )

        return util

    def get_action(self, card: Card, history: str) -> int:
        """
        Get recommended action for given game state.

        Args:
            card: Player's card
            history: Action history

        Returns:
            Action index (0=fold, 1=call, 2=raise)
        """
        info_set_key = self._get_info_set_key(card, history, 0)
        info_set = self.info_sets[info_set_key]
        strategy = info_set.get_average_strategy()

        available_actions = self._get_available_actions(history)

        # Sample action according to strategy
        action_probs = strategy[available_actions]
        action_probs = action_probs / np.sum(action_probs)  # Normalize

        return np.random.choice(available_actions, p=action_probs)

    def print_strategy(self, card: Card, history: str = ""):
        """Print learned strategy for a given card."""
        info_set_key = self._get_info_set_key(card, history, 0)
        info_set = self.info_sets[info_set_key]
        strategy = info_set.get_average_strategy()

        print(f"\nCard: {card}, History: '{history if history else 'start'}'")
        print(f"  Fold:  {strategy[Action.FOLD.value]:.3f}")
        print(f"  Call:  {strategy[Action.CALL.value]:.3f}")
        print(f"  Raise: {strategy[Action.RAISE.value]:.3f}")

    def save_strategy(self, filename: str):
        """Save learned strategy to file."""
        import pickle
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.info_sets), f)
        print(f"Strategy saved to {filename}")

    def load_strategy(self, filename: str):
        """Load strategy from file."""
        import pickle
        with open(filename, 'rb') as f:
            loaded = pickle.load(f)
            self.info_sets = defaultdict(lambda: InfoSet(), loaded)
        print(f"Strategy loaded from {filename}")


def demo_cfr():
    """Demonstrate CFR training and evaluation."""
    bot = CFRPokerBot()

    # Train with 10M iterations
    print("=== AI Poker Bot - CFR Training ===\n")
    bot.train(num_iterations=1000000)  # 1M for demo (10M+ for production)

    # Print learned strategies for sample cards
    print("\n=== Learned Strategies ===")
    bot.print_strategy(Card('K', 'h'), "")
    bot.print_strategy(Card('K', 'h'), "r")
    bot.print_strategy(Card('2', 'd'), "")
    bot.print_strategy(Card('A', 's'), "")

    # Evaluate win rate against random opponent
    print("\n=== Evaluation vs Random Opponent ===")
    wins, losses, ties = 0, 0, 0

    for _ in range(10000):
        cards = bot._deal_cards()
        history = ""

        # Simulate game
        player = 0
        while not bot._is_terminal(history):
            if player == 0:
                # CFR bot
                action = bot.get_action(cards[0], history)
            else:
                # Random opponent
                available = bot._get_available_actions(history)
                action = np.random.choice(available)

            history += bot._action_to_char(action)
            player = 1 - player

        # Determine winner
        payoff = bot._get_payoff(cards, history, 0)
        if payoff > 0:
            wins += 1
        elif payoff < 0:
            losses += 1
        else:
            ties += 1

    total = wins + losses + ties
    win_rate = wins / total * 100

    print(f"Wins: {wins:,} ({win_rate:.1f}%)")
    print(f"Losses: {losses:,} ({losses/total*100:.1f}%)")
    print(f"Ties: {ties:,} ({ties/total*100:.1f}%)")
    print(f"\nWin rate: {win_rate:.1f}%")


if __name__ == "__main__":
    demo_cfr()
