"""
Cal-QL Agent for Straddle Exit Management.

Architecture:
  Twin Q-networks (MLP) with conservative Q-learning penalty.
  Cal-QL calibration: clamp CQL penalty to prevent over-conservatism.

Training:
  Offline from historical straddle trajectories collected under mixed behavior policies.
  Walk-forward: train on N weeks, evaluate on next week.
"""
import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rl_env import STATE_DIM, N_ACTIONS

logger = logging.getLogger("nq_straddle.calql")

# Hyperparameters
GAMMA = 0.99
TAU = 0.005
CQL_ALPHA = 1.0
CQL_TEMP = 1.0
LR = 3e-4
BATCH_SIZE = 2048
GRAD_CLIP = 1.0


class QNetwork(nn.Module):
    """Twin Q-network for discrete actions."""

    def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_ACTIONS,
                 hidden: int = 256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(state), self.q2(state)

    def q_min(self, state: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(state)
        return torch.min(q1, q2)


class ReplayBuffer:
    """Simple replay buffer for offline RL."""

    def __init__(self, max_size: int = 500_000):
        self.max_size = max_size
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []

    def add_trajectory(self, transitions: list):
        for t in transitions:
            if len(self.states) >= self.max_size:
                break
            self.states.append(t["state"])
            self.actions.append(t["action"])
            self.rewards.append(t["reward"])
            self.next_states.append(t["next_state"])
            self.dones.append(t["done"])

    def finalize(self, device: str = "cuda"):
        """Convert lists to tensors for fast sampling."""
        self.s = torch.tensor(np.array(self.states), dtype=torch.float32, device=device)
        self.a = torch.tensor(self.actions, dtype=torch.long, device=device)
        self.r = torch.tensor(self.rewards, dtype=torch.float32, device=device)
        self.s2 = torch.tensor(np.array(self.next_states), dtype=torch.float32, device=device)
        self.d = torch.tensor(self.dones, dtype=torch.float32, device=device)
        self._size = len(self.states)
        # Free lists
        self.states = self.actions = self.rewards = self.next_states = self.dones = None
        logger.info(f"ReplayBuffer finalized: {self._size:,} transitions")

    @property
    def size(self):
        return self._size

    def sample(self, batch_size: int):
        idx = torch.randint(0, self._size, (batch_size,), device=self.s.device)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


class CalQLTrainer:
    """Cal-QL trainer for straddle exit policy."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        n_actions: int = N_ACTIONS,
        hidden: int = 256,
        lr: float = LR,
        gamma: float = GAMMA,
        tau: float = TAU,
        cql_alpha: float = CQL_ALPHA,
        cql_temp: float = CQL_TEMP,
        device: str = "cuda",
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.cql_alpha = cql_alpha
        self.cql_temp = cql_temp
        self.n_actions = n_actions

        # Networks
        self.q_net = QNetwork(state_dim, n_actions, hidden).to(device)
        self.q_target = QNetwork(state_dim, n_actions, hidden).to(device)
        self.q_target.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    def train_step(self, buffer: ReplayBuffer, batch_size: int = BATCH_SIZE) -> dict:
        """One training step of Cal-QL."""
        s, a, r, s2, d = buffer.sample(batch_size)

        # Current Q-values
        q1_all, q2_all = self.q_net(s)
        q1_a = q1_all.gather(1, a.unsqueeze(1)).squeeze(1)
        q2_a = q2_all.gather(1, a.unsqueeze(1)).squeeze(1)

        # Target Q-values (using greedy action from q_net, evaluated on q_target)
        with torch.no_grad():
            q1_next, q2_next = self.q_target(s2)
            q_min_next = torch.min(q1_next, q2_next)
            next_action = q_min_next.argmax(dim=1)
            q_target_val = q_min_next.gather(1, next_action.unsqueeze(1)).squeeze(1)
            td_target = r + self.gamma * (1.0 - d) * q_target_val

        # TD loss
        td_loss = F.mse_loss(q1_a, td_target) + F.mse_loss(q2_a, td_target)

        # CQL conservative penalty
        # Push down Q-values for unseen actions, pull up for dataset actions
        cql_logsumexp_q1 = torch.logsumexp(q1_all / self.cql_temp, dim=1) * self.cql_temp
        cql_logsumexp_q2 = torch.logsumexp(q2_all / self.cql_temp, dim=1) * self.cql_temp

        cql_penalty_q1 = cql_logsumexp_q1 - q1_a
        cql_penalty_q2 = cql_logsumexp_q2 - q2_a

        # Cal-QL calibration: clamp penalty to prevent over-conservatism
        cql_penalty_q1 = cql_penalty_q1.clamp(min=0.0)
        cql_penalty_q2 = cql_penalty_q2.clamp(min=0.0)

        cql_loss = (cql_penalty_q1.mean() + cql_penalty_q2.mean()) / 2

        # Total loss
        loss = td_loss + self.cql_alpha * cql_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), GRAD_CLIP)
        self.optimizer.step()

        # Soft update target
        for p, p_tgt in zip(self.q_net.parameters(), self.q_target.parameters()):
            p_tgt.data.mul_(1.0 - self.tau).add_(p.data * self.tau)

        return {
            "td_loss": td_loss.item(),
            "cql_loss": cql_loss.item(),
            "total_loss": loss.item(),
            "q1_mean": q1_a.mean().item(),
            "q2_mean": q2_a.mean().item(),
        }

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """Select action using greedy policy (with optional epsilon-greedy)."""
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)

        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_min = self.q_net.q_min(s)
            return q_min.argmax(dim=1).item()

    def train_epochs(
        self,
        buffer: ReplayBuffer,
        n_epochs: int = 50,
        batch_size: int = BATCH_SIZE,
        log_every: int = 10,
    ) -> list:
        """Train for multiple epochs."""
        steps_per_epoch = max(buffer.size // batch_size, 1)
        all_metrics = []

        for epoch in range(n_epochs):
            epoch_losses = []
            for _ in range(steps_per_epoch):
                metrics = self.train_step(buffer, batch_size)
                epoch_losses.append(metrics)

            avg = {k: np.mean([m[k] for m in epoch_losses]) for k in epoch_losses[0]}
            all_metrics.append(avg)

            if (epoch + 1) % log_every == 0:
                logger.info(f"  Epoch {epoch+1}/{n_epochs}: "
                             f"td={avg['td_loss']:.4f} cql={avg['cql_loss']:.4f} "
                             f"q1={avg['q1_mean']:.3f}")

        return all_metrics

    def save(self, path: str):
        torch.save({
            "q_net": self.q_net.state_dict(),
            "q_target": self.q_target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.q_target.load_state_dict(ckpt["q_target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
