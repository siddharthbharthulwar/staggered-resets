"""Core environment and PPO utilities for toy ablation experiments.

This module implements a small 1D chain environment and a lightweight PPO trainer
that the toy ablation scripts can reuse.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical


@dataclass
class TrainConfig:
    """Configuration for one toy PPO training run."""

    # Environment
    max_steps: int
    block_length: int = 5
    num_categories: int = 20
    num_envs: int = 512
    num_eval_envs: int = 128

    # PPO
    rollout_steps: int = 5
    total_updates: int = 150
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    num_minibatches: int = 4
    update_epochs: int = 4
    target_kl: float = 0.015

    # Toy dynamics
    progression_prob: float = 0.5
    k_correct_for_mastery: int = 3
    reset_stochasticity_lambda: float = 0.0
    apply_staggered: bool = False


class ToyChainEnv:
    """1D chain toy environment used in the paper ablations.

    Each episode lasts for `max_steps` interactions.
    The chain is divided into `num_blocks = max_steps // block_length` stages.
    At each stage, a single discrete target action is correct.

    Reward:
      +0.5 if chosen action matches the stage target, else -0.5.

    Progression gate:
      On each nominal stage transition, progression happens if either:
      1) the stage is mastered (>= k_correct_for_mastery correct actions), or
      2) Bernoulli(progression_prob) succeeds.

    Reset stochasticity:
      On episode end, reset starts from block b0 sampled from
      Poisson(reset_stochasticity_lambda), clamped to valid block range.
    """

    def __init__(
        self,
        max_steps: int,
        block_length: int,
        num_categories: int,
        num_envs: int,
        progression_prob: float,
        k_correct_for_mastery: int,
        reset_stochasticity_lambda: float,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if block_length <= 0:
            raise ValueError("block_length must be positive")
        if num_categories <= 1:
            raise ValueError("num_categories must be > 1")
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.max_steps = int(max_steps)
        self.block_length = int(block_length)
        self.num_categories = int(num_categories)
        self.num_envs = int(num_envs)

        self.progression_prob = float(progression_prob)
        self.k_correct_for_mastery = int(k_correct_for_mastery)
        self.reset_stochasticity_lambda = float(reset_stochasticity_lambda)

        self.num_blocks = max(1, self.max_steps // self.block_length)
        self.last_block_index = self.num_blocks - 1

        # Fixed answer key for the whole training run.
        self.correct_actions = torch.randint(0, self.num_categories, (self.num_blocks,), dtype=torch.long)

        # Per-env state.
        self.current_steps = torch.zeros(self.num_envs, dtype=torch.int32)
        self.current_blocks = torch.zeros(self.num_envs, dtype=torch.int32)
        self.correct_counts = torch.zeros((self.num_envs, self.num_blocks), dtype=torch.int32)

    def share_answer_key_from(self, other: "ToyChainEnv") -> None:
        """Copy the action key from another env for fair train/eval comparison."""
        self.correct_actions = other.correct_actions.clone()

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Reset selected envs and return current block ids for all envs."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long)
        if env_ids.numel() == 0:
            return self.current_blocks.clone()

        n = env_ids.numel()
        if self.reset_stochasticity_lambda > 0.0:
            rates = torch.full((n,), self.reset_stochasticity_lambda, dtype=torch.float32)
            sampled_blocks = torch.poisson(rates).to(torch.long)
            sampled_blocks.clamp_(0, self.last_block_index)
        else:
            sampled_blocks = torch.zeros(n, dtype=torch.long)

        reset_steps = sampled_blocks * self.block_length
        reset_steps.clamp_(0, self.max_steps - 1)

        self.current_steps[env_ids] = reset_steps.to(torch.int32)
        self.current_blocks[env_ids] = sampled_blocks.to(torch.int32)
        self.correct_counts[env_ids] = 0

        return self.current_blocks.clone()

    def apply_staggered_starts(self, num_groups: int) -> torch.Tensor:
        """Distribute env elapsed steps over the horizon before training starts."""
        if num_groups <= 1:
            return self.current_blocks.clone()

        num_groups = max(1, min(num_groups, self.num_envs, self.max_steps))

        # Evenly map envs to groups.
        group_ids = torch.arange(self.num_envs, dtype=torch.long) * num_groups // self.num_envs
        step_size = max(1, self.max_steps // num_groups)
        staggered_steps = (group_ids * step_size).clamp(max=self.max_steps - 1)

        self.current_steps = staggered_steps.to(torch.int32)
        self.current_blocks = (self.current_steps // self.block_length).clamp(max=self.last_block_index)
        self.correct_counts.zero_()

        return self.current_blocks.clone()

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance one step for every env.

        Args:
            actions: Long tensor of shape [num_envs], action category index.

        Returns:
            obs: current block ids after step/reset, shape [num_envs]
            rewards: shape [num_envs]
            dones: shape [num_envs], done flags from this transition
            info: dict with `successes` for envs that finished this step
        """
        if actions.shape != (self.num_envs,):
            raise ValueError(f"actions must have shape ({self.num_envs},), got {tuple(actions.shape)}")

        prev_blocks = self.current_blocks.clone()
        self.current_steps += 1

        # Nominal stage according to elapsed time.
        nominal_blocks = torch.clamp(self.current_steps // self.block_length, 0, self.last_block_index).to(torch.int32)

        # Decide which envs can progress at stage boundaries.
        transition_mask = (nominal_blocks > prev_blocks) & (prev_blocks < self.last_block_index)
        transition_envs = torch.where(transition_mask)[0]
        if transition_envs.numel() > 0:
            prev_stage_idx = prev_blocks[transition_envs].to(torch.long)
            mastered = self.correct_counts[transition_envs, prev_stage_idx] >= self.k_correct_for_mastery
            random_pass = torch.rand(transition_envs.numel()) < self.progression_prob
            should_progress = mastered | random_pass
            progress_envs = transition_envs[should_progress]
            self.current_blocks[progress_envs] = nominal_blocks[progress_envs]

        # Reward is based on the (possibly progressed) current stage.
        target_actions = self.correct_actions[self.current_blocks.to(torch.long)]
        correct = actions.to(torch.long) == target_actions
        rewards = correct.float() - 0.5

        # Track correct counts per (env, block) for mastery checks.
        correct_envs = torch.where(correct)[0]
        if correct_envs.numel() > 0:
            block_idx = self.current_blocks[correct_envs].to(torch.long)
            self.correct_counts[correct_envs, block_idx] += 1

        dones = self.current_steps >= self.max_steps
        successes = dones & (self.current_blocks == self.last_block_index)

        done_envs = torch.where(dones)[0]
        if done_envs.numel() > 0:
            self.reset(done_envs)

        return self.current_blocks.clone(), rewards, dones, {"successes": successes}


class ActorNet(nn.Module):
    """Policy network over discrete action categories."""

    def __init__(self, num_blocks: int, num_categories: int, embed_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(num_blocks, embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_categories)

    def forward(self, block_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(block_ids)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        return self.head(x)


class CriticNet(nn.Module):
    """Value network over block ids."""

    def __init__(self, num_blocks: int, embed_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(num_blocks, embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, block_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(block_ids)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        return self.head(x)


class RolloutBuffer:
    """Fixed-size rollout storage for PPO."""

    def __init__(self, num_steps: int, num_envs: int, device: torch.device) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device

        self.obs = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
        self.actions = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, num_envs), dtype=torch.bool, device=device)

    def add(
        self,
        t: int,
        obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        self.obs[t] = obs
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.values[t] = values
        self.dones[t] = dones

    def compute_gae(self, last_values: torch.Tensor, gamma: float, gae_lambda: float) -> Tuple[torch.Tensor, torch.Tensor]:
        advantages = torch.zeros_like(self.rewards)
        gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for t in reversed(range(self.num_steps)):
            next_values = last_values if t == self.num_steps - 1 else self.values[t + 1]
            not_done = (~self.dones[t]).float()
            delta = self.rewards[t] + gamma * next_values * not_done - self.values[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[t] = gae

        returns = advantages + self.values
        return advantages, returns

    def flatten(self, advantages: torch.Tensor, returns: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "obs": self.obs.reshape(-1),
            "actions": self.actions.reshape(-1),
            "log_probs": self.log_probs.reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
            "values": self.values.reshape(-1),
        }


def set_seed(seed: int) -> None:
    """Seed Python-independent RNGs used by this module."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _choose_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_policy(actor: ActorNet, env: ToyChainEnv, device: torch.device) -> Tuple[float, float]:
    """Run one deterministic eval episode per env and return (avg_return, success_rate)."""
    actor.eval()

    obs = env.reset().to(device)
    returns = torch.zeros(env.num_envs, dtype=torch.float32)
    finished = torch.zeros(env.num_envs, dtype=torch.bool)
    successes = torch.zeros(env.num_envs, dtype=torch.bool)

    max_eval_steps = env.max_steps * 2  # Safety cap in case an env gets stuck.
    for _ in range(max_eval_steps):
        with torch.no_grad():
            logits = actor(obs)
            actions = torch.argmax(logits, dim=-1)

        next_obs, rewards, dones, info = env.step(actions.cpu())

        active = ~finished
        returns[active] += rewards[active]

        just_finished = dones & (~finished)
        if just_finished.any():
            successes[just_finished] = info["successes"][just_finished]
            finished[just_finished] = True

        obs = next_obs.to(device)
        if finished.all():
            break

    return returns.mean().item(), successes.float().mean().item()


def train_single_seed(config: TrainConfig, seed: int, device: Optional[str] = None) -> Dict[str, object]:
    """Train PPO once and return final test metrics plus metadata."""
    set_seed(seed)
    torch_device = _choose_device(device)

    env = ToyChainEnv(
        max_steps=config.max_steps,
        block_length=config.block_length,
        num_categories=config.num_categories,
        num_envs=config.num_envs,
        progression_prob=config.progression_prob,
        k_correct_for_mastery=config.k_correct_for_mastery,
        reset_stochasticity_lambda=config.reset_stochasticity_lambda,
    )
    eval_env = ToyChainEnv(
        max_steps=config.max_steps,
        block_length=config.block_length,
        num_categories=config.num_categories,
        num_envs=config.num_eval_envs,
        progression_prob=config.progression_prob,
        k_correct_for_mastery=config.k_correct_for_mastery,
        reset_stochasticity_lambda=config.reset_stochasticity_lambda,
    )
    eval_env.share_answer_key_from(env)

    actor = ActorNet(env.num_blocks, config.num_categories).to(torch_device)
    critic = CriticNet(env.num_blocks).to(torch_device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.learning_rate)

    obs = env.reset().to(torch_device)
    if config.apply_staggered:
        groups = max(1, config.max_steps // config.rollout_steps)
        obs = env.apply_staggered_starts(groups).to(torch_device)

    batch_size = config.rollout_steps * config.num_envs
    minibatch_size = batch_size // config.num_minibatches

    for _ in range(config.total_updates):
        actor.train()
        critic.train()

        buffer = RolloutBuffer(config.rollout_steps, config.num_envs, torch_device)

        for t in range(config.rollout_steps):
            with torch.no_grad():
                logits = actor(obs)
                dist = Categorical(logits=logits)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
                values = critic(obs).squeeze(-1)

            next_obs, rewards, dones, _ = env.step(actions.cpu())

            buffer.add(
                t=t,
                obs=obs,
                actions=actions,
                log_probs=log_probs,
                rewards=rewards.to(torch_device),
                values=values,
                dones=dones.to(torch_device),
            )

            obs = next_obs.to(torch_device)

        with torch.no_grad():
            last_values = critic(obs).squeeze(-1)

        advantages, returns = buffer.compute_gae(last_values, config.gamma, config.gae_lambda)
        batch = buffer.flatten(advantages, returns)

        early_stop = False
        for _ in range(config.update_epochs):
            perm = torch.randperm(batch_size, device=torch_device)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                idx = perm[start:end]

                mb_obs = batch["obs"][idx]
                mb_actions = batch["actions"][idx]
                mb_old_log_probs = batch["log_probs"][idx]
                mb_advantages = batch["advantages"][idx]
                mb_returns = batch["returns"][idx]

                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                logits = actor(mb_obs)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()
                new_values = critic(mb_obs).squeeze(-1)

                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_values, mb_returns)

                approx_kl = 0.5 * ((new_log_probs - mb_old_log_probs) ** 2).mean().item()
                if approx_kl > config.target_kl:
                    early_stop = True
                    break

                actor_optimizer.zero_grad()
                (policy_loss - config.ent_coef * entropy).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
                actor_optimizer.step()

                critic_optimizer.zero_grad()
                (config.vf_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), config.max_grad_norm)
                critic_optimizer.step()

            if early_stop:
                break

    avg_return, success_rate = evaluate_policy(actor, eval_env, torch_device)

    return {
        "final_test_results": {
            "avg_return": float(avg_return),
            "success_rate": float(success_rate),
        },
        "params": {
            **asdict(config),
            "seed": int(seed),
            "device": str(torch_device),
        },
    }


def parse_int_list(csv: str) -> List[int]:
    """Parse a comma-separated integer list."""
    return [int(x.strip()) for x in csv.split(",") if x.strip()]


def parse_float_list(csv: str) -> List[float]:
    """Parse a comma-separated float list."""
    return [float(x.strip()) for x in csv.split(",") if x.strip()]


def staggered_modes(mode: str) -> List[bool]:
    """Map CLI mode names to staggered flags."""
    if mode == "both":
        return [False, True]
    if mode == "staggered":
        return [True]
    if mode == "non_staggered":
        return [False]
    raise ValueError(f"Unknown staggered mode: {mode}")


def summarize_matrix(matrix: np.ndarray) -> Tuple[List[float], List[float]]:
    """Return mean/std across seeds with NaN-safe behavior."""
    if matrix.ndim != 2:
        raise ValueError("Expected a 2D matrix [num_seeds, num_settings]")

    means = []
    stds = []
    for col in range(matrix.shape[1]):
        vals = matrix[:, col]
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            means.append(float("nan"))
            stds.append(float("nan"))
        else:
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
    return means, stds
