"""Fast PPO trainer for ManiSkill with optional staggered resets.

Usage pattern for this release:
1) Baseline PPO (synchronous resets): leave `--staggered_resets` unset.
2) Staggered PPO: set `--staggered_resets=uniform_2`.

The implementation keeps ManiSkill's high-throughput vectorized rollout path and
adds a reset-gate mechanism (`rollout_gates`) to avoid expensive per-env reset
calls when partial terminations happen.
"""

import os

from mani_skill.utils import gym_utils
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.utils.wrappers.record import RecordEpisode
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"

import math
import sys
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import tensordict
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm
import tyro
from torch.utils.tensorboard import SummaryWriter
import wandb
from tensordict import from_module
from tensordict.nn import CudaGraphModule
from torch.distributions.normal import Normal


@dataclass
class Args:
    exp_name: Optional[str] = None
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "RLScaling"
    """the wandb's project name"""
    wandb_entity: Optional[str] = "sid-bharthulwar-harvard-university"
    """the entity (team) of wandb's project"""
    wandb_group: str = "PPO"
    """the group of the run for wandb"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_trajectory: bool = False
    """whether to save trajectory data into the `videos` folder"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    evaluate: bool = False
    """if toggled, only runs evaluation with the given model checkpoint and saves the evaluation trajectories"""
    checkpoint: Optional[str] = None
    """path to a pretrained checkpoint file to start evaluation/training from"""

    # Environment specific arguments
    env_id: str = "PickCube-v1"
    """the id of the environment"""
    env_vectorization: str = "gpu"
    """the type of environment vectorization to use"""
    num_envs: int = 512
    """the number of parallel environments"""
    num_eval_envs: int = 128
    """the number of parallel evaluation environments"""
    partial_reset: bool = True
    """whether to let parallel environments reset upon termination instead of truncation"""
    eval_partial_reset: bool = False
    """whether to let parallel evaluation environments reset upon termination instead of truncation"""
    num_steps: int = 50
    """the number of steps to run in each environment per policy rollout"""
    num_eval_steps: int = 50
    """the number of steps to run in each evaluation environment during evaluation"""
    reconfiguration_freq: Optional[int] = None
    """how often to reconfigure the environment during training"""
    eval_reconfiguration_freq: Optional[int] = 1
    """for benchmarking purposes we want to reconfigure the eval environment each reset to ensure objects are randomized in some tasks"""
    eval_freq: int = 25
    """evaluation frequency in terms of iterations"""
    save_train_video_freq: Optional[int] = None
    """frequency to save training videos in terms of iterations"""
    control_mode: Optional[str] = "pd_joint_delta_pos"
    """the control mode to use for the environment"""

    # Algorithm specific arguments
    total_timesteps: int = 200000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    anneal_lr: bool = False
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.9
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = 0.1
    """the target KL divergence threshold"""
    reward_scale: float = 1.0
    """Scale the reward by this factor"""
    finite_horizon_gae: bool = False

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

    # Torch optimizations
    compile: bool = False
    """whether to use torch.compile."""
    cudagraphs: bool = False
    """whether to use cudagraphs on top of compile."""

    # rl scaling laws project specific arguments
    staggered_resets: Optional[str] = None
    """Reset scheduling mode.

    - None: normal synchronous reset behavior.
    - "uniform_2": spread env elapsed steps uniformly over the horizon at startup
      and use reset gates to batch partial resets.
    """

    time_limit: int = 3600
    """the time limit for the experiment in seconds"""

    success_present: bool = True
    """whether to present success as a reward signal"""

    staggered_resets_periodicity: Optional[int] = None
    """the periodicity of staggered resets"""

    gate_capacity: Optional[int] = None
    """the capacity of a reset gate"""


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, n_obs, n_act, device=None):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_obs, 256, device=device)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256, device=device)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256, device=device)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1, device=device)),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(n_obs, 256, device=device)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256, device=device)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256, device=device)),
            nn.Tanh(),
            layer_init(nn.Linear(256, n_act, device=device), std=0.01*np.sqrt(2)),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, n_act, device=device))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, obs, action=None):
        action_mean = self.actor_mean(obs)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = action_mean + action_std * torch.randn_like(action_mean)
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(obs)

class Logger:
    def __init__(self, log_wandb=False, tensorboard: SummaryWriter = None) -> None:
        self.writer = tensorboard
        self.log_wandb = log_wandb
    def add_scalar(self, tag, scalar_value, step):
        if self.log_wandb:
            wandb.log({tag: scalar_value}, step=step)
        self.writer.add_scalar(tag, scalar_value, step)
    def close(self):
        self.writer.close()

def gae(next_obs, next_done, container, final_values):
    # bootstrap value if not done
    next_value = get_value(next_obs).reshape(-1)
    lastgaelam = 0
    nextnonterminals = (~container["dones"]).float().unbind(0)
    vals = container["vals"]
    vals_unbind = vals.unbind(0)
    rewards = container["rewards"].unbind(0)

    advantages = []
    nextnonterminal = (~next_done).float()
    nextvalues = next_value
    for t in range(args.num_steps - 1, -1, -1):
        cur_val = vals_unbind[t]
        # real_next_values = nextvalues * nextnonterminal
        real_next_values = nextnonterminal * nextvalues + final_values[t] # t instead of t+1
        delta = rewards[t] + args.gamma * real_next_values - cur_val
        advantages.append(delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam)
        lastgaelam = advantages[-1]

        nextnonterminal = nextnonterminals[t]
        nextvalues = cur_val

    advantages = container["advantages"] = torch.stack(list(reversed(advantages)))
    container["returns"] = advantages + vals
    return container

def rollout_gates(obs, done, steps_since_last_gate, total_partial_resets, total_timeouts):
    ts = []
    final_values = torch.zeros((args.num_steps, args.num_envs), device=device)
    for step in range(args.num_steps):

        # Print all unique values in base_env._elapsed_steps for debugging
        unique_elapsed_steps = torch.unique(envs.base_env._elapsed_steps)
        print(f"Step {step} unique elapsed steps: {unique_elapsed_steps.tolist()}", flush=True)
        
        # Print distribution of elapsed steps
        step_counts = {}
        for s in unique_elapsed_steps.tolist():
            count = (envs.base_env._elapsed_steps == s).sum().item()
            step_counts[s] = count
        
        print(f"Step {step} elapsed steps distribution: {step_counts}", flush=True)

        # ALGO LOGIC: action logic
        action, logprob, _, value = policy(obs=obs)
        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, reward, next_done, infos = step_func(action)
        
        current_partial_resets = torch.logical_and(next_done, envs.base_env._elapsed_steps < max_episode_steps)
        current_timeouts = torch.logical_and(next_done, envs.base_env._elapsed_steps >= max_episode_steps)

        total_partial_resets = torch.logical_or(total_partial_resets, current_partial_resets)
        total_timeouts = torch.logical_or(total_timeouts, current_timeouts)

        num_partial_resets = total_partial_resets.sum().item()
        num_timeouts = total_timeouts.sum().item()

        # Gate processing logic
        num_done = num_partial_resets + num_timeouts
        next_dones = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
        num_dones = next_dones.sum().item()
        new_next_obs = next_obs
        if num_done > 0:
            if steps_since_last_gate % args.num_steps == 0:
                # Get all done env indices sorted by elapsed_steps (descending)
                done_indices = torch.nonzero(next_done).squeeze(1)
                elapsed_steps = envs.base_env._elapsed_steps[done_indices]
                
                # Sort indices by elapsed steps in descending order
                _, sorted_idx = torch.sort(elapsed_steps, descending=True)
                priority_indices = done_indices[sorted_idx]
                
                # Split into partial resets and timeouts while maintaining order
                partial_mask = envs.base_env._elapsed_steps[priority_indices] < max_episode_steps
                partial_reset_indices = priority_indices[partial_mask]
                timeout_indices = priority_indices[~partial_mask]
                
                # Reset highest-elapsed-step envs first within capacity
                num_partial = min(len(partial_reset_indices), args.gate_capacity)
                num_timeout = min(len(timeout_indices), args.gate_capacity - num_partial)
                
                env_indices = torch.cat([
                    partial_reset_indices[:num_partial],
                    timeout_indices[:num_timeout]
                ])
                
                if env_indices.numel() > 0:
                    new_next_obs, infos = envs.reset(options={"env_idx": env_indices})
                    next_dones[env_indices] = True
                    
                    # Update flags only for actually reset envs
                    reset_partial = partial_reset_indices[:num_partial]
                    reset_timeout = timeout_indices[:num_timeout]
                    total_partial_resets[reset_partial] = False
                    total_timeouts[reset_timeout] = False

                # Force-update remaining envs' steps to prevent runaways
                remaining = done_indices[~torch.isin(done_indices, env_indices)]
                if remaining.numel() > 0:
                    envs.base_env._elapsed_steps[remaining] = torch.clamp(
                        envs.base_env._elapsed_steps[remaining] - max_episode_steps,
                        min=0
                    )
                
                steps_since_last_gate = 0

        done_mask = next_dones
        logger.add_scalar("train/reward", reward[next_done].float().mean(), global_step)
        logger.add_scalar("train/success", infos["success"][next_done].float().mean(), global_step)
        logger.add_scalar("charts/num_waiting_resets", num_dones, global_step)
        with torch.no_grad():
            final_values[step, torch.arange(args.num_envs, device=device)[next_done]] = agent.get_value(next_obs[next_done]).view(-1)
        next_obs = new_next_obs
        ts.append(
            tensordict.TensorDict._new_unsafe(
                obs=obs,
                dones=done,
                vals=value.flatten(),
                actions=action,
                logprobs=logprob,
                rewards=reward,
                batch_size=(args.num_envs,),
                timestep=envs.base_env._elapsed_steps.clone()
            )
        )
        # NOTE (stao): change here for gpu env
        obs = next_obs = next_obs
        done = next_done
        steps_since_last_gate += 1
        print(f"Steps since last gate: {steps_since_last_gate}", flush=True)
    # NOTE (stao): need to do .to(device) i think? otherwise container.device is None, not sure if this affects anything
    container = torch.stack(ts, 0).to(device)
    return next_obs, done, container, final_values, steps_since_last_gate, total_partial_resets, total_timeouts
        

def rollout(obs, done, steps_since_last_gate):
    ts = []
    final_values = torch.zeros((args.num_steps, args.num_envs), device=device)
    for step in range(args.num_steps):

        # Print all unique values in base_env._elapsed_steps for debugging
        unique_elapsed_steps = torch.unique(envs.base_env._elapsed_steps)
        print(f"Step {step} unique elapsed steps: {unique_elapsed_steps.tolist()}", flush=True)
        
        # Print distribution of elapsed steps
        step_counts = {}
        for s in unique_elapsed_steps.tolist():
            count = (envs.base_env._elapsed_steps == s).sum().item()
            step_counts[s] = count
        
        print(f"Step {step} elapsed steps distribution: {step_counts}", flush=True)

        # ALGO LOGIC: action logic
        action, logprob, _, value = policy(obs=obs)
        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, reward, next_done, infos = step_func(action)

        # Identify environments that are done but haven't reached max_episode_steps
        # These are environments that terminated for reasons other than reaching the time limit
        partial_resets = torch.logical_and(next_done, envs.base_env._elapsed_steps < max_episode_steps)
        
        # Count how many environments are in this state
        num_partial_resets = partial_resets.sum().item()
        
        if num_partial_resets > 0:
            print(f"Step {step} partial resets: {num_partial_resets} environments terminated before max steps", flush=True)
            
            # Get the indices of environments that need partial reset
            partial_reset_indices = torch.nonzero(partial_resets).squeeze(1)
            
            # Print the elapsed steps for these environments
            partial_reset_steps = envs.base_env._elapsed_steps[partial_reset_indices]
            print(f"Step {step} partial reset elapsed steps: {partial_reset_steps.tolist()}", flush=True)

        # handle resets:
        # Identify environments that have reached max_episode_steps
        next_done = torch.logical_or(partial_resets, envs.base_env._elapsed_steps >= max_episode_steps)
        num_dones = next_done.sum().item()
        new_next_obs = next_obs
        if num_dones > 0:

            if args.staggered_resets == "uniform_2":
                if steps_since_last_gate % args.num_steps == 0:
                    env_indices = torch.nonzero(next_done).squeeze(1)
                    if env_indices.numel() > 0:
                        new_next_obs, infos = envs.reset(options={"env_idx": env_indices})
                        print(f"Reset {env_indices.numel()} environments out of {num_dones} waiting", flush=True)
                    steps_since_last_gate = 0
                    num_dones = num_dones - env_indices.numel()

            # if False:
            #     if steps_since_last_gate == args.num_steps:
                    
            #         ###### GATE HANDLING CODE GOES HERE ######

            #         # num_waiting = global_done.sum()
            #         # num_resets = min(num_waiting, 2 * (args.num_envs * args.num_steps) // max_episode_steps)

            #         # # Get all indices of environments that are done
            #         # all_done_indices = torch.nonzero(global_done).squeeze(1)
            #         # # Randomly select num_resets indices from all done environments
            #         # perm = torch.randperm(all_done_indices.size(0), device=device)
            #         # env_indices = all_done_indices[perm[:num_resets]]


            #         # # Convert boolean mask to indices
            #         # # env_indices = torch.nonzero(next_done).squeeze(1)
            #         # if env_indices.numel() > 0:  # Only reset if there are environments that need resetting
            #         #     new_next_obs, infos = envs.reset(options={"env_idx": env_indices})
            #         # steps_since_last_gate = 0
            #         # global_done[env_indices] = False

            #         # # Print how many environments were reset
            #         # if num_resets > 0:
            #         #     print(f"Reset {num_resets} environments out of {num_waiting} waiting", flush=True)

            #         ###### GATE HANDLING CODE ENDS HERE ######

            #         env_indices = torch.nonzero(next_done).squeeze(1)
            #         if env_indices.numel() > 0:  # Only reset if there are environments that need resetting
            #             new_next_obs, infos = envs.reset(options={"env_idx": env_indices})
            #         steps_since_last_gate = 0
            #         num_dones = num_dones - env_indices.numel()
            #         print(f"Reset {env_indices.numel()} environments out of {num_dones} waiting", flush=True)
            else:
                env_indices = torch.nonzero(next_done).squeeze(1)
                if env_indices.numel() > 0:
                    new_next_obs, infos = envs.reset(options={"env_idx": env_indices})
                    print(f"Reset {env_indices.numel()} environments out of {num_dones} waiting", flush=True)
            done_mask = next_done
            logger.add_scalar("train/reward", reward[done_mask].float().mean(), global_step)
            logger.add_scalar("train/success", infos["success"][done_mask].float().mean(), global_step)
            logger.add_scalar("charts/num_waiting_resets", num_dones, global_step)
            with torch.no_grad():
                final_values[step, torch.arange(args.num_envs, device=device)[done_mask]] = agent.get_value(next_obs[done_mask]).view(-1)
            next_obs = new_next_obs
        ts.append(
            tensordict.TensorDict._new_unsafe(
                obs=obs,
                # cleanrl ppo examples associate the done with the previous obs (not the done resulting from action)
                dones=done,
                vals=value.flatten(),
                actions=action,
                logprobs=logprob,
                rewards=reward,
                batch_size=(args.num_envs,),
                timestep=envs.base_env._elapsed_steps.clone()
            )
        )
        # NOTE (stao): change here for gpu env
        obs = next_obs = next_obs
        done = next_done
        steps_since_last_gate += 1
        print(f"Steps since last gate: {steps_since_last_gate}", flush=True)
    # NOTE (stao): need to do .to(device) i think? otherwise container.device is None, not sure if this affects anything
    container = torch.stack(ts, 0).to(device)
    return next_obs, done, container, final_values, steps_since_last_gate


def update(obs, actions, logprobs, advantages, returns, vals):
    optimizer.zero_grad()
    _, newlogprob, entropy, newvalue = agent.get_action_and_value(obs, actions)
    logratio = newlogprob - logprobs
    ratio = logratio.exp()

    with torch.no_grad():
        # calculate approx_kl http://joschu.net/blog/kl-approx.html
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Policy loss
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # Value loss
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = vals + torch.clamp(
            newvalue - vals,
            -args.clip_coef,
            args.clip_coef,
        )
        v_loss_clipped = (v_clipped - returns) ** 2
        v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
        v_loss = 0.5 * v_loss_max.mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()

    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

    loss.backward()
    gn = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
    optimizer.step()

    return approx_kl, v_loss.detach(), pg_loss.detach(), entropy_loss.detach(), old_approx_kl, clipfrac, gn


update = tensordict.nn.TensorDictModule(
    update,
    in_keys=["obs", "actions", "logprobs", "advantages", "returns", "vals"],
    out_keys=["approx_kl", "v_loss", "pg_loss", "entropy_loss", "old_approx_kl", "clipfrac", "gn"],
)

if __name__ == "__main__":
    args = tyro.cli(Args)

    batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = batch_size // args.num_minibatches
    args.batch_size = args.num_minibatches * args.minibatch_size
    args.num_iterations = args.total_timesteps // args.batch_size
    if args.exp_name is None:
        args.exp_name = os.path.basename(__file__)[: -len(".py")]
        run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    else:
        run_name = args.exp_name

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    ####### Environment setup #######
    env_kwargs = dict(obs_mode="state", render_mode="rgb_array", sim_backend="gpu")
    if args.control_mode is not None:
        env_kwargs["control_mode"] = args.control_mode
    envs = gym.make(args.env_id, num_envs=args.num_envs if not args.evaluate else 1, reconfiguration_freq=args.reconfiguration_freq, **env_kwargs)
    eval_envs = gym.make(args.env_id, num_envs=args.num_eval_envs, reconfiguration_freq=args.eval_reconfiguration_freq, human_render_camera_configs=dict(shader_pack="default"), **env_kwargs)
    if isinstance(envs.action_space, gym.spaces.Dict):
        envs = FlattenActionSpaceWrapper(envs)
        eval_envs = FlattenActionSpaceWrapper(eval_envs)
    if args.capture_video or args.save_trajectory:
        eval_output_dir = f"runs/{run_name}/videos"
        if args.evaluate:
            eval_output_dir = f"{os.path.dirname(args.checkpoint)}/test_videos"
        print(f"Saving eval trajectories/videos to {eval_output_dir}")
        if args.save_train_video_freq is not None:
            save_video_trigger = lambda x : (x // args.num_steps) % args.save_train_video_freq == 0
            envs = RecordEpisode(envs, output_dir=f"runs/{run_name}/train_videos", save_trajectory=False, save_video_trigger=save_video_trigger, max_steps_per_video=args.num_steps, video_fps=30)
        eval_envs = RecordEpisode(eval_envs, output_dir=eval_output_dir, save_trajectory=args.save_trajectory, save_video=args.capture_video, trajectory_name="trajectory", max_steps_per_video=args.num_eval_steps, video_fps=30)
    envs = ManiSkillVectorEnv(envs, args.num_envs, auto_reset=False, ignore_terminations=not args.partial_reset, record_metrics=True)
    eval_envs = ManiSkillVectorEnv(eval_envs, args.num_eval_envs, ignore_terminations=not args.eval_partial_reset, record_metrics=True)
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    max_episode_steps = gym_utils.find_max_episode_steps_value(envs._env)
    logger = None
    if not args.evaluate:
        print("Running training")
        if args.track:
            import wandb
            config = vars(args)
            config["env_cfg"] = dict(**env_kwargs, num_envs=args.num_envs, env_id=args.env_id, reward_mode="normalized_dense", env_horizon=max_episode_steps, partial_reset=args.partial_reset)
            config["eval_env_cfg"] = dict(**env_kwargs, num_envs=args.num_eval_envs, env_id=args.env_id, reward_mode="normalized_dense", env_horizon=max_episode_steps, partial_reset=False)
            tags=["ppo", "walltime_efficient", f"GPU:{torch.cuda.get_device_name()}"]
            if args.staggered_resets is not None:
                tags.append(f"staggered_resets:{args.staggered_resets}")

            wandb.init(
                project=args.wandb_project_name,
                entity=args.wandb_entity,
                sync_tensorboard=False,
                config=config,
                name=run_name,
                save_code=True,
                group=args.wandb_group,
                tags=tags
            )
        writer = SummaryWriter(f"runs/{run_name}")
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
        )
        logger = Logger(log_wandb=args.track, tensorboard=writer)
    else:
        print("Running evaluation")
    n_act = math.prod(envs.single_action_space.shape)
    n_obs = math.prod(envs.single_observation_space.shape)
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    # Register step as a special op not to graph break
    # @torch.library.custom_op("mylib::step", mutates_args=())
    def step_func(action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # NOTE (stao): change here for gpu env
        next_obs, reward, terminations, truncations, info = envs.step(action)
        next_done = torch.logical_or(terminations, truncations)
        return next_obs, reward, next_done, info

    ####### Agent #######
    agent = Agent(n_obs, n_act, device=device)
    if args.checkpoint:
        agent.load_state_dict(torch.load(args.checkpoint))
    # Make a version of agent with detached params
    agent_inference = Agent(n_obs, n_act, device=device)
    agent_inference_p = from_module(agent).data
    agent_inference_p.to_module(agent_inference)

    ####### Optimizer #######
    optimizer = optim.Adam(
        agent.parameters(),
        lr=torch.tensor(args.learning_rate, device=device),
        eps=1e-5,
        capturable=args.cudagraphs and not args.compile,
    )

    ####### Executables #######
    # Define networks: wrapping the policy in a TensorDictModule allows us to use CudaGraphModule
    policy = agent_inference.get_action_and_value
    get_value = agent_inference.get_value

    # Compile policy
    if args.compile:
        policy = torch.compile(policy)
        gae = torch.compile(gae, fullgraph=True)
        update = torch.compile(update)

    if args.cudagraphs:
        policy = CudaGraphModule(policy)
        gae = CudaGraphModule(gae)
        update = CudaGraphModule(update)

    global_step = 0
    start_time = time.time()
    container_local = None
    next_obs = envs.reset()[0]
    next_done = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    pbar = tqdm.tqdm(range(1, args.num_iterations + 1))
    uniformity_metric = 0.0

    cumulative_times = defaultdict(float)

    def create_staggered_resets(max_episode_steps, num_envs, num_groups):
        # Map each environment to a phase group and assign an initial elapsed
        # step. This creates temporal diversity in each rollout batch.
        # Assign each env to a group (0 to num_groups-1)
        group_indices = torch.arange(num_envs, device=device) // (num_envs // num_groups)
        # Clip to handle case where num_envs doesn't divide evenly by num_groups
        group_indices = torch.clamp(group_indices, 0, num_groups - 1)
        
        # Calculate step size between groups to evenly distribute across max_episode_steps
        step_size = max_episode_steps // num_groups
        
        # Calculate the starting step for each env based on its group
        elapsed_steps = group_indices * step_size
        
        return elapsed_steps


    if args.staggered_resets == "uniform_2":
        args.staggered_resets_periodicity = max_episode_steps // args.num_steps
        envs.base_env._elapsed_steps = create_staggered_resets(max_episode_steps, args.num_envs, args.num_steps)
        args.gate_capacity = args.num_envs // args.num_steps

    steps_since_last_gate = 0
    total_partial_resets = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    total_timeouts = torch.zeros(args.num_envs, device=device, dtype=torch.bool)

    for iteration in pbar:
        agent.eval()
        if iteration % args.eval_freq == 1:
            stime = time.perf_counter()
            eval_obs, _ = eval_envs.reset()
            eval_metrics = defaultdict(list)
            num_episodes = 0
            successes_once = torch.zeros(args.num_eval_envs, dtype=torch.bool, device=device)
            for _ in range(args.num_eval_steps):
                with torch.no_grad():
                    eval_obs, eval_rew, eval_terminations, eval_truncations, eval_infos = eval_envs.step(agent.actor_mean(eval_obs))
                    if "final_info" in eval_infos:
                        mask = eval_infos["_final_info"]
                        num_episodes += mask.sum()

                        if args.success_present:
                            successes = eval_infos["final_info"]["success"][mask]
                            successes_once = successes_once | successes
                        else:
                            successes_once = torch.zeros(args.num_eval_envs, dtype=torch.bool, device=device)
                        for k, v in eval_infos["final_info"]["episode"].items():
                            eval_metrics[k].append(v)
            eval_metrics_mean = {}
            success_once = successes_once.float().mean().item()
            for k, v in eval_metrics.items():
                mean = torch.stack(v).float().mean()
                eval_metrics_mean[k] = mean
                if logger is not None:
                    logger.add_scalar(f"eval/{k}", mean, global_step)
            # pbar.set_description(
            #     f"success_once: {eval_metrics_mean['success_once']:.2f}, "
            #     f"return: {eval_metrics_mean['return']:.2f}"
            # )
            if logger is not None:
                eval_time = time.perf_counter() - stime
                cumulative_times["eval_time"] += eval_time
                logger.add_scalar("time/eval_time", eval_time, global_step)
                # logger.add_scalar("eval/success_once_2", success_once, global_step)


            if time.time() - start_time > args.time_limit or success_once > 0.9:
                print("exited early", flush=True)
                logger.close()
                envs.close()
                eval_envs.close()
                sys.exit(0)


            if args.evaluate:
                break
        if args.save_model and iteration % args.eval_freq == 1:
            model_path = f"runs/{run_name}/ckpt_{iteration}.pt"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"].copy_(lrnow)

        torch.compiler.cudagraph_mark_step_begin()  
        rollout_time = time.perf_counter()

        if args.staggered_resets == "uniform_2":
            next_obs, next_done, container, final_values, steps_since_last_gate, total_partial_resets, total_timeouts = rollout_gates(next_obs, next_done, steps_since_last_gate, total_partial_resets, total_timeouts)
        else:
            next_obs, next_done, container, final_values, steps_since_last_gate = rollout(next_obs, next_done, steps_since_last_gate)

        fractions = container["timestep"].flatten() / max_episode_steps
        # Approximate KL divergence to uniform distribution on [0,1]
        # Sort values and compare to uniform quantiles
        sorted_fracs = torch.sort(fractions)[0]
        uniform_quantiles = torch.linspace(0, 1, steps=len(fractions), device=device)
        # Use mean squared error as efficient approximation of KL divergence 
        uniformity_metric = ((sorted_fracs - uniform_quantiles) ** 2).mean()
        # Only move to CPU at the last moment when logging
        logger.add_scalar("charts/reset_uniformity", uniformity_metric.item(), global_step)
        

        rollout_time = time.perf_counter() - rollout_time
        cumulative_times["rollout_time"] += rollout_time
        global_step += container.numel()



        update_time = time.perf_counter()
        container = gae(next_obs, next_done, container, final_values)
        container_flat = container.view(-1)

        # Optimizing the policy and value network
        clipfracs = []
        updates_used = 0
        for epoch in range(args.update_epochs):
            b_inds = torch.randperm(container_flat.shape[0], device=device).split(args.minibatch_size)
            for b in b_inds:
                container_local = container_flat[b]

                out = update(container_local, tensordict_out=tensordict.TensorDict())
                clipfracs.append(out["clipfrac"])
                updates_used += 1
                if args.target_kl is not None and out["approx_kl"] > args.target_kl:
                    break
            else:
                continue
            break
        update_time = time.perf_counter() - update_time
        cumulative_times["update_time"] += update_time

        logger.add_scalar("charts/update_frac", updates_used / (args.update_epochs * len(b_inds)), global_step)

        logger.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        logger.add_scalar("losses/value_loss", out["v_loss"].item(), global_step)
        logger.add_scalar("losses/policy_loss", out["pg_loss"].item(), global_step)
        logger.add_scalar("losses/entropy", out["entropy_loss"].item(), global_step)
        logger.add_scalar("losses/old_approx_kl", out["old_approx_kl"].item(), global_step)
        logger.add_scalar("losses/approx_kl", out["approx_kl"].item(), global_step)
        logger.add_scalar("losses/clipfrac", torch.stack(clipfracs).mean().cpu().item(), global_step)
        logger.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
        logger.add_scalar("time/step", global_step, global_step)
        logger.add_scalar("time/update_time", update_time, global_step)
        logger.add_scalar("time/rollout_time", rollout_time, global_step)
        logger.add_scalar("time/rollout_fps", args.num_envs * args.num_steps / rollout_time, global_step)
        for k, v in cumulative_times.items():
            logger.add_scalar(f"time/total_{k}", v, global_step)
        logger.add_scalar("time/total_rollout+update_time", cumulative_times["rollout_time"] + cumulative_times["update_time"], global_step)
    if not args.evaluate:
        if args.save_model:
            model_path = f"runs/{run_name}/final_ckpt.pt"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
        logger.close()
    envs.close()
    eval_envs.close()
