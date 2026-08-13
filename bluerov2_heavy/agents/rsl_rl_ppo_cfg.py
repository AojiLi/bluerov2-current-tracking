"""PPO runner configurations for the 6-D wrench tracker comparisons."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)


def _ppo_algorithm_cfg() -> RslRlPpoAlgorithmCfg:
    """Return the PPO recipe shared by the MLP and GRU comparisons."""

    return RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )


@configclass
class BlueROV2HeavyWrenchMLPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Memoryless baseline for the 23-D observation and 6-D wrench action."""

    seed = 42
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "bluerov2_heavy_wrench_mlp"
    empirical_normalization = None
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    clip_actions = 1.0
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        state_dependent_std=False,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
    )
    algorithm = _ppo_algorithm_cfg()


@configclass
class BlueROV2HeavyWrenchGRUPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Persistent GRU policy for the 23-D observation and 6-D wrench action."""

    seed = 42
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "bluerov2_heavy_wrench_gru"
    empirical_normalization = None
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    clip_actions = 1.0
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        noise_std_type="scalar",
        state_dependent_std=False,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
        rnn_type="gru",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
    )
    algorithm = _ppo_algorithm_cfg()


__all__ = [
    "BlueROV2HeavyWrenchGRUPPORunnerCfg",
    "BlueROV2HeavyWrenchMLPPORunnerCfg",
]
