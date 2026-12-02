"""Noise schedule for the BSP and matched diffusion policies."""

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler


def make_ddpm(num_train_timesteps=100, spacing="leading"):
    return DDPMScheduler(
        num_train_timesteps=num_train_timesteps, beta_schedule="squaredcos_cap_v2",
        clip_sample=True, prediction_type="epsilon", timestep_spacing=spacing,
    )
