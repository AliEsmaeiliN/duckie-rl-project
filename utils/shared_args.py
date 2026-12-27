from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class SharedDuckieArgs:
    """Common Environment, Logging, and Base RL configurations"""
    # --- System & Execution ---
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    
    # --- Weights & Biases Logging ---
    track: bool = False
    wandb_project_name: str = "Duckie-RL-V2"
    wandb_entity: str = None
    run_notes: str = ""
    
    # --- Environment & Architecture ---
    env_id: str = "Oval-"
    num_envs: int = 1
    """parallel training envs, each in its own process. Every loop iteration collects num_envs transitions"""
    async_envs: bool = True
    """run the training envs in subprocesses, stepping them while the networks update"""
    grayscale: bool = True
    capture_video: bool = False
    
    # --- Evaluation & Saving ---
    eval_interval: int = 20000
    start_evaluation: int = 5e5
    eval_model: bool = True
    save_model: bool = True
    save_interval: int = 20000
    """every this many steps, save an actor-only checkpoint to runs/<run>/models/checkpoints/
    (~2.7 MB at 84x84, 0.35 MB at 42x42), e.g. to evaluate the run along its training in the
    Duckiematrix. 0 turns it off"""
    version: int = 0
    
    # --- Shared Off-Policy RL Hyperparameters ---
    total_timesteps: int = 1000000
    buffer_size: int = int(2e5)
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    learning_starts: int = int(10e3)
    policy_frequency: int = 2
    gradient_steps: int = 1
    """gradient updates per loop iteration (update-to-data ratio = gradient_steps / num_envs)"""
    buffer_device: str = "auto"
    """where the replay buffer lives: 'auto' (the training device) or 'cpu'"""
    
    # --- Duckietown specific arguments ---
    domain_rand: bool = False
    """texture/light randomization"""
    distortion: bool = False 
    """Simulates the fisheye lens"""
    dynamics_rand: bool = False
    """Simulates motor/trim imbalances"""
    camera_rand: bool = False 
    """Simulates mounting misalignments"""
    direction: str = "mixed"
    """Choosing the direction of the loop. CW, CCW or mixed"""
    curriculum_randomization: bool = True
    """Activating the randomizations gradually based on curriculum learning"""
    randomization_unlock_step: Optional[int] = None
    """with curriculum randomization: unlock the randomizations at this step even if the perfect-eval
    gate (risk-adjusted score >= 450) hasn't fired yet. None keeps the gate as the only trigger"""
    downscaled: bool = False
    """42x42 observations instead of 84x84 (the deploy pipeline must resize to match)"""

    # --- Wrapper Configuration ---
    motion_blur: bool = False
    """Simulates the blur from the moving duckiebot"""
    action_latency: bool = False
    """Simulates the action latency from the duckiebot"""
    action_delay_ms: Tuple[float, float] = (0.0, 0.0)
    """(min, max) actuation delay in ms for the training envs, sampled per episode and modelled inside the
    step (sub-frame). The real Duckiebot measures ~50-60 ms. (0, 0) is off. Stacks with --action-latency"""
    recovery_spawn_max_deg: float = 25.0
    """largest heading error (deg) of the curriculum's recovery spawns, which start once spawn difficulty > 0.5"""
    ema: bool = False
    """Use EMA action smoothing"""
    eval_ema: Optional[bool] = None
    """Override EMA action smoothing for evaluation. If None, inherits the training setting."""
    recovery: bool = False
    """Gives the robot 20 steps to recover"""
    jerk_penalty: bool = False
    """Adding the jerk penalty to the final reward"""
    preprocessing: bool = False
    """if toggled, applies the full sim-to-real visual enhancement stack (CLAHE, blur, contrast stretching)"""
    preprocessing_eval: Optional[bool] = None
    """Override preprocessing for evaluation. If None, inherits the training setting."""
    reward_type: str = "unf"
    """reward function, a key of REWARDS in utils/wrappers/reward_wrappers.py: unf, unfa, unf1, unf2, unf3 or adp"""


def pick_device(use_gpu: bool = True):
    """CUDA on Linux/Windows servers, MPS on Apple Silicon, else CPU."""
    import torch

    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if use_gpu and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
