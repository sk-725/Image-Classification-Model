from dataclasses import dataclass

@dataclass
class Config:
    # Dataset
    num_classes: int = 100
    image_size: int = 32
    data_dir: str = "./data"

    # Optimization
    epochs: int = 60
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    use_amp: bool = True

    # Scheduler
    cosine_tmax: int = 60  # usually = epochs

    # Runtime
    num_workers: int = 4
    seed: int = 42

    # Paths
    run_dir: str = "runs"
    best_ckpt: str = "runs/best.pt"
