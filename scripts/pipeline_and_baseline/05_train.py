#!/usr/bin/env python
"""
Advanced DNA Variant Effect Prediction Trainer.
Standards implemented:
- Centralized YAML Configuration
- DNA Data Augmentation (Random Reverse Complement)
- Automatic Mixed Precision (AMP) training for 2-3x speedup
- ReduceLROnPlateau learning rate scheduler
- Early Stopping to prevent overfitting
- Standard logging to file and console
- Evaluation metrics: Pearson r, Spearman rho, MAE, R2 score
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import logging
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add current folder to path to allow absolute imports
sys.path.append(str(Path(__file__).resolve().parent))
import config as cfg_loader
import dataset as ds_loader

# Import model architecture using importlib because of leading numbers
import importlib
model_module = importlib.import_module("04_model")
DNAModel = model_module.DNAModel

def pearson_correlation_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Computes 1 - Pearson correlation coefficient in a differentiable way.
    Input shapes: x (batch_size, 1), y (batch_size, 1)
    """
    x = x.squeeze(-1)
    y = y.squeeze(-1)
    if x.size(0) <= 1:
        return torch.tensor(0.0, device=x.device)
    
    x_mean = torch.mean(x)
    y_mean = torch.mean(y)
    
    x_diff = x - x_mean
    y_diff = y - y_mean
    
    x_std = torch.std(x)
    y_std = torch.std(y)
    if x_std < 1e-6 or y_std < 1e-6:
        return torch.tensor(0.0, device=x.device)
        
    numerator = torch.sum(x_diff * y_diff)
    denominator = torch.sqrt(torch.sum(x_diff ** 2) * torch.sum(y_diff ** 2) + 1e-8)
    
    r = numerator / denominator
    return 1.0 - r

# Setup Logging
def setup_logger(logs_dir: Path):
    logs_dir.mkdir(exist_ok=True)
    log_file = logs_dir / "train.log"
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    # File Handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience: int = 3, delta: float = 0.0, verbose: bool = True):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: nn.Module, optimizer: optim.Optimizer, epoch: int, checkpoint_path: Path):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model, optimizer, epoch, checkpoint_path)
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.verbose:
                logging.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model, optimizer, epoch, checkpoint_path)
            self.counter = 0

    def save_checkpoint(self, val_loss: float, model: nn.Module, optimizer: optim.Optimizer, epoch: int, checkpoint_path: Path):
        """Saves model when validation loss decreases."""
        logging.info(f"Validation loss decreased. Saving best checkpoint to {checkpoint_path}...")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
        }, checkpoint_path)

def main():
    parser = argparse.ArgumentParser(description="MLE Training Pipeline for DNA Variant Effect Prediction")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size from config")
    parser.add_argument("--max_train", type=int, default=None, help="Override max train samples")
    parser.add_argument("--max_val", type=int, default=None, help="Override max validation samples")
    args = parser.parse_args()

    # Load configuration
    config = cfg_loader.load_config(args.config)
    
    # Path resolution
    base_dir = Path(config.paths.base_dir)
    parquet_path = base_dir / getattr(config.paths, "dataset_parquet", "processed/dataset.parquet")
    sequences_path = base_dir / config.paths.sequences_csv
    variants_path = base_dir / config.paths.filtered_variants_csv
    models_dir = base_dir / config.paths.models_dir
    reports_dir = base_dir / config.paths.reports_dir
    logs_dir = base_dir / config.paths.logs_dir

    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)

    # Initialize Logger
    setup_logger(logs_dir)
    logging.info("--- Starting DNA deep learning training pipeline (MLE Mode) ---")

    # Hyperparameter Overrides
    epochs = args.epochs if args.epochs is not None else config.training.epochs
    batch_size = args.batch_size if args.batch_size is not None else config.training.batch_size
    max_train_samples = args.max_train if args.max_train is not None else config.training.max_train_samples
    max_val_samples = args.max_val if args.max_val is not None else config.training.max_val_samples
    
    logging.info(f"Loaded config from: {args.config}")
    logging.info(f"Epochs: {epochs} | Batch Size: {batch_size}")
    logging.info(f"Max train samples: {max_train_samples} | Max val samples: {max_val_samples}")
    logging.info(f"DNA Augmentation: {config.training.use_augmentation} | Mixed Precision (AMP): {config.training.use_amp}")

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Compute Device: {device}")

    # Datasets and loaders
    train_dataset = ds_loader.DNAStreamingDataset(
        parquet_path=parquet_path,
        sequences_path=sequences_path, 
        variants_path=variants_path, 
        mode="train", 
        max_samples=max_train_samples, 
        use_augmentation=config.training.use_augmentation,
        use_log1p=True
    )
    val_dataset = ds_loader.DNAStreamingDataset(
        parquet_path=parquet_path,
        sequences_path=sequences_path, 
        variants_path=variants_path, 
        mode="val", 
        max_samples=max_val_samples, 
        use_augmentation=False,
        use_log1p=True
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0)

    # Instantiate Model with scale_output=2.0 for log1p space
    model = DNAModel(
        seq_len=config.model.seq_len,
        num_classes=config.model.num_classes,
        conv_channels=config.model.conv_channels,
        conv_kernel=config.model.conv_kernel,
        lstm_hidden=config.model.lstm_hidden,
        dropout=config.model.dropout,
        scale_output=2.0
    ).to(device)

    # Optimizer, Loss and Scheduler
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = optim.Adam(
        model.parameters(), 
        lr=config.training.learning_rate, 
        weight_decay=config.training.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    early_stopping = EarlyStopping(patience=config.training.patience, verbose=True)

    # AMP Precision Scaler
    use_amp = config.training.use_amp and (device.type == "cuda")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # History metrics
    history = {
        'train_loss': [],
        'val_loss': [],
        'pearson_r': [],
        'spearman_rho': [],
        'mae': [],
        'r2': []
    }

    checkpoint_path = models_dir / "best_model.pth"
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        # 1. Training loop
        model.train()
        train_loss = 0.0
        train_steps = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with AMP autocast
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs, _ = model(batch_x)
                huber = criterion(outputs, batch_y)
                p_loss = pearson_correlation_loss(outputs, batch_y)
                loss = huber + 0.5 * p_loss
                
            # Backward pass and optimizer step with AMP scaling
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            train_steps += 1
            pbar.set_postfix(loss=f"{train_loss / train_steps:.4f}")
            
        epoch_train_loss = train_loss / max(1, train_steps)
        history['train_loss'].append(epoch_train_loss)

        # 2. Validation loop
        model.eval()
        val_loss = 0.0
        val_steps = 0
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs, _ = model(batch_x)
                    huber = criterion(outputs, batch_y)
                    p_loss = pearson_correlation_loss(outputs, batch_y)
                    loss = huber + 0.5 * p_loss
                    
                val_loss += loss.item()
                val_steps += 1
                
                # Store for advanced metric calculations
                all_preds.append(outputs.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())
                
        epoch_val_loss = val_loss / max(1, val_steps)
        history['val_loss'].append(epoch_val_loss)

        # 3. Calculate Advanced Metrics
        val_preds_arr = np.concatenate(all_preds).squeeze()
        val_targets_arr = np.concatenate(all_targets).squeeze()
        
        # Avoid issues with constant prediction / variance
        if np.var(val_preds_arr) == 0 or np.var(val_targets_arr) == 0:
            val_pearson = 0.0
            val_spearman = 0.0
        else:
            val_pearson, _ = pearsonr(val_preds_arr, val_targets_arr)
            val_spearman, _ = spearmanr(val_preds_arr, val_targets_arr)
            
        val_mae = mean_absolute_error(val_targets_arr, val_preds_arr)
        val_r2 = r2_score(val_targets_arr, val_preds_arr)
        
        history['pearson_r'].append(val_pearson)
        history['spearman_rho'].append(val_spearman)
        history['mae'].append(val_mae)
        history['r2'].append(val_r2)

        # Print detailed statistics
        logging.info(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f} | "
            f"Pearson r: {val_pearson:.4f} | "
            f"Spearman rho: {val_spearman:.4f} | "
            f"MAE: {val_mae:.4f} | "
            f"R2: {val_r2:.4f}"
        )

        # Scheduler step based on validation loss
        scheduler.step(epoch_val_loss)

        # Early stopping check
        if config.training.patience > 0:
            early_stopping(epoch_val_loss, model, optimizer, epoch, checkpoint_path)
            if early_stopping.early_stop:
                logging.info("Early stopping triggered. Terminating training...")
                break
        else:
            # If early stopping is disabled, we still save the best checkpoint
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                logging.info(f"Validation loss decreased. Saving best checkpoint to {checkpoint_path}...")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': epoch_val_loss,
                }, checkpoint_path)

    # Save metrics and plots
    logging.info("Training finished. Creating evaluation plots...")
    
    # Plot curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Loss curves
    epochs_range = range(1, len(history['train_loss']) + 1)
    axes[0].plot(epochs_range, history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(epochs_range, history['val_loss'], label='Validation Loss', marker='x')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Correlation curves
    axes[1].plot(epochs_range, history['pearson_r'], label='Pearson r', marker='^', color='green')
    axes[1].plot(epochs_range, history['spearman_rho'], label='Spearman ρ', marker='v', color='purple')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Correlation Coefficient')
    axes[1].set_title('Validation Correlation Metrics')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    loss_curve_path = reports_dir / "loss_curve.png"
    plt.savefig(loss_curve_path)
    plt.close()
    
    logging.info(f"Saved evaluation plot to: {loss_curve_path}")
    logging.info("--- Trainer process COMPLETED successfully! ---")

if __name__ == "__main__":
    main()
