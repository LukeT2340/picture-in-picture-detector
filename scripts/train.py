import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
import argparse
from tqdm import tqdm
import wandb
import json
from datetime import datetime

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.ad_banner_detector import create_model
from utils.dataset import AdBannerDataset
from utils.losses import CombinedLoss
from utils.metrics import compute_metrics


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
        
        # Create model
        self.model = create_model(pretrained=config['pretrained']).to(self.device)
        
        # Create datasets
        self.train_dataset = AdBannerDataset(
            data_dir=config['data']['train_data_dir'],
            image_size=config['data']['image_size'],
            augment=True
        )
        
        self.val_dataset = AdBannerDataset(
            data_dir=config['data']['val_data_dir'],
            image_size=config['data']['image_size'],
            augment=False
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=config['data']['num_workers'],
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=config['data']['num_workers']
        )
        
        # Create loss function
        self.criterion = CombinedLoss(
            detection_weight=config['loss']['detection_weight'],
            bbox_weight=config['loss']['bbox_weight']
        )
        
        # Create optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Create learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['epochs'],
            eta_min=config['training']['learning_rate'] * 0.01
        )
        
        # Training state
        self.epoch = 0
        self.best_val_score = 0.0
        self.train_losses = []
        self.val_losses = []
        
        # Create checkpoint directory
        self.checkpoint_dir = config['paths']['checkpoint_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Initialize wandb if specified
        if config.get('logging', {}).get('use_wandb', False):
            wandb.init(
                project=config['project_name'],
                config=config,
                name=f"ad_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f'Training Epoch {self.epoch + 1}')
        
        for batch_idx, batch in enumerate(pbar):
            template_images = batch['template_image'].to(self.device)
            frame_images = batch['frame_image'].to(self.device)
            labels = batch['label'].to(self.device)
            bboxes = batch['bbox'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            pred_scores, pred_bboxes = self.model(template_images, frame_images)
            
            # Compute loss
            loss = self.criterion(pred_scores, pred_bboxes, labels, bboxes)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{avg_loss:.4f}'})
            
            # Log to wandb
            if self.config.get('logging', {}).get('use_wandb', False):
                wandb.log({
                    'train_loss_step': loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        avg_train_loss = total_loss / num_batches
        self.train_losses.append(avg_train_loss)
        
        return avg_train_loss
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        all_pred_scores = []
        all_pred_bboxes = []
        all_labels = []
        all_gt_bboxes = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            
            for batch in pbar:
                template_images = batch['template_image'].to(self.device)
                frame_images = batch['frame_image'].to(self.device)
                labels = batch['label'].to(self.device)
                bboxes = batch['bbox'].to(self.device)
                
                # Forward pass
                pred_scores, pred_bboxes = self.model(template_images, frame_images)
                
                # Compute loss
                loss = self.criterion(pred_scores, pred_bboxes, labels, bboxes)
                total_loss += loss.item()
                
                # Collect predictions for metrics
                all_pred_scores.extend(torch.sigmoid(pred_scores).cpu().numpy())
                all_pred_bboxes.extend(pred_bboxes.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_gt_bboxes.extend(bboxes.cpu().numpy())
        
        avg_val_loss = total_loss / len(self.val_loader)
        self.val_losses.append(avg_val_loss)
        
        # Compute metrics
        metrics = compute_metrics(
            np.array(all_pred_scores),
            np.array(all_pred_bboxes),
            np.array(all_labels),
            np.array(all_gt_bboxes)
        )
        
        return avg_val_loss, metrics
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_score': self.best_val_score,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, 'latest.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation score: {self.best_val_score:.4f}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_score = checkpoint['best_val_score']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"Checkpoint loaded from epoch {self.epoch}")
    
    def train(self):
        """Main training loop"""
        print(f"Starting training for {self.config['training']['epochs']} epochs")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Validation samples: {len(self.val_dataset)}")
        
        for epoch in range(self.config['training']['epochs']):
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, metrics = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Check if this is the best model
            val_score = metrics['f1_score']  # Use F1 score as main metric
            is_best = val_score > self.best_val_score
            if is_best:
                self.best_val_score = val_score
            
            # Save checkpoint
            if (epoch + 1) % self.config['training']['save_freq'] == 0 or is_best:
                self.save_checkpoint(is_best=is_best)
            
            # Log metrics
            print(f"Epoch {epoch + 1}/{self.config['training']['epochs']}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {metrics['accuracy']:.4f}")
            print(f"Val Precision: {metrics['precision']:.4f}")
            print(f"Val Recall: {metrics['recall']:.4f}")
            print(f"Val F1: {metrics['f1_score']:.4f}")
            print(f"Val mIoU: {metrics['mean_iou']:.4f}")
            print("-" * 50)
            
            # Log to wandb
            if self.config.get('logging', {}).get('use_wandb', False):
                wandb.log({
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_accuracy': metrics['accuracy'],
                    'val_precision': metrics['precision'],
                    'val_recall': metrics['recall'],
                    'val_f1': metrics['f1_score'],
                    'val_mean_iou': metrics['mean_iou']
                })
        
        print("Training completed!")
        print(f"Best validation F1 score: {self.best_val_score:.4f}")


def load_config(config_path):
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Train Ad Banner Detector')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()