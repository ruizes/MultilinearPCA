import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from typing import Optional, List, Tuple, Dict, Any, Union, Callable
from dataclasses import dataclass, field
import time
import os
from pathlib import Path
import json
from datetime import datetime


@dataclass
class TrainingConfig:
    """训练配置"""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_val: Optional[float] = 1.0
    
    use_umap_loss: bool = True
    umap_loss_weight: float = 0.1
    
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4
    
    scheduler_type: str = 'reduce_on_plateau'  # 'reduce_on_plateau', 'step', 'none'
    scheduler_factor: float = 0.5
    scheduler_patience: int = 10
    scheduler_step_size: int = 30
    scheduler_gamma: float = 0.1
    
    log_interval: int = 10
    eval_interval: int = 1
    
    save_best_only: bool = True
    save_dir: str = './checkpoints'
    experiment_name: str = 'resnet_umap'
    
    device: Optional[str] = None


class AverageMeter:
    """指标平均值计算器"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class ModelCheckpoint:
    """模型检查点保存"""
    
    def __init__(
        self,
        save_dir: str,
        experiment_name: str,
        save_best_only: bool = True,
        monitor: str = 'val_loss',
        mode: str = 'min'
    ):
        self.save_dir = Path(save_dir)
        self.experiment_name = experiment_name
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode
        
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        if mode == 'min':
            self.best_value = float('inf')
            self.is_better = lambda x, best: x < best
        else:
            self.best_value = float('-inf')
            self.is_better = lambda x, best: x > best
        
        self.best_epoch = -1
        
    def save(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        scheduler=None
    ) -> bool:
        """
        保存模型检查点
        
        参数:
            model: 模型
            optimizer: 优化器
            epoch: 当前epoch
            metrics: 指标字典
            scheduler: 学习率调度器
        
        返回:
            是否保存了最佳模型
        """
        current_value = metrics.get(self.monitor, 0.0)
        is_best = False
        
        if self.is_better(current_value, self.best_value):
            self.best_value = current_value
            self.best_epoch = epoch
            is_best = True
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'best_value': self.best_value,
            'best_epoch': self.best_epoch,
        }
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        if is_best or not self.save_best_only:
            filename = f"{self.experiment_name}_best.pt" if is_best else f"{self.experiment_name}_epoch_{epoch}.pt"
            filepath = self.save_dir / filename
            
            torch.save(checkpoint, filepath)
            
            if is_best:
                metrics_file = self.save_dir / f"{self.experiment_name}_metrics.json"
                with open(metrics_file, 'w') as f:
                    json.dump({
                        'best_epoch': self.best_epoch,
                        'best_value': float(self.best_value),
                        'monitor': self.monitor,
                        'timestamp': datetime.now().isoformat()
                    }, f, indent=2)
        
        return is_best
    
    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        scheduler=None
    ) -> Tuple[int, Dict[str, float]]:
        """
        加载最佳模型
        
        参数:
            model: 模型
            optimizer: 优化器
            scheduler: 学习率调度器
        
        返回:
            (epoch, metrics)
        """
        filepath = self.save_dir / f"{self.experiment_name}_best.pt"
        
        if not filepath.exists():
            raise FileNotFoundError(f"找不到最佳模型文件: {filepath}")
        
        checkpoint = torch.load(filepath, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return checkpoint['epoch'], checkpoint['metrics']


class EarlyStopping:
    """早停机制"""
    
    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 1e-4,
        monitor: str = 'val_loss',
        mode: str = 'min'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        
        if mode == 'min':
            self.best_value = float('inf')
            self.is_better = lambda x, best: x < best - min_delta
        else:
            self.best_value = float('-inf')
            self.is_better = lambda x, best: x > best + min_delta
        
        self.counter = 0
        self.should_stop = False
        
    def __call__(self, metrics: Dict[str, float]) -> bool:
        """
        检查是否应该早停
        
        参数:
            metrics: 指标字典
        
        返回:
            是否应该停止训练
        """
        current_value = metrics.get(self.monitor, 0.0)
        
        if self.is_better(current_value, self.best_value):
            self.best_value = current_value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


def train_resnet_umap(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    config: Optional[TrainingConfig] = None,
    optimizer: Optional[optim.Optimizer] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
    callbacks: Optional[List[Callable]] = None,
) -> Dict[str, List[float]]:
    """
    训练ResNet-UMAP模型
    
    参数:
        model: 模型（ResNetUMAPReducer, ResNetUMAPClassifier等）
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        config: 训练配置
        optimizer: 优化器（如果为None则自动创建）
        criterion: 损失函数（如果为None则使用模型内置的）
        device: 计算设备
        callbacks: 回调函数列表
    
    返回:
        训练历史字典
    """
    config = config or TrainingConfig()
    
    if device is None:
        if config.device:
            device = torch.device(config.device)
        else:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"使用设备: {device}")
    model = model.to(device)
    
    if optimizer is None:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    
    if config.scheduler_type == 'reduce_on_plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.scheduler_factor,
            patience=config.scheduler_patience
        )
    elif config.scheduler_type == 'step':
        scheduler = StepLR(
            optimizer,
            step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma
        )
    else:
        scheduler = None
    
    checkpoint = ModelCheckpoint(
        save_dir=config.save_dir,
        experiment_name=config.experiment_name,
        save_best_only=config.save_best_only,
        monitor='val_loss' if val_loader else 'train_loss',
        mode='min'
    )
    
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
        monitor='val_loss' if val_loader else 'train_loss',
        mode='min'
    )
    
    history = {
        'train_loss': [],
        'train_class_loss': [],
        'train_umap_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_class_loss': [],
        'val_umap_loss': [],
        'val_acc': [],
        'learning_rate': [],
    }
    
    print(f"开始训练，共 {config.epochs} 个epoch")
    print("=" * 60)
    
    for epoch in range(config.epochs):
        epoch_start_time = time.time()
        
        model.train()
        train_loss_meter = AverageMeter()
        train_class_loss_meter = AverageMeter()
        train_umap_loss_meter = AverageMeter()
        train_acc_meter = AverageMeter()
        
        for batch_idx, batch in enumerate(train_loader):
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
                x = x.to(device)
                y = y.to(device)
            else:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x = x.to(device)
                y = None
            
            optimizer.zero_grad()
            
            if hasattr(model, 'compute_loss') and y is not None:
                total_loss, loss_dict = model.compute_loss(
                    x, y, use_umap_loss=config.use_umap_loss
                )
                
                class_loss = loss_dict.get('classification', 0.0)
                umap_loss = loss_dict.get('umap', 0.0)
                
                train_class_loss_meter.update(class_loss, x.size(0))
                train_umap_loss_meter.update(umap_loss, x.size(0))
                
            elif hasattr(model, 'compute_loss'):
                features = model.get_encoder_features(x)
                embedding, umap_loss = model.compute_loss(x)
                total_loss = umap_loss * config.umap_loss_weight
                
                train_umap_loss_meter.update(umap_loss.item(), x.size(0))
                
            else:
                logits = model(x)
                if criterion is not None and y is not None:
                    total_loss = criterion(logits, y)
                else:
                    raise ValueError("模型没有compute_loss方法，需要提供criterion和标签")
            
            total_loss.backward()
            
            if config.gradient_clip_val is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.gradient_clip_val
                )
            
            optimizer.step()
            
            train_loss_meter.update(total_loss.item(), x.size(0))
            
            if y is not None and hasattr(model, 'predict'):
                with torch.no_grad():
                    preds = model.predict(x)
                    acc = (preds == y).float().mean().item()
                    train_acc_meter.update(acc, x.size(0))
            
            if batch_idx % config.log_interval == 0:
                print(f"Epoch [{epoch+1}/{config.epochs}] "
                      f"Batch [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {total_loss.item():.4f}")
        
        train_epoch_loss = train_loss_meter.avg
        train_epoch_class_loss = train_class_loss_meter.avg
        train_epoch_umap_loss = train_umap_loss_meter.avg
        train_epoch_acc = train_acc_meter.avg
        
        history['train_loss'].append(train_epoch_loss)
        history['train_class_loss'].append(train_epoch_class_loss)
        history['train_umap_loss'].append(train_epoch_umap_loss)
        history['train_acc'].append(train_epoch_acc)
        
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rate'].append(current_lr)
        
        val_epoch_loss = float('inf')
        val_epoch_acc = 0.0
        val_epoch_class_loss = 0.0
        val_epoch_umap_loss = 0.0
        
        if val_loader is not None and (epoch + 1) % config.eval_interval == 0:
            model.eval()
            val_loss_meter = AverageMeter()
            val_class_loss_meter = AverageMeter()
            val_umap_loss_meter = AverageMeter()
            val_acc_meter = AverageMeter()
            
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, (list, tuple)) and len(batch) == 2:
                        x, y = batch
                        x = x.to(device)
                        y = y.to(device)
                    else:
                        x = batch[0] if isinstance(batch, (list, tuple)) else batch
                        x = x.to(device)
                        y = None
                    
                    if hasattr(model, 'compute_loss') and y is not None:
                        total_loss, loss_dict = model.compute_loss(
                            x, y, use_umap_loss=config.use_umap_loss
                        )
                        val_loss_meter.update(total_loss.item(), x.size(0))
                        val_class_loss_meter.update(
                            loss_dict.get('classification', 0.0), x.size(0)
                        )
                        val_umap_loss_meter.update(
                            loss_dict.get('umap', 0.0), x.size(0)
                        )
                    else:
                        logits = model(x)
                        if criterion is not None and y is not None:
                            loss = criterion(logits, y)
                            val_loss_meter.update(loss.item(), x.size(0))
                    
                    if y is not None and hasattr(model, 'predict'):
                        preds = model.predict(x)
                        acc = (preds == y).float().mean().item()
                        val_acc_meter.update(acc, x.size(0))
            
            val_epoch_loss = val_loss_meter.avg
            val_epoch_class_loss = val_class_loss_meter.avg
            val_epoch_umap_loss = val_umap_loss_meter.avg
            val_epoch_acc = val_acc_meter.avg
        
        history['val_loss'].append(val_epoch_loss)
        history['val_class_loss'].append(val_epoch_class_loss)
        history['val_umap_loss'].append(val_epoch_umap_loss)
        history['val_acc'].append(val_epoch_acc)
        
        epoch_time = time.time() - epoch_start_time
        
        print("-" * 60)
        print(f"Epoch [{epoch+1}/{config.epochs}] - Time: {epoch_time:.2f}s")
        print(f"  Train Loss: {train_epoch_loss:.4f} "
              f"(Class: {train_epoch_class_loss:.4f}, UMAP: {train_epoch_umap_loss:.4f})")
        if train_epoch_acc > 0:
            print(f"  Train Acc:  {train_epoch_acc:.2%}")
        
        if val_loader is not None:
            print(f"  Val Loss:   {val_epoch_loss:.4f} "
                  f"(Class: {val_epoch_class_loss:.4f}, UMAP: {val_epoch_umap_loss:.4f})")
            if val_epoch_acc > 0:
                print(f"  Val Acc:    {val_epoch_acc:.2%}")
        
        print(f"  Learning Rate: {current_lr:.2e}")
        
        metrics = {
            'train_loss': train_epoch_loss,
            'train_class_loss': train_epoch_class_loss,
            'train_umap_loss': train_epoch_umap_loss,
            'train_acc': train_epoch_acc,
            'val_loss': val_epoch_loss,
            'val_class_loss': val_epoch_class_loss,
            'val_umap_loss': val_epoch_umap_loss,
            'val_acc': val_epoch_acc,
        }
        
        is_best = checkpoint.save(
            model, optimizer, epoch, metrics, scheduler
        )
        if is_best:
            print(f"  保存了最佳模型 (Best {checkpoint.monitor}: {checkpoint.best_value:.4f})")
        
        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_epoch_loss if val_loader else train_epoch_loss)
            else:
                scheduler.step()
        
        if early_stopping(metrics):
            print(f"\n早停触发！在 epoch {epoch+1} 停止训练")
            print(f"最佳 epoch: {checkpoint.best_epoch + 1}, "
                  f"最佳 {checkpoint.monitor}: {checkpoint.best_value:.4f}")
            break
        
        if callbacks:
            for callback in callbacks:
                callback(epoch, metrics, model, optimizer)
        
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳 epoch: {checkpoint.best_epoch + 1}")
    print(f"最佳 {checkpoint.monitor}: {checkpoint.best_value:.4f}")
    print("=" * 60)
    
    return history


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
    return_embeddings: bool = False,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """
    评估模型
    
    参数:
        model: 模型
        test_loader: 测试数据加载器
        device: 计算设备
        return_embeddings: 是否返回UMAP嵌入
        return_predictions: 是否返回预测结果
    
    返回:
        评估结果字典
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    model.eval()
    
    all_labels = []
    all_predictions = []
    all_embeddings = []
    all_losses = []
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
                x = x.to(device)
                y = y.to(device)
            else:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x = x.to(device)
                y = None
            
            if hasattr(model, 'get_embedding') and return_embeddings:
                embedding = model.get_embedding(x)
                all_embeddings.append(embedding.cpu().numpy())
            
            if y is not None:
                if hasattr(model, 'forward'):
                    if hasattr(model, 'compute_loss'):
                        logits = model(x)
                    else:
                        logits = model(x)
                    
                    loss = criterion(logits, y)
                    all_losses.append(loss.item())
                    
                    if hasattr(model, 'predict'):
                        preds = model.predict(x)
                    else:
                        preds = torch.argmax(logits, dim=1)
                    
                    all_labels.append(y.cpu().numpy())
                    all_predictions.append(preds.cpu().numpy())
    
    results = {}
    
    if all_losses:
        results['loss'] = np.mean(all_losses)
    
    if all_labels and all_predictions:
        labels = np.concatenate(all_labels)
        predictions = np.concatenate(all_predictions)
        
        accuracy = (predictions == labels).mean()
        results['accuracy'] = accuracy
        
        from sklearn.metrics import classification_report, confusion_matrix
        results['classification_report'] = classification_report(labels, predictions, output_dict=True)
        results['confusion_matrix'] = confusion_matrix(labels, predictions)
    
    if return_embeddings and all_embeddings:
        results['embeddings'] = np.concatenate(all_embeddings)
    
    if return_predictions and all_predictions:
        results['predictions'] = np.concatenate(all_predictions)
        results['labels'] = np.concatenate(all_labels)
    
    return results


def extract_embeddings(
    model: nn.Module,
    dataloader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    提取UMAP嵌入
    
    参数:
        model: 模型
        dataloader: 数据加载器
        device: 计算设备
    
    返回:
        (embeddings, labels): 嵌入和标签（如果有）
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    model.eval()
    
    all_embeddings = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                x, y = batch
                x = x.to(device)
                all_labels.append(y.cpu().numpy())
            else:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                x = x.to(device)
            
            if hasattr(model, 'get_embedding'):
                embedding = model.get_embedding(x)
            else:
                embedding = model(x)
            
            all_embeddings.append(embedding.cpu().numpy())
    
    embeddings = np.concatenate(all_embeddings)
    labels = np.concatenate(all_labels) if all_labels else None
    
    return embeddings, labels
