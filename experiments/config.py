"""Конфигурационные дата-классы для обучения модели."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import torch


@dataclass
class DataConfig:
    """Конфигурация параметров данных."""
    train_dir: str = "../data/train"
    test_dir: str = "../data/test"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 16  # Размер пакета, оптимизированный для стабильности градиентов
    num_workers: int = 4
    train_split: float = 0.8
    val_split: float = 0.2
    normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])  # ImageNet mean
    normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])  # ImageNet std


@dataclass
class ModelConfig:
    """Конфигурация параметров модели."""
    model_name: str = "resnet18"  # Архитектура из библиотеки timm
    pretrained: bool = True  # Использование предобученных весов ImageNet
    num_classes: int = 3  # Количество классов: лисы, панды, пингвины
    freeze_layers: bool = True  # Заморозка слоев на начальных эпохах
    unfreeze_after_epoch: Optional[int] = 3  # Эпоха размораживания параметров
    dropout_rate: float = 0.2  # Коэффициент dropout для регуляризации
    lr_reduce_factor_on_unfreeze: float = 5.0  # Коэффициент уменьшения LR при размораживании


@dataclass
class TrainingConfig:
    """Конфигурация параметров обучения."""
    num_epochs: int = 10  # Количество эпох обучения
    learning_rate: float = 3e-3  # Начальная скорость обучения
    weight_decay: float = 1e-4  # Коэффициент L2 регуляризации
    optimizer: str = "adamw"  # Тип оптимизатора: adam, adamw, sgd
    scheduler: str = "step"  # Тип планировщика: step, cosine, plateau
    warmup_epochs: int = 2  # Количество эпох для warmup фазы
    scheduler_patience: int = 3  # Patience для ReduceLROnPlateau
    scheduler_factor: float = 0.5  # Коэффициент уменьшения LR
    early_stopping_patience: int = 6  # Количество эпох без улучшения для ранней остановки
    gradient_clip_val: Optional[float] = 1.0  # Максимальная норма градиента
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 2024  # Seed для воспроизводимости
    save_best_only: bool = True  # Сохранять только лучшую модель
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"


@dataclass
class AugmentationConfig:
    """Конфигурация параметров аугментации данных."""
    use_augmentation: bool = True
    random_rotation: int = 10  # Максимальный угол случайного поворота (градусы)
    random_horizontal_flip: float = 0.5  # Вероятность горизонтального отражения
    random_vertical_flip: float = 0.0  # Вероятность вертикального отражения (отключено)
    color_jitter_brightness: float = 0.2  # Коэффициент вариации яркости
    color_jitter_contrast: float = 0.2  # Коэффициент вариации контраста
    color_jitter_saturation: float = 0.2  # Коэффициент вариации насыщенности
    color_jitter_hue: float = 0.1  # Коэффициент вариации оттенка
    random_resized_crop_scale: Tuple[float, float] = (0.8, 1.0)  # Диапазон масштаба для обрезки
    random_erasing_prob: float = 0.0  # Вероятность random erasing (отключено)
    gaussian_blur_prob: float = 0.0  # Вероятность gaussian blur (отключено)


@dataclass
class ExperimentConfig:
    """Объединенная конфигурация эксперимента."""
    experiment_name: str = "классификация_животных"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    
    def to_dict(self):
        """
        Преобразование конфигурации в словарь для сериализации.
        
        Returns:
            dict: Словарь с параметрами эксперимента
        """
        return {
            'experiment_name': self.experiment_name,
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'augmentation': self.augmentation.__dict__
        }
