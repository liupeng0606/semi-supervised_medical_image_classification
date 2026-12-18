import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data import ConcatDataset
import random
import torch
import torchvision.transforms as transforms
import numpy as np
import random
from PIL import Image




aug_times = 10


def get_aug_pipeline(img_size=224):
    base_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.Resize((img_size, img_size)),
        transforms.RandomCrop((img_size, img_size))
    ])


    augment = transforms.Compose([
        base_transform,
        transforms.RandomApply(
            [transforms.RandomHorizontalFlip(p=1.0)],
            p=0.1
        ),

        transforms.RandomApply(
            [transforms.RandomRotation(degrees=1.5)],
            p=0.1
        ),

        transforms.RandomApply(
            [transforms.RandomAffine(
                degrees=1,
                translate=(0.015, 0.015),
                scale=(0.98, 1.02)
            )],
            p=0.1
        ),
        transforms.RandomApply(
            [transforms.ColorJitter(
                brightness=0.08,
                contrast=0.08,
                saturation=0.05,
                hue=0.01
            )],
            p=0.1
        ),

        transforms.RandomGrayscale(p=0.02),

        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 0.2))],
            p=0.1
        ),

        transforms.RandomApply(
            [transforms.GaussianBlur(
                kernel_size=5,
                sigma=(0.2, 0.5)
            )],
            p=0.1
        ),

        transforms.RandomApply(
            [transforms.RandomAdjustSharpness(
                sharpness_factor=1.15,
                p=1.0
            )],
            p=0.1
        ),

        transforms.RandomApply(
            [transforms.RandomPosterize(
                bits=7,
                p=1.0
            )],
            p=0.1
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    return augment

class TestConfidencePipeline:
    def __init__(self, img_size=224):
        self.tfm = get_aug_pipeline(img_size)
    def __call__(self, pil_img):
        aug_list = []
        for _ in range(aug_times):
            tensor_img = self.tfm(pil_img) 
            aug_list.append(tensor_img)
        return aug_list 


def collate_confidence(batch):
    imgs = []
    labels = []
    for samples in batch:
        for img, lb in samples:
            imgs.append(img)
            labels.append(lb)
    imgs = torch.stack(imgs, dim=0)
    labels = torch.tensor(labels)
    return imgs, labels


class CustomImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, is_labeled=True, confidence_test=False):
        self.root_dir = root_dir
        self.transform = transform
        self.is_labeled = is_labeled
        self.confidence_test = confidence_test

        self.samples = []
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                if os.path.isfile(img_path):
                    if self.is_labeled:
                        self.samples.append((img_path, self.class_to_idx[class_name]))
                    else:
                        self.samples.append(img_path)
        self.targets = []
        if self.is_labeled:
            self.targets = [label for (img_path, label) in self.samples]
        else:
            self.targets = None 

    def __len__(self):
        return len(self.samples) 
    
    def __getitem__(self, idx):
        if self.is_labeled:
            img_path, label = self.samples[idx]
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
                if self.confidence_test:
                    samples = [(i, label) for i in img]
                    return samples
            return img, label
        else:
            img_path = self.samples[idx]
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img


def get_basic_transforms(img_size=224):
    """
    获取基本的数据变换（用于测试集）
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_train_transforms(img_size=224):
    """
    获取训练集的数据变换（用于有标签数据）
    """
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_weak_transforms(img_size=224):
    """
    获取弱增强的数据变换（用于FixMatch等方法）
    """
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_strong_transforms(img_size=224):
    """
    获取强增强的数据变换（用于FixMatch等方法）
    包含随机水平翻转、随机裁剪、颜色抖动、随机灰阶和随机旋转
    """
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class AugmentationPipeline:
    """
    数据增强流水线，用于各种半监督学习方法
    """
    def __init__(self, img_size=224):
        self.img_size = img_size
        self.basic_transform = get_basic_transforms(img_size)
        self.weak_transform = get_weak_transforms(img_size)
        self.strong_transform = get_strong_transforms(img_size)
    
    def __call__(self, x):
        
        return self.weak_transform(x), self.weak_transform(x), self.strong_transform(x)



def get_datasets(root_dir, train_dir='train', dev_dir='dev', test_dir='test', 
                img_size=224, labeled_ratio=0.1, labeled_count=None, unlabeled_ratio=0.1, seed=42):

    # 创建数据增强流水线
    aug_pipeline = AugmentationPipeline(img_size)
    
    # 训练集（先加载完整训练集，获取所有样本的标签）
    train_full_dir = os.path.join(root_dir, train_dir)
    train_dataset = CustomImageDataset(
        train_full_dir, 
        transform=aug_pipeline.weak_transform,
        is_labeled=True
    )


    train_dataset_for_unlabeled = CustomImageDataset(
        train_full_dir, 
        transform=aug_pipeline,
        is_labeled=False
    )

    all_labels = train_dataset.targets  # 所有样本的类别标签
    num_samples = len(train_dataset)    # 训练集总样本数
    num_classes = len(set(all_labels))  # 自动获取类别数

    # 按类别分组样本索引
    class_to_indices = {}
    for idx, label in enumerate(all_labels):
        if label not in class_to_indices:
            class_to_indices[label] = []
        class_to_indices[label].append(idx)

    # -------------------------- 1. 计算并抽取有标签数据 --------------------------
    if labeled_count is not None:
        # 优先使用指定的有标签数量
        total_labeled = min(labeled_count, num_samples)
    else:
        # 核心逻辑：有标签数量 = 1280 * labeled_ratio（边界保护）
        total_labeled = int(1280 * labeled_ratio)
        total_labeled = min(total_labeled, num_samples)  # 不超过总样本数

    # 按类别均分有标签数量（保证类别分布均衡）
    num_per_class = total_labeled // num_classes
    remainder = total_labeled % num_classes


    labeled_indices = []
    random.seed(seed)

    for i, (cls, cls_indices) in enumerate(class_to_indices.items()):
        cls_total = len(cls_indices)
        if i < remainder:
            cls_labeled_num = min(num_per_class + 1, cls_total)
        else:
            cls_labeled_num = min(num_per_class, cls_total)
        
        labeled_indices.extend(cls_indices[:cls_labeled_num])

    # -------------------------- 2. 计算并抽取无标签数据 --------------------------
    # 核心修改：无标签基数 = 训练集总样本数 - 1280（边界保护：最小为0）
    unlabeled_base = max(0, num_samples - 1280)
    # 最终无标签数量 = 无标签基数 * unlabeled_ratio（边界保护）
    total_unlabeled = int(unlabeled_base * unlabeled_ratio)
    
    # 实际可抽取的无标签样本数 = 总样本数 - 有标签样本数（避免与有标签重叠）
    available_unlabeled = max(0, num_samples - len(labeled_indices))
    # 最终无标签数量不超过实际可抽取数量
    total_unlabeled = min(total_unlabeled, available_unlabeled)

    # 先获取所有非有标签的样本索引（保证无重叠）
    all_indices = set(range(num_samples))
    candidate_unlabeled_indices = list(all_indices - set(labeled_indices))


    # 验证集
    dev_full_dir = os.path.join(root_dir, dev_dir)
    dev_dataset = CustomImageDataset(
        dev_full_dir,
        transform=aug_pipeline.basic_transform,
        is_labeled=True
    )
    
    # 测试集
    test_full_dir = os.path.join(root_dir, test_dir)
    test_dataset = CustomImageDataset(
        test_full_dir,
        transform=TestConfidencePipeline(),
        is_labeled=True,
        confidence_test=True
    )

    labeled_dataset = Subset(train_dataset, labeled_indices)
    labeled_dataset_for_unlabeled = Subset(train_dataset_for_unlabeled, labeled_indices)

    unlabeled_dataset = CustomImageDataset(
        train_full_dir,
        transform=aug_pipeline,
        is_labeled=False
    )

    if total_unlabeled != 0:
        # 抽取指定数量的无标签样本
        unlabeled_indices = candidate_unlabeled_indices[-total_unlabeled:]

        unlabeled_dataset = Subset(unlabeled_dataset, unlabeled_indices)

        unlabeled_dataset = ConcatDataset([labeled_dataset_for_unlabeled, unlabeled_dataset])
        
    else:
        unlabeled_dataset = labeled_dataset_for_unlabeled

    
    return {
        'labeled': labeled_dataset,
        'unlabeled': unlabeled_dataset,
        'dev': dev_dataset,
        'test': test_dataset
    }

def get_data_loaders(datasets, batch_size=64, num_workers=8, seed=42):
    """
    获取数据加载器
    添加pin_memory=True以提高GPU传输效率
    只有当num_workers>0时才启用persistent_workers
    """
    # 根据num_workers决定是否启用persistent_workers
    persistent_workers = num_workers > 0
    
    # 创建generator以确保DataLoader的shuffle可复现
    g = torch.Generator()
    g.manual_seed(seed)
    
    # 有标签数据加载器
    labeled_loader = DataLoader(
        datasets['labeled'],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        drop_last=True,
        generator=g
    )
    
    # 无标签数据加载器
    unlabeled_loader = DataLoader(
        datasets['unlabeled'],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        drop_last=True,
        generator=g
    )
    
    # 验证集数据加载器
    dev_loader = DataLoader(
        datasets['dev'],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers
    )
    
    # 测试集数据加载器
    test_loader = DataLoader(
        datasets['test'],
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_confidence,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return {
        'labeled': labeled_loader,
        'unlabeled': unlabeled_loader,
        'dev': dev_loader,
        'test': test_loader
    }