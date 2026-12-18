import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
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
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_train_transforms(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_weak_transforms(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_strong_transforms(img_size=224):

    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomRotation(15),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

class AugmentationPipeline:
    def __init__(self, img_size=224):
        self.img_size = img_size
        self.basic_transform = get_basic_transforms(img_size)
        self.weak_transform = get_weak_transforms(img_size)
        self.strong_transform = get_strong_transforms(img_size)
    
    def __call__(self, x):
        return self.weak_transform(x), self.weak_transform(x), self.strong_transform(x)



def get_datasets(root_dir, train_dir='train', dev_dir='dev', test_dir='test', 
                img_size=224, labeled_ratio=0.1, labeled_count=None, seed=42):
    """
    获取数据集（按每个类别平均分配有标签数据）
    root_dir: 数据集根目录
    labeled_ratio: 有标签数据的比例（当labeled_count为None时使用）
    labeled_count: 有标签数据的总数量（优先于labeled_ratio，按类别平均分配）
    """
    aug_pipeline = AugmentationPipeline(img_size)
    
    train_full_dir = os.path.join(root_dir, train_dir)
    train_dataset = CustomImageDataset(
        train_full_dir, 
        transform=aug_pipeline.weak_transform,
        is_labeled=True,
        confidence_test=False
    )
    

    all_labels = train_dataset.targets  
    num_samples = len(train_dataset)
    num_classes = len(set(all_labels)) 

    
    class_to_indices = {}
    for idx, label in enumerate(all_labels):
        if label not in class_to_indices:
            class_to_indices[label] = []
        class_to_indices[label].append(idx)

    if labeled_count is not None:
        total_labeled = min(labeled_count, num_samples)  
        
    else:
        total_labeled = int(num_samples * labeled_ratio)  
        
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
        
        random.shuffle(cls_indices)
        labeled_indices.extend(cls_indices[:cls_labeled_num])
        
    all_indices = list(range(num_samples))
    random.shuffle(all_indices) 
    
    labeled_dataset = Subset(train_dataset, labeled_indices)
    
    unlabeled_dataset = CustomImageDataset(
        train_full_dir,
        transform=aug_pipeline, 
        is_labeled=False,
        confidence_test=False
    )
    unlabeled_dataset = Subset(unlabeled_dataset, all_indices)
    
    dev_full_dir = os.path.join(root_dir, dev_dir)
    dev_dataset = CustomImageDataset(
        dev_full_dir,
        transform=aug_pipeline.basic_transform,
        is_labeled=True,
        confidence_test=False
    )
    
    test_full_dir = os.path.join(root_dir, test_dir)
    test_dataset = CustomImageDataset(
        test_full_dir,
        transform=TestConfidencePipeline(),
        is_labeled=True,
        confidence_test=True
    )
    
    return {
        'labeled': labeled_dataset,
        'unlabeled': unlabeled_dataset,
        'dev': dev_dataset,
        'test': test_dataset
    }



def get_data_loaders(datasets, batch_size=50, num_workers=8, seed=42):

    persistent_workers = num_workers > 0
    
    g = torch.Generator()
    g.manual_seed(seed)
    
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
    
    dev_loader = DataLoader(
        datasets['dev'],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers
    )
    
    test_loader = DataLoader(
        datasets['test'],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_confidence,
        persistent_workers=persistent_workers
    )
    
    return {
        'labeled': labeled_loader,
        'unlabeled': unlabeled_loader,
        'dev': dev_loader,
        'test': test_loader
    }