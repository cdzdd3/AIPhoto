import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class FoodDataset(Dataset):
    """
    自定义数据集类，用于加载 data/raw/foods 文件夹下的图片。
    每个子文件夹名作为类别名。
    """
    def __init__(self, root_dir, transform=None):
        """
        :param root_dir: 数据集根目录（如 data/raw/foods 文件夹路径）
        :param transform: 预处理/增强操作
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []  # 存储(图片路径, 标签)元组
        self.class_to_idx = {}  # 类别名到数字的映射
        self._prepare_dataset()

    def _prepare_dataset(self):
        """
        遍历根目录下所有类别文件夹，收集图片路径和标签。
        """
        classes = [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        classes.sort()  # 保证类别顺序一致
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        for cls_name in classes:
            cls_folder = os.path.join(self.root_dir, cls_name)
            for fname in os.listdir(cls_folder):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    path = os.path.join(cls_folder, fname)
                    self.samples.append((path, self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回一张图片和对应的标签。
        """
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')  # 保证三通道
        if self.transform:
            image = self.transform(image)
        return image, label

# 预处理和数据增强操作
# 训练时可以用更丰富的数据增强，验证/测试时只做基础预处理
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 缩放到224x224
    transforms.RandomHorizontalFlip(),  # 随机水平翻转
    transforms.ToTensor(),  # 转为Tensor，自动归一化到[0,1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 标准化
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 使用方法示例（放在主训练脚本里）：
# from data.dataset import FoodDataset, train_transform
# dataset = FoodDataset(root_dir='data/raw/foods', transform=train_transform)
# dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
# for images, labels in dataloader:
#     ... # 训练代码
