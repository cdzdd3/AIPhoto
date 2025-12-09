import os
import shutil
import tempfile
import torch
from PIL import Image
import pytest
from data.dataset import FoodDataset, train_transform, val_transform

def create_dummy_dataset(root_dir):
    """
    创建一个临时的测试数据集结构，包含两个类别和各自一张图片。
    """
    class_names = ['apple_pie', 'baklava']
    for cls in class_names:
        cls_path = os.path.join(root_dir, cls)
        os.makedirs(cls_path, exist_ok=True)
        img = Image.new('RGB', (100, 100), color=(255, 0, 0))
        img.save(os.path.join(cls_path, 'test.jpg'))

@pytest.fixture(scope="module")
def temp_dataset_dir():
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    foods_dir = os.path.join(temp_dir, 'foods')
    create_dummy_dataset(foods_dir)
    yield foods_dir
    # 测试结束后清理
    shutil.rmtree(temp_dir)

def test_food_dataset_basic(temp_dataset_dir):
    dataset = FoodDataset(root_dir=temp_dataset_dir, transform=val_transform)
    # 检查类别映射
    assert set(dataset.class_to_idx.keys()) == {'apple_pie', 'baklava'}
    # 检查样本数
    assert len(dataset) == 2
    # 检查getitem返回类型
    img, label = dataset[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape[1:] == (224, 224)
    assert isinstance(label, int)

def test_food_dataset_train_transform(temp_dataset_dir):
    dataset = FoodDataset(root_dir=temp_dataset_dir, transform=train_transform)
    img, label = dataset[0]
    # 检查数据增强后类型
    assert isinstance(img, torch.Tensor)
    assert img.shape[1:] == (224, 224)
    assert isinstance(label, int)

def test_food_dataset_len(temp_dataset_dir):
    dataset = FoodDataset(root_dir=temp_dataset_dir, transform=None)
    assert len(dataset) == 2
