可乐汽水瓶识别图像数据集nc=3 标签names: ['coca-cola', 'fanta', 'sprite
']名称：【“可乐”"芬达"，“雪碧”】共2249张，（train;1547张，val：486张 test：216张![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8837892185ad40be868be7ddd9d61671.png)
标注文件为YOLO适用的txt格式。可以直接用于模型训练。
使用YOLOv8训练汽水瓶识别图像数据集的详细步骤和代码。我们将使用PyTorch和YOLOv8的官方实现来进行训练。

项目结构
![深色版本](https://i-blog.csdnimg.cn/direct/309c4a1e83b747ab8ed5ef63550de27f.png)

SodaBottleDetection/
├── data/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
├── models/
│   └── yolov8/
├── utils/
│   ├── data_loader.py
│   ├── metrics.py
│   └── plot.py
├── main.py
├── train.py
├── infer.py
├── split_dataset.py
└── README.md
1. 数据集准备
数据集格式
假设你的数据集已经标注好，并且格式为YOLO格式。每个图像对应一个.txt文件，包含目标框的坐标和类别标签。

数据集目录结构
![深色版本](https://i-blog.csdnimg.cn/direct/85998bf8e9e34010839a99eb0811b68b.png)

data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
2. 安装YOLOv8
首先，克隆YOLOv8仓库并安装必要的依赖项：

bash
深色版本
cd models/
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
pip install -r requirements.txt
3. 数据配置文件
创建一个数据配置文件data/soda_bottle.yaml，指定数据集路径和类别信息：

yaml
![深色版本](https://i-blog.csdnimg.cn/direct/1b6e17de29ae473d81785767ea751ff3.png)

train: ../data/images/train/
val: ../data/images/val/
test: ../data/images/test/

nc: 3  # 类别数量
names: 
  - coca-cola
  - fanta
  - sprite
4. 划分数据集
编写一个脚本split_dataset.py来划分数据集（如果需要的话）：

python
深色版本
import os
import random
import shutil

def split_dataset(src_dir, dst_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    # 创建目标目录
    os.makedirs(os.path.join(dst_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'images', 'test'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'labels', 'val'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'labels', 'test'), exist_ok=True)

    # 获取所有图像文件
    image_files = [f for f in os.listdir(src_dir) if f.endswith('.jpg') or f.endswith('.png')]
    random.shuffle(image_files)

    total_images = len(image_files)
    train_split = int(total_images * train_ratio)
    val_split = int(total_images * (train_ratio + val_ratio))

    train_images = image_files[:train_split]
    val_images = image_files[train_split:val_split]
    test_images = image_files[val_split:]

    # 复制图像和标签文件
    for split_name, split_images in zip(['train', 'val', 'test'], [train_images, val_images, test_images]):
        for image_file in split_images:
            label_file = os.path.splitext(image_file)[0] + '.txt'
            shutil.copy(os.path.join(src_dir, image_file), os.path.join(dst_dir, 'images', split_name, image_file))
            shutil.copy(os.path.join(src_dir, label_file), os.path.join(dst_dir, 'labels', split_name, label_file))

if __name__ == '__main__':
    src_dir = 'path/to/your/source/dataset'
    dst_dir = 'data/'
    split_dataset(src_dir, dst_dir)
运行划分脚本：

bash
深色版本
python split_dataset.py
5. 训练模型
编写一个训练脚本train.py：

python
深色版本
import os
from ultralytics import YOLO

def main():
    # 设置训练参数
    data_yaml = '../data/soda_bottle.yaml'
    model_yaml = 'yolov8n.yaml'  # 选择合适的YOLOv8模型
    epochs = 100
    batch_size = 16
    img_size = 640
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载模型
    model = YOLO(model_yaml)
    
    # 开始训练
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device
    )

if __name__ == '__main__':
    main()
运行训练脚本：

bash
深色版本
python train.py
6. 推理和可视化
编写一个推理脚本infer.py，用于加载训练好的模型并对新图像进行预测：

python
深色版本
import os
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.yolo.utils.general import non_max_suppression, scale_coords
from ultralytics.yolo.utils.plots import Annotator

def load_model(weights_path, device):
    model = YOLO(weights_path)
    model.to(device)
    return model

def infer_image(model, img_path, img_size, device):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.transpose(2, 0, 1)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        pred = model(img)[0]
    
    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)
    
    return pred, img

def draw_boxes(img, pred, names):
    annotator = Annotator(img, line_width=2, example=str(names))
    for i, det in enumerate(pred):
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img.shape[2:]).round()
            for *xyxy, conf, cls in reversed(det):
                c = int(cls)
                label = f'{names[c]} {conf:.2f}'
                annotator.box_label(xyxy, label, color=(0, 255, 0))
    return annotator.result()

if __name__ == '__main__':
    weights_path = 'runs/train/exp/weights/best.pt'
    img_path = '../data/images/test/000001.jpg'
    img_size = 640
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = load_model(weights_path, device)
    pred, img = infer_image(model, img_path, img_size, device)
    
    # 读取原始图像
    original_img = cv2.imread(img_path)
    
    # 绘制预测框
    annotated_img = draw_boxes(original_img, pred, names=['coca-cola', 'fanta', 'sprite'])
    
    # 显示结果
    cv2.imshow('Result', annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
7. 评价指标
编写一个脚本evaluate.py来计算模型的评价指标（如IoU、mAP等）：

python
深色版本
import os
import torch
from ultralytics import YOLO
from ultralytics.yolo.utils.general import check_img_size
from ultralytics.yolo.utils.datasets import create_dataloader

def main():
    data_yaml = '../data/soda_bottle.yaml'
    weights_path = 'runs/train/exp/weights/best.pt'
    img_size = 640
    batch_size = 16
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载数据
    dataloader = create_dataloader('../data/images/val/', img_size, batch_size, 32, single_cls=False, pad=0.5, rect=True)[0]
    
    # 加载模型
    model = YOLO(weights_path)
    model.to(device)
    
    # 验证模型
    results = model.val(
        data=data_yaml,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        dataloader=dataloader
    )

if __name__ == '__main__':
    main()
运行评价脚本：

bash
深色版本
python evaluate.py
8. 运行项目
确保数据集和标签文件已经准备好，并放在相应的目录中。
运行训练脚本：
bash
深色版本
python train.py
运行推理脚本：
bash
深色版本
python infer.py
运行评价脚本：
bash
深色版本
python evaluate.py
9. 代码说明
数据集准备：确保数据集已经标注好，并且格式为YOLOv8所需的格式。如果需要，可以使用split_dataset.py脚本来划分数据集。
训练模型：使用train.py脚本训练模型，指定数据配置文件和训练参数。
推理和可视化：使用infer.py脚本加载训练好的模型并对新图像进行预测，使用evaluate.py脚本计算模型的评价指标。
希望这些代码和说明能帮助你完成基于YOLOv8的汽水瓶识别项目
