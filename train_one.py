# train_one.py ------------------------------------------------------
"""
使用固定种子训练单个YOLO-OBBPose实验。
示例：
    python train_one.py --cfg yolo11-obbpose.yaml --seed 0 --name baseline_s0
"""

import argparse, random, numpy as np, torch, os, warnings
warnings.filterwarnings("ignore")  # 忽略警告信息

# -------------- 命令行参数 --------------
parser = argparse.ArgumentParser()
parser.add_argument("--cfg",   type=str,  required=True, help="模型配置文件")
parser.add_argument("--seed",  type=int,  required=True)
parser.add_argument("--name",  type=str,  required=True)
args = parser.parse_args()

# -------------- 确定性随机数生成 --------------
SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True  # 确定性卷积
torch.backends.cudnn.benchmark     = False  # 关闭自动调优
os.environ["PYTHONHASHSEED"] = str(SEED)   # 固定Python哈希种子

# -------------- 种子设置后再导入库 --------------
from ultralytics import YOLO
from ultralytics.models.yolo.obbpose import OBBPoseTrainer
from ultralytics.models.yolo.obbpose.DataStrength import AquacultureAugmentation


# -------------- 构建并训练模型 --------------
model = YOLO(f"ultralytics/cfg/models/ObbPoseCompare/{args.cfg}", task="pose")

model.train(
    data        = "zhuanli/trainDataset/dataset.yaml",
    trainer     = OBBPoseTrainer,
    imgsz       = 640,
    epochs      = 300,
    batch       = 16,
    workers     = 8,     # <- 确定性数据加载
    amp         = False, # <- 禁用AMP以保证确定性
    optimizer   = "SGD",
    lr0         = 0.01,
    lrf         = 0.01,
    translate   = 0.1,   scale = 0.5,  # 平移和缩放增强参数
    flipud      = 0.5,   fliplr = 0.5,  # 上下和左右翻转概率
    mosaic      = 0.0,   mixup  = 0.0,  copy_paste = 0.0,  # 禁用可能引入随机性的增强
    close_mosaic= 10,
    project     = "runs/NewDataResult",  # 实验主目录
    name        = args.name,  # 本次运行的文件夹名称
    seed        = SEED,
    deterministic = True,  # 启用Ultralytics的确定性模式
    patience    = 50,  # 早停耐心值
)