
from ultralytics import YOLO

model = YOLO('ultralytics/cfg/models/12/yolo12n.yaml')
model.train(data='data.yaml', epochs=400, imgsz=640, batch=16, device="0", name='yolo12n')  # 开始训练