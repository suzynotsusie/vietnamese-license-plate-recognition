
from ultralytics import YOLO
import torch
import time


def main():

    # 1. Kiểm tra GPU
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Không tìm thấy GPU!")
        return

    # 2. Tải mô hình YOLOv8n pretrained
    print("\nLoading YOLOv8n...")
    model = YOLO("yolov8n.pt")

    # 3. Bắt đầu tính thời gian
    start_time = time.time()

    # 4. Huấn luyện mô hình
    print("\nStarting YOLOv8n training...")

    model.train(
        data="dataset/data.yaml",

        epochs=100,
        imgsz=640,
        batch=2,

        device=0,
        workers=2,

        patience=20,

        project="runs",
        name="yolov8n",

        save=True,
        plots=True,

        pretrained=True
    )

    # 5. Tính thời gian huấn luyện
    end_time = time.time()
    total_time = (end_time - start_time) / 3600

    print("\nTraining completed!")
    print("Total training time:", round(total_time, 2), "hours")

    # 6. Hiển thị vị trí lưu mô hình
    print("\nBest model:")
    print("runs/yolov8n/weights/best.pt")

    print("\nLast model:")
    print("runs/yolov8n/weights/last.pt")


if __name__ == "__main__":
    main()
