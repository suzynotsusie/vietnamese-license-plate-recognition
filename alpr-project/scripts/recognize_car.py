
# Import torch trước PaddleOCR để tránh lỗi DLL trên Windows
import torch

from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2


def main():

    # ==========================================
    # 1. KIỂM TRA GPU
    # ==========================================
    print("CUDA:", torch.cuda.is_available())

    # ==========================================
    # 2. LOAD MÔ HÌNH YOLOV8
    # ==========================================
    model = YOLO("runs/detect/runs/yolov8s/weights/best.pt")

    # ==========================================
    # 3. KHỞI TẠO PADDLEOCR
    # ==========================================
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    # ==========================================
    # 4. ĐỌC ẢNH Ô TÔ
    # ==========================================
    image_path = "car4.webp"

    image = cv2.imread(image_path)

    if image is None:
        print("Khong tim thay anh:", image_path)
        return

    # Tạo bản sao để vẽ kết quả
    output = image.copy()

    # ==========================================
    # 5. YOLO PHÁT HIỆN BIỂN SỐ
    # ==========================================
    results = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        device=0 if torch.cuda.is_available() else "cpu"
    )

    plate_count = 0

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            # Lấy tọa độ biển số
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Giới hạn tọa độ trong ảnh
            height, width = image.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            # Cắt vùng biển số
            plate_crop = image[y1:y2, x1:x2]

            if plate_crop.size == 0:
                continue

            plate_count += 1

            # ==================================
            # 6. PADDLEOCR ĐỌC KÝ TỰ
            # ==================================
            ocr_results = ocr.predict(plate_crop)

            plate_text = []

            for ocr_result in ocr_results:

                data = ocr_result.json

                # Một số phiên bản trả JSON dưới dạng chuỗi
                if isinstance(data, str):
                    import json
                    data = json.loads(data)

                # Lấy dữ liệu nhận diện
                res_data = data.get("res", data)

                texts = res_data.get("rec_texts", [])

                plate_text.extend(texts)

            # Ghép các vùng chữ
            plate_number = " ".join(plate_text)

            print("--------------------------------")
            print("Bien so thu", plate_count)
            print("Ket qua OCR:", plate_number)

            # ==================================
            # 7. VẼ KẾT QUẢ LÊN ẢNH
            # ==================================
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                plate_number if plate_number else "Khong doc duoc",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # ==========================================
    # 8. HIỂN THỊ KẾT QUẢ
    # ==========================================
    if plate_count == 0:
        print("YOLO khong phat hien duoc bien so!")

    cv2.imshow("Car License Plate Recognition", output)

    cv2.imwrite("result.jpg", output)

    print("--------------------------------")
    print("Da luu anh ket qua: result.jpg")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
