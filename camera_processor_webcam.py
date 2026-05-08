import cv2
from ultralytics import YOLO

class WebcamProcessor:
    def __init__(self):
        # Webcam'i aç (0 = varsayılan kamera)
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("Hata: Kamera açılamadı!")
            return
        
        # YOLO modelini yükle
        self.model = YOLO("yolov8n.pt")
        print("YOLO modeli yüklendi. İnsan tespiti başladı...")
        
    def run(self):
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                print("Kare okunamadı!")
                break
            
            # YOLO ile tespit yap
            results = self.model.predict(source=frame, conf=0.50, verbose=False)
            
            human_detected = False
            
            for r in results:
                for box in r.boxes:
                    # Class 0 = insan (COCO dataset)
                    if int(box.cls[0]) == 0:
                        human_detected = True
                    
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Tespit kutusunu çiz
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Merkez noktasını çiz
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                    
                    # Hedef sınıfını göster
                    class_name = r.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    cv2.putText(frame, f"{class_name} {confidence:.2f}", 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, (0, 255, 0), 2)
            
            # İnsan tespit durumunu göster
            status = "INSAN TESPIT EDILDI!" if human_detected else "İnsan yok"
            color = (0, 0, 255) if human_detected else (0, 255, 0)
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, color, 2)
            
            # Ekrana göster
            cv2.imshow("YOLO Webcam Tespiti", frame)
            
            # 'q' tuşuna basarsa çık
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    processor = WebcamProcessor()
    processor.run()
