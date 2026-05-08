#!/usr/bin/env python3
"""
Basit YOLO Webcam Test Scripti
Bağımsız olarak webcamda YOLO algoritmasını test etmek için
"""

import cv2
from ultralytics import YOLO
import sys

def main():
    print("YOLO Webcam Tespit Sistemi Başlatılıyor...")
    
    # Webcam'i aç
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ HATA: Kamera açılamadı!")
        print("Lütfen kameranızın bağlı olduğundan emin olun.")
        return
    
    print("✓ Kamera açıldı")
    
    # Kamera özellikleri
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # YOLO modelini yükle
    print("YOLO modeli yükleniyor (yolov8n.pt)...")
    try:
        model = YOLO("yolov8n.pt")
        print("✓ YOLO modeli yüklendi")
    except Exception as e:
        print(f"❌ YOLO modeli yükleme hatası: {e}")
        cap.release()
        return
    
    frame_count = 0
    
    print("\n" + "="*50)
    print("Kamera çalışıyor! (Çıkmak için 'q' tuşuna basın)")
    print("="*50 + "\n")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Kare okunamadı!")
            break
        
        frame_count += 1
        
        # YOLO ile tespit yap
        results = model.predict(source=frame, conf=0.45, verbose=False)
        
        # Tespit sonuçlarını işle
        detected_objects = []
        
        for r in results:
            for box in r.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = r.names[class_id]
                
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Tespit kutusunu çiz (yeşil)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Etiket ve güvenlik skorunu göster
                label = f"{class_name} {confidence:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Merkez noktasını işaretle (kırmızı daire)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                
                detected_objects.append({
                    'class': class_name,
                    'confidence': confidence,
                    'center': (cx, cy)
                })
        
        # Ekranın sol üst köşesine bilgiler yaz
        info_text = [
            f"Kare: {frame_count}",
            f"Tespit: {len(detected_objects)} nesne"
        ]
        
        y_offset = 30
        for text in info_text:
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 30
        
        # Tespit edilen nesneleri konsola yaz (her 30 kare bir kere)
        if frame_count % 30 == 0 and detected_objects:
            print(f"\n[Kare {frame_count}] Tespit edilen nesneler:")
            for obj in detected_objects:
                print(f"  - {obj['class']}: {obj['confidence']:.1%}")
        
        # Pencereyi göster
        cv2.imshow("YOLO Webcam Tespiti", frame)
        
        # 'q' tuşu = çık
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n\nKapatılıyor...")
            break
    
    # Temizle
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n✓ Program sonlandırıldı. Toplam {frame_count} kare işlendi.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nKlavye kesintisi algılandı. Program kapatılıyor...")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Hata oluştu: {e}")
        sys.exit(1)
