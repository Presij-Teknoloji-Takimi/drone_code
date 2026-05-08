import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO # YOLO kütüphanesini ekledik

class CameraProcessor(Node):
    def __init__(self):
        super().__init__('camera_processor')
        self.subscription = self.create_subscription(
            Image,
            '/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image',
            self.image_callback,
            10)
        self.subscription  # prevent unused variable warning
        self.bridge = CvBridge()
        self.human_pub = self.create_publisher(Bool, '/drone/human_detected', 10)
        
        # YOLO modelini belleğe SADECE BİR KERE yüklüyoruz
        self.model = YOLO("yolov8n.pt") 
        
        self.get_logger().info('Kamera işlemcisi düğümü ve YOLO modeli başlatıldı.')

    def image_callback(self, msg):
        try:
            # 1. ROS 2 Image mesajını OpenCV (NumPy matrisi) formatına çeviriyoruz
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            
            # 2. YOLO ile simülasyon kamerasından gelen matris üzerinde tespit yapıyoruz
            results = self.model.predict(source=cv_image, stream=True, conf=0.50, verbose=False)

            # 3. Tespit sonuçlarını işliiyoruz
            human_detected = False
            for r in results:
                # Her bir hedefin merkez noktasını hesaplıyoruz
                for box in r.boxes:
                    if int(box.cls[0]) == 0:
                        human_detected = True

                    # Airplane (class 4) göstermeyi kaldır
                    if int(box.cls[0]) == 4:
                        continue
                    
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Tespit edilen kutuyu çizdiriyoruz
                    cv2.rectangle(cv_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Merkez koordinatları
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    # Merkez noktasına kırmızı bir daire çiziyoruz
                    cv2.circle(cv_image, (cx, cy), 5, (0, 0, 255), -1)

                    # Terminale print yerine ROS 2'nin kendi loglama sistemini kullanıyoruz
                    self.get_logger().info(f"Hedef Merkezi: X={cx}, Y={cy}")

            # İnsan tespiti bilgisini yayınla
            human_msg = Bool()
            human_msg.data = human_detected
            self.human_pub.publish(human_msg)

            # 4. İşlenmiş görüntüyü ekranda gösteriyoruz
            # cv2.imshow("Drone FPV Kamerasi - YOLO", cv_image)
            # cv2.waitKey(0)
            
            # GUI yoksa görüntü kaydet
            cv2.imwrite("/tmp/drone_image.jpg", cv_image)
            self.get_logger().info("Görüntü kaydedildi: /tmp/drone_image.jpg")
            
        except Exception as e:
            self.get_logger().error(f"Görüntü işleme hatası: {e}")

def main(args=None):
    rclpy.init(args=args)
    camera_processor = CameraProcessor()
    rclpy.spin(camera_processor)
    camera_processor.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()