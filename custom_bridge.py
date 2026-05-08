import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage
from cv_bridge import CvBridge
import numpy as np

try:
    import gz.transport13 as transport
    from gz.msgs10.image_pb2 import Image as GzImage
except ImportError:
    print("Gazebo transport not found!")
    exit(1)

class CustomBridge(Node):
    def __init__(self):
        super().__init__('custom_gz_ros_bridge')
        self.publisher_ = self.create_publisher(
            RosImage, 
            '/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image', 
            10
        )
        self.cv_bridge = CvBridge()
        
        self.gz_node = transport.Node()
        self.gz_node.subscribe(
            GzImage, 
            '/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image', 
            self.gz_cb
        )
        self.get_logger().info('Özel Python Köprüsü (Custom Bridge) başlatıldı! Görüntüler ROS 2\'ye aktarılıyor...')

    def gz_cb(self, msg):
        try:
            # Gazebo ham verisini NumPy dizisine çevir
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            
            # NumPy dizisini süper hızlı şekilde ROS 2 mesajına dönüştür
            ros_msg = self.cv_bridge.cv2_to_imgmsg(img, encoding="rgb8")
            ros_msg.header.stamp = self.get_clock().now().to_msg()
            ros_msg.header.frame_id = 'camera_link'
            
            self.publisher_.publish(ros_msg)
        except Exception as e:
            self.get_logger().error(f"Köprü veri çevirme hatası: {e}")

def main(args=None):
    rclpy.init(args=args)
    bridge = CustomBridge()
    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
