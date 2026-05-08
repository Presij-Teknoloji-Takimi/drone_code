#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import math
import time

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition, VehicleStatus
from geometry_msgs.msg import Point
from std_msgs.msg import Bool

class DroneController(Node):

    def __init__(self):
        super().__init__('drone_controller')
        self.target_coords = Point()
        self.human_detected = False
        self.mission_ended = False
        
        self.vehicle_status = VehicleStatus()
        self.local_position = VehicleLocalPosition()
        self.home_x = 0.0
        self.home_y = 0.0
        self.home_set = False

        # QoS ayarları
        qos_pub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        qos_sub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # PX4 Yayıncıları
        self.offboard_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos_pub)
        self.trajectory_pub = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_pub)
        self.command_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', qos_pub)

        # PX4 Aboneleri
        self.status_sub = self.create_subscription(VehicleStatus, '/fmu/out/vehicle_status', self.status_cb, qos_sub)
        self.pos_sub = self.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position', self.pos_cb, qos_sub)

        # Görüntü İşleme ve İnsan Tespit Aboneleri
        self.target_sub = self.create_subscription(Point, '/drone/target_center', self.target_cb, 10)
        self.human_sub = self.create_subscription(Bool, '/drone/human_detected', self.human_cb, 10)

        self.get_logger().info("DroneController (Micro-XRCE-DDS) düğümü başlatıldı.")
        
        # Kontrol parametreleri
        self.frame_width = 1024.0  # Gazebo kamera çözünürlüğüne göre ayarlandı
        self.frame_height = 768.0
        self.yaw_kp = 0.005      # Dönme kontrolü için katsayı
        self.forward_kp = 0.001  # İleri hareket kontrolü için katsayı
        self.altitude_kp = 0.2   # Yükseklik kontrolü için katsayı
        
        self.timer = None

    def status_cb(self, msg):
        self.vehicle_status = msg

    def pos_cb(self, msg):
        self.local_position = msg
        if not self.home_set and msg.xy_valid:
            self.home_x = msg.x
            self.home_y = msg.y
            self.home_set = True

    def target_cb(self, msg):
        # Sadece geçerli koordinatlar alındığında güncelleme yap
        if msg.x != 0.0 or msg.y != 0.0:
            self.target_coords = msg

    def human_cb(self, msg):
        self.human_detected = msg.data
        if self.human_detected:
            self.get_logger().warn('İnsan tespit edildi: iniş başlatılıyor.')

    def publish_offboard_mode(self, position=False, velocity=False):
        msg = OffboardControlMode()
        msg.position = position
        msg.velocity = velocity
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_pub.publish(msg)

    def publish_command(self, command, param1=0.0, param2=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.command_pub.publish(msg)

    def arm(self):
        self.get_logger().info("Arming drone...")
        self.publish_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
    
    def set_offboard(self):
        self.get_logger().info("Setting mode to OFFBOARD")
        self.publish_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    def land(self):
        if self.mission_ended:
            return

        self.mission_ended = True
        if self.timer:
            self.timer.cancel()
        self.get_logger().info('İniş moduna geçiliyor...')
        self.publish_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        time.sleep(2)
        self.get_logger().info('İniş komutu gönderildi.')

    def track_target_callback(self):
        """
        Hedef takibi için hız komutlarını yayınlayan periyodik geri çağrı fonksiyonu.
        """
        if self.human_detected:
            self.land()
            return

        self.publish_offboard_mode(position=False, velocity=True)
        
        traj_msg = TrajectorySetpoint()
        traj_msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        traj_msg.position = [float('nan'), float('nan'), float('nan')]

        # Eğer henüz hedef tespit edilmediyse (ilk değerler 0,0), sadece havada asılı kalma komutu gönder
        if self.target_coords.x == 0.0 and self.target_coords.y == 0.0:
            self.get_logger().info("Hedef bekleniyor...")
            traj_msg.velocity = [0.0, 0.0, 0.0]
            traj_msg.yawspeed = 0.0
            self.trajectory_pub.publish(traj_msg)
            return

        # Kamera merkezini hesapla
        center_x = self.frame_width / 2.0
        center_y = self.frame_height / 2.0
        
        # Hata (sapma) miktarını hesapla
        error_x = self.target_coords.x - center_x
        error_y = self.target_coords.y - center_y
        
        # Oransal kontrolcü (P-Controller) ile hızları hesapla
        # Hedef sağdaysa (error_x > 0), sağa dön (PX4 NED'de CW pozitiftir)
        px4_yawspeed = self.yaw_kp * error_x
        forward_velocity = self.forward_kp * error_y
        
        # Hızları sınırla
        max_yaw_vel = 0.5  # rad/s
        max_fwd_vel = 1.0  # m/s
        
        px4_yawspeed = max(-max_yaw_vel, min(max_yaw_vel, px4_yawspeed))
        forward_velocity = max(0.0, min(max_fwd_vel, forward_velocity))
        
        # Yükseklik kontrolü: Sabit bir yükseklikte kalmak için 
        # NED frame'de yukarısı negatiftir (2 metre yükseklik = -2.0m)
        current_alt = -self.local_position.z if self.local_position.z is not None else 0.0
        vertical_velocity = self.altitude_kp * (2.0 - current_alt)
        down_vel = -vertical_velocity # Yukarı çıkmak için Z hızı negatif olmalı
        
        # Drone'un yönüne göre (yaw) ileri hızını North ve East hızlarına çevir
        psi = self.local_position.heading if self.local_position.heading is not None else 0.0
        north_vel = forward_velocity * math.cos(psi)
        east_vel = forward_velocity * math.sin(psi)
        
        traj_msg.velocity = [north_vel, east_vel, down_vel]
        traj_msg.yawspeed = px4_yawspeed
        
        self.trajectory_pub.publish(traj_msg)

        self.get_logger().info(f'X hatası: {error_x:.2f}, Y hatası: {error_y:.2f}')
        self.get_logger().info(f'Dönme hızı: {px4_yawspeed:.2f}, İleri hız: {forward_velocity:.2f}')


    def run_mission(self):
        self.get_logger().info("Micro-XRCE-DDS bağlantısı bekleniyor...")
        
        # Pozisyon verisi gelene kadar bekle
        while rclpy.ok() and not self.home_set:
            rclpy.spin_once(self, timeout_sec=0.1)

        # OFFBOARD moduna geçiş için hazırlık
        self.get_logger().info("OFFBOARD moduna hazırlık için setpointler yayınlanıyor...")
        for _ in range(50):
            if rclpy.ok():
                self.publish_offboard_mode(position=True, velocity=False)
                traj_msg = TrajectorySetpoint()
                traj_msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
                traj_msg.position = [self.home_x, self.home_y, self.local_position.z]
                traj_msg.yaw = self.local_position.heading
                self.trajectory_pub.publish(traj_msg)
            rclpy.spin_once(self, timeout_sec=0.02)
        
        # OFFBOARD moduna geç ve kolla
        self.get_logger().info("OFFBOARD moduna geçiliyor ve arm ediliyor...")
        self.set_offboard()
        time.sleep(0.5)
        self.arm()
        time.sleep(0.5)
        
        self.get_logger().info("Başarılı bir şekilde arm edildi. Şimdi hedef yüksekliğe çıkılıyor.")
        
        # Drone'u 2 metre yüksekliğe çıkar (Z = -2.0)
        while rclpy.ok() and self.local_position.z > -1.9 and not self.human_detected:
            self.publish_offboard_mode(position=True, velocity=False)
            traj_msg = TrajectorySetpoint()
            traj_msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
            traj_msg.position = [self.home_x, self.home_y, -2.0]
            traj_msg.yaw = self.local_position.heading
            self.trajectory_pub.publish(traj_msg)
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.human_detected:
                break
            
        if self.human_detected:
            self.get_logger().warn('Kalkış sırasında insan tespit edildi; iniş moduna geçiliyor.')
            self.land()
        else:
            self.get_logger().info(f"Hedef yüksekliğe ulaşıldı: {-self.local_position.z:.2f} m. Takip başlatılıyor.")
            
            # Hedef takip döngüsünü başlat
            self.timer = self.create_timer(0.05, self.track_target_callback)
            
            # Ana ROS 2 döngüsünü başlat
            while rclpy.ok() and not self.mission_ended:
                rclpy.spin_once(self)
        
        # Görev tamamlandıktan sonra iniş moduna geç
        if self.timer:
            self.timer.cancel()
        if not self.mission_ended:
            self.get_logger().info("Görev tamamlandı. İniş başlatılıyor.")
            self.land()
            time.sleep(5)
        self.get_logger().info("Mission complete.")


def main(args=None):
    rclpy.init(args=args)
    drone_controller = DroneController()
    try:
        drone_controller.run_mission()
    except KeyboardInterrupt:
        pass
    finally:
        drone_controller.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()