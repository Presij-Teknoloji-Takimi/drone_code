#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand

class ArmOnlyNode(Node):
    def __init__(self):
        super().__init__('arm_only_node')

        # PX4 için gerekli yayıncı (publisher) QoS ayarları
        qos_pub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Sadece bu 3 mesajı yayınlamamız Arm olmak için yeterlidir
        self.offboard_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos_pub)
        self.trajectory_pub = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_pub)
        self.command_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', qos_pub)

        # 20Hz hızında çalışan basit bir döngü
        self.timer = self.create_timer(0.05, self.timer_callback)
        self.counter = 0

        self.get_logger().info("🔌 Motor test düğümü başlatıldı. Hazırlık yapılıyor...")

    def timer_callback(self):
        timestamp_now = int(self.get_clock().now().nanoseconds / 1000)

        # 1. Offboard stream (Bağlantının kopmaması için sürekli gönderilmeli)
        offboard_msg = OffboardControlMode()
        offboard_msg.position = True
        offboard_msg.timestamp = timestamp_now
        self.offboard_pub.publish(offboard_msg)

        # 2. Setpoint (Olduğu yerde bekle)
        # Sadece motor döndüreceğimiz için hedefe [0, 0, 0] veriyoruz
        traj_msg = TrajectorySetpoint()
        traj_msg.position = [0.0, 0.0, 0.0]
        traj_msg.yaw = 0.0
        traj_msg.timestamp = timestamp_now
        self.trajectory_pub.publish(traj_msg)

        # 3. Sırasıyla Komutları Gönder
        
        # Döngü 1 saniye (20. adım) boyunca çalıştıktan sonra Offboard'a geç
        if self.counter == 20:
            self.get_logger().info("🎮 Offboard moduna geçiliyor...")
            self.publish_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

        # Döngü 2 saniye (40. adım) çalıştığında ARM komutunu gönder
        if self.counter == 40:
            self.get_logger().info("🔑 ARM komutu gönderiliyor. Pervaneler dönmeye başlıyor!")
            self.publish_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            
        # Döngü 10 saniye (20Hz * 10 = 200. adım) çalıştığında DISARM et
        if self.counter == 200:
            self.get_logger().info("🛑 Test bitti! DISARM komutu gönderiliyor ve kod kapanıyor...")
            # Arm komutunun aynısı, ama param1=0.0 (0.0 Disarm demektir)
            self.publish_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0.0) 
            raise SystemExit # Kodu (Düğümü) tamamen durdurur
            
        # Sayacın 200'e kadar ulaşabilmesi için sınırımızı 200'e çektik
        if self.counter <= 200:
            self.counter += 1

    def publish_command(self, command, param1=0.0, param2=0.0):
        cmd_msg = VehicleCommand()
        cmd_msg.command = command
        cmd_msg.param1 = float(param1)
        cmd_msg.param2 = float(param2)
        cmd_msg.target_system = 1
        cmd_msg.target_component = 1
        cmd_msg.source_system = 1
        cmd_msg.source_component = 1
        cmd_msg.from_external = True
        cmd_msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.command_pub.publish(cmd_msg)

def main(args=None):
    rclpy.init(args=args)
    node = ArmOnlyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Kullanıcı tarafından durduruldu.")
    except SystemExit:
        # Kod raise SystemExit ile kapandığında temiz bir şekilde bitirmesini sağlarız
        node.get_logger().info("Görev başarıyla tamamlandı.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
