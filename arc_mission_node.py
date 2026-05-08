#!/usr/bin/env python3
"""
==========================================================================
 ARM & TAKEOFF NODE — Basit PX4 Offboard Kalkış Görevi
==========================================================================
 Platform : CubePilot (PX4 Autopilot) + Jetson Orin Nano
 Haberleşme: Micro-XRCE-DDS Agent (UDP/Serial)
 Framework : ROS 2 (Humble)

 Bu node:
   1. Offboard moduna geçiş
   2. Arm
   3. Belirtilen irtifaya takeoff
   4. Belirtilen süre hover (havada asılı kalma)
   5. İniş (land)

 Koordinat Sistemi: NED (North-East-Down)
   x = Kuzey (+), y = Doğu (+), z = Aşağı (+)
   Yükseklik için z < 0 kullanılır (yukarı = negatif z)

 GÜVENLİK:
   - Her zaman RC kumanda hazır bulundurun
   - İlk testleri SITL simülatörde yapın
==========================================================================
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
    DurabilityPolicy,
)

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)

from enum import Enum, auto


# ═══════════════════════════════════════════════════════════════
#  GÖREV DURUMLARI
# ═══════════════════════════════════════════════════════════════
class MissionState(Enum):
    IDLE = auto()                   # Bekleme
    PRE_ARM_STREAMING = auto()      # Offboard setpoint yayını (arm öncesi)
    ARMING = auto()                 # Arm + Offboard komutu gönder
    WAIT_ARM = auto()               # Arm onayı bekle
    TAKEOFF = auto()                # Kalkış
    HOVER = auto()                  # Havada sabit dur
    LANDING = auto()                # İniş
    DISARM = auto()                 # Motorları kapat
    MISSION_COMPLETE = auto()       # Görev bitti


# ═══════════════════════════════════════════════════════════════
#  ANA NODE
# ═══════════════════════════════════════════════════════════════
class ArmTakeoffNode(Node):

    def __init__(self):
        super().__init__('arm_takeoff_node')

        # ─── Parametreler ─────────────────────────────────────
        self.declare_parameter('takeoff_altitude', 3.0)       # metre
        self.declare_parameter('hover_duration', 10.0)        # saniye
        self.declare_parameter('position_threshold', 0.3)     # metre
        self.declare_parameter('control_frequency', 50.0)     # Hz (20.0 → 50.0)
        self.declare_parameter('pre_arm_count', 80)           # setpoint sayısı (40 → 80)

        self.takeoff_alt = self.get_parameter('takeoff_altitude').value
        self.hover_duration = self.get_parameter('hover_duration').value
        self.pos_threshold = self.get_parameter('position_threshold').value
        self.control_freq = self.get_parameter('control_frequency').value
        self.pre_arm_count = self.get_parameter('pre_arm_count').value

        # ─── QoS (PX4 micro-XRCE-DDS uyumlu) ─────────────────
        qos_pub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        qos_sub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ─── Publishers (Jetson → PX4) ────────────────────────
        self.pub_offboard_mode = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_pub)
        self.pub_trajectory = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_pub)
        self.pub_vehicle_cmd = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_pub)

        # ─── Subscribers (PX4 → Jetson) ───────────────────────
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status',
            self._cb_vehicle_status, qos_sub)
        self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position',
            self._cb_local_position, qos_sub)

        # ─── İç Değişkenler ───────────────────────────────────
        self.state = MissionState.PRE_ARM_STREAMING
        self.vehicle_status = VehicleStatus()
        self.local_position = VehicleLocalPosition()
        self.position_received = False
        self.home_x = 0.0
        self.home_y = 0.0
        self.home_set = False
        self.setpoint_counter = 0
        self.hover_start_time = None

        # ─── Kontrol Döngüsü (20 Hz) ─────────────────────────
        dt = 1.0 / self.control_freq
        self.timer = self.create_timer(dt, self._control_loop)

        self.get_logger().info('═══════════════════════════════════════')
        self.get_logger().info('  ARM & TAKEOFF NODE BAŞLATILDI')
        self.get_logger().info(f'  Takeoff irtifa  : {self.takeoff_alt} m')
        self.get_logger().info(f'  Hover süresi    : {self.hover_duration} s')
        self.get_logger().info(f'  Kontrol freq    : {self.control_freq} Hz')
        self.get_logger().info('═══════════════════════════════════════')

    # ═══════════════════════════════════════════════════════════
    #  CALLBACK'LER
    # ═══════════════════════════════════════════════════════════
    def _cb_vehicle_status(self, msg):
        self.vehicle_status = msg

    def _cb_local_position(self, msg):
        self.local_position = msg
        if not self.position_received and msg.xy_valid and msg.z_valid:
            self.position_received = True
            self.get_logger().info(
                f'📡 İlk pozisyon alındı: x={msg.x:.2f} y={msg.y:.2f} z={msg.z:.2f}')

    # ═══════════════════════════════════════════════════════════
    #  YARDIMCI FONKSİYONLAR
    # ═══════════════════════════════════════════════════════════
    def _timestamp(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _is_armed(self):
        return self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED

    def _is_offboard(self):
        return self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

    def _publish_offboard_mode(self):
        """OffboardControlMode yayınla — PX4 bunu en az 2 Hz bekler."""
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = self._timestamp()
        self.pub_offboard_mode.publish(msg)

    def _publish_setpoint(self, x, y, z, yaw=float('nan')):
        """Pozisyon setpoint yayınla (NED frame)."""
        msg = TrajectorySetpoint()
        msg.position = [x, y, z]
        msg.yaw = yaw
        msg.timestamp = self._timestamp()
        self.pub_trajectory.publish(msg)

    def _send_command(self, command, p1=0.0, p2=0.0, p7=0.0):
        """VehicleCommand gönder."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = p1
        msg.param2 = p2
        msg.param7 = p7
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = self._timestamp()
        self.pub_vehicle_cmd.publish(msg)

    def _arm(self):
        self.get_logger().info('🔑 ARM komutu gönderiliyor...')
        self._send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, p1=1.0)

    def _disarm(self):
        self.get_logger().info('🔒 DISARM komutu gönderiliyor...')
        self._send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, p1=0.0)

    def _set_offboard(self):
        self.get_logger().info('🎮 OFFBOARD mod komutu gönderiliyor...')
        self._send_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, p1=1.0, p2=6.0)

    def _land(self):
        self.get_logger().info('🛬 LAND komutu gönderiliyor...')
        self._send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

    # ═══════════════════════════════════════════════════════════
    #  ANA KONTROL DÖNGÜSÜ
    # ═══════════════════════════════════════════════════════════
    def _control_loop(self):

        # NED frame: yukarı = negatif z
        target_z = -self.takeoff_alt

        # ───── PRE-ARM: Setpoint yayınla ───────────────────
        if self.state == MissionState.PRE_ARM_STREAMING:

            # Pozisyon bilgisi gelene kadar bekle
            if not self.position_received:
                if self.setpoint_counter % 20 == 0:
                    self.get_logger().warn(
                        '⏳ Pozisyon bekleniyor... '
                        'Micro-XRCE-DDS Agent çalışıyor mu?')
                self.setpoint_counter += 1
                return

            # Home kaydet
            if not self.home_set:
                self.home_x = self.local_position.x
                self.home_y = self.local_position.y
                self.home_set = True
                self.get_logger().info(
                    f'🏠 HOME kaydedildi: ({self.home_x:.2f}, {self.home_y:.2f})')

            # Setpoint yayınla
            self._publish_offboard_mode()
            self._publish_setpoint(self.home_x, self.home_y, target_z)
            self.setpoint_counter += 1

            if self.setpoint_counter >= self.pre_arm_count:
                self.get_logger().info(
                    f'✅ {self.pre_arm_count} setpoint yayınlandı → ARM aşamasına geçiliyor')
                self.state = MissionState.ARMING
                self.setpoint_counter = 0

        # ───── ARMING ─────────────────────────────────────
        elif self.state == MissionState.ARMING:
            self._publish_offboard_mode()
            self._publish_setpoint(self.home_x, self.home_y, target_z)
            self._set_offboard()
            self._arm()
            self.state = MissionState.WAIT_ARM
            self.setpoint_counter = 0

        # ───── WAIT ARM ───────────────────────────────────
        elif self.state == MissionState.WAIT_ARM:
            self._publish_offboard_mode()
            self._publish_setpoint(self.home_x, self.home_y, target_z)

            if self._is_armed() and self._is_offboard():
                self.get_logger().info('✅ ARM + OFFBOARD onaylandı → TAKEOFF başlıyor!')
                self.state = MissionState.TAKEOFF
            else:
                self.setpoint_counter += 1
                # Her 3 saniyede tekrar dene
                if self.setpoint_counter % int(self.control_freq * 3) == 0:
                    self.get_logger().warn('⏳ Arm bekleniyor, tekrar deneniyor...')
                    self._set_offboard()
                    self._arm()
                # 30 saniye timeout
                if self.setpoint_counter > int(self.control_freq * 30):
                    self.get_logger().error('❌ ARM TIMEOUT! Görev iptal.')
                    self.state = MissionState.IDLE

        # ───── TAKEOFF ────────────────────────────────────
        elif self.state == MissionState.TAKEOFF:
            self._publish_offboard_mode()
            self._publish_setpoint(self.home_x, self.home_y, target_z)

            alt_error = abs(self.local_position.z - target_z)
            if alt_error < self.pos_threshold:
                self.get_logger().info(
                    f'✅ Hedef irtifaya ulaşıldı: {self.takeoff_alt} m → HOVER başlıyor')
                self.state = MissionState.HOVER
                self.hover_start_time = self.get_clock().now()

        # ───── HOVER ──────────────────────────────────────
        elif self.state == MissionState.HOVER:
            self._publish_offboard_mode()
            self._publish_setpoint(self.home_x, self.home_y, target_z)

            elapsed = (self.get_clock().now() - self.hover_start_time).nanoseconds / 1e9
            # Her 2 saniyede bilgi ver
            if int(elapsed) % 2 == 0 and self.setpoint_counter % int(self.control_freq * 2) == 0:
                self.get_logger().info(
                    f'🚁 Hover: {elapsed:.0f}/{self.hover_duration:.0f}s '
                    f'| irtifa: {-self.local_position.z:.2f} m')
            self.setpoint_counter += 1

            if elapsed >= self.hover_duration:
                self.get_logger().info(
                    f'✅ {self.hover_duration}s hover tamamlandı → İNİŞ başlıyor')
                self.state = MissionState.LANDING

        # ───── LANDING ────────────────────────────────────
        elif self.state == MissionState.LANDING:
            self._land()
            self.state = MissionState.DISARM
            self.setpoint_counter = 0

        # ───── DISARM ─────────────────────────────────────
        elif self.state == MissionState.DISARM:
            self.setpoint_counter += 1
            if not self._is_armed():
                self.get_logger().info('✅ Disarm oldu → GÖREV TAMAMLANDI')
                self.state = MissionState.MISSION_COMPLETE
            elif self.setpoint_counter > int(self.control_freq * 15):
                self._disarm()

        # ───── MISSION COMPLETE ───────────────────────────
        elif self.state == MissionState.MISSION_COMPLETE:
            self.get_logger().info('═══════════════════════════════════════')
            self.get_logger().info('  ✅ GÖREV TAMAMLANDI')
            self.get_logger().info('═══════════════════════════════════════')
            self.state = MissionState.IDLE
            raise SystemExit


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
def main(args=None):
    rclpy.init(args=args)
    node = ArmTakeoffNode()
    try:
        rclpy.spin(node)
    except SystemExit:
        node.get_logger().info('Node kapatıldı.')
    except KeyboardInterrupt:
        node.get_logger().warn('Ctrl+C ile durduruldu')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
