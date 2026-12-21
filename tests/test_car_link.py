"""Tests for the real-car link, without a car: packets are sent to a local UDP socket."""

import socket
import time

from src.car_link import CarLink, CarLinkConfig, build_packet, to_bytes


def test_stop_packet_matches_the_reference_car():
    # from the course's starting point: stop + center = this exact packet
    assert build_packet(*to_bytes(50, 0, CarLinkConfig())).hex() == "ca47d500000000006680808000008099"


def test_checksum_is_xor_of_bytes_9_10_11():
    p = build_packet(0xA0, 0x8A)
    assert p[9] == 0xA0 and p[10] == 0x8A and p[14] == 0xA0 ^ 0x8A ^ 0x80


def test_wheel_and_speed_mapping():
    cfg = CarLinkConfig(max_speed=100)
    assert to_bytes(50, 0, cfg) == (0x80, 0x80)
    assert to_bytes(100, 0, cfg)[0] == 0xC0 and to_bytes(0, 0, cfg)[0] == 0x80 - 0x7F   # left: whole range (measured)
    assert to_bytes(50, 100, cfg)[1] == 0x80 + cfg.throttle_forward_max
    assert to_bytes(50, -100, cfg)[1] == 0x80 - cfg.throttle_reverse_max
    small = to_bytes(50, 1, cfg)[1]
    assert small - 0x80 >= cfg.throttle_deadband          # any non-zero speed actually moves the motor


def test_inverts_and_speed_limit():
    cfg = CarLinkConfig(steer_invert=True, throttle_invert=True, max_speed=30)
    steering, throttle = to_bytes(100, 100, cfg)
    assert steering == 0x40                                 # inverted steering
    assert throttle < 0x80                                  # inverted throttle
    assert to_bytes(50, 100, CarLinkConfig(max_speed=30)) == to_bytes(50, 30, CarLinkConfig(max_speed=30))


def receive_packets(sock, seconds):
    sock.settimeout(0.05)
    packets, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            packets.append(sock.recv(64))
        except socket.timeout:
            pass
    return packets


def test_heartbeat_sends_commands_and_stops_on_timeout():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    cfg = CarLinkConfig(ip="127.0.0.1", control_port=port, command_timeout=0.3)
    car = CarLink(cfg, video=False)
    try:
        car.drive(75, 20)
        packets = receive_packets(server, 0.25)
        assert len(packets) >= 3                            # ~20 per second
        assert packets[-1][10] > 0x80                       # driving forward
        packets = receive_packets(server, 0.5)              # no new command -> watchdog stops the car
        assert packets[-1][10] == 0x80
    finally:
        car.close()
        server.close()


def test_new_command_is_sent_immediately_not_at_the_next_heartbeat():
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    cfg = CarLinkConfig(ip="127.0.0.1", control_port=server.getsockname()[1], send_hz=1.0)  # slow heartbeat
    car = CarLink(cfg, video=False)
    try:
        time.sleep(0.05)
        receive_packets(server, 0.05)                       # drop the first heartbeat packet
        start = time.monotonic()
        car.drive(80, 30)
        server.settimeout(0.5)
        packet = server.recv(64)
        assert time.monotonic() - start < 0.05              # not ~1 s later, at the next heartbeat
        assert packet[9] > 0x80 and packet[10] > 0x80
    finally:
        car.close()
        server.close()


def test_left_and_right_steering_ranges_can_differ():
    """Our car turns less to the left: each side gets its own full-lock byte change."""
    from src.car_link import CarLinkConfig, to_bytes
    cfg = CarLinkConfig(steer_left_range=0x50, steer_right_range=0x30)
    assert to_bytes(0, 0, cfg)[0] == 0x80 - 0x50
    assert to_bytes(100, 0, cfg)[0] == 0x80 + 0x30
    assert to_bytes(50, 0, cfg)[0] == 0x80
    assert to_bytes(25, 0, cfg)[0] == 0x80 - 0x28


def test_command_line_defaults_reach_the_car():
    # drive_real and drive_manual build the link from these options: the measured left range must reach the car
    import argparse
    from src.drive_manual import add_link_args, link_config
    parser = argparse.ArgumentParser()
    add_link_args(parser)
    cfg = link_config(parser.parse_args([]))
    assert cfg.steer_left_range == 0x7F
    assert cfg.steer_right_range == CarLinkConfig.steer_right_range
    assert to_bytes(0, 0, cfg)[0] == 0x80 - 0x7F
    assert link_config(parser.parse_args(["--steer-left", "0x60"])).steer_left_range == 0x60


def test_video_shutdown_waits_for_read(monkeypatch):
    import threading
    from src import car_link

    calls = []
    started = threading.Event()

    class Capture:
        def isOpened(self):
            return True

        def set(self, *args):
            pass

        def read(self):
            started.set()
            time.sleep(0.1)
            calls.append("read finished")
            return False, None

        def release(self):
            calls.append("released")

    def open_capture(url, backend, params):
        assert car_link.cv2.CAP_PROP_READ_TIMEOUT_MSEC in params
        return Capture()

    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    monkeypatch.setattr(car_link.cv2, "VideoCapture", open_capture)
    stream = car_link.VideoStream("rtsp://test")
    assert started.wait(1)
    stream.close()
    assert calls == ["read finished", "released"]


def test_manual_exits_on_video_loss(monkeypatch):
    from src import drive_manual
    from unittest.mock import MagicMock

    link = MagicMock()
    link.__enter__.return_value = link
    link.read.side_effect = [(None, None, None)]
    monkeypatch.setattr(drive_manual, "CarLink", lambda cfg: link)
    monkeypatch.setattr(drive_manual.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr("sys.argv", ["drive_manual", "--transport", "tcp"])
    drive_manual.main()
    link.drive.assert_called_once_with(50.0, 0.0)
    link.__exit__.assert_called_once()
