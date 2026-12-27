"""Connection to the real FPV car: live video in, Wheel / Speed commands out.

The car's camera module is a WiFi access point. When the laptop is connected
to the car's WiFi network:
  - video comes as an RTSP stream (read with OpenCV)
  - drive commands go as small UDP packets, re-sent 20 times per second
    (a "heartbeat": the car stops by itself if the packets stop)

The protocol (IP, port, RTSP URL and the 16-byte packet) comes from the course's
starting point, https://github.com/naomital/my-car-control (beginner_car_control.py),
which was built for the same "Tech FPV Car". Every value is in CarLinkConfig so it
can be changed if a car behaves differently.

Our commands use the same scale as the simulator:
    Wheel 0..100 %  (50 = straight, < 50 = left, > 50 = right)
    Speed -100..100 % (0 = stop, negative = reverse)
and are converted to the car's bytes here.
"""

import os
import socket
import threading
import time
from dataclasses import dataclass

import cv2

# Low-latency video: no buffering anywhere between the camera and the program.
#   rtsp_transport udp   - no TCP retransmissions (a lost packet is better than a late frame)
#   fflags nobuffer      - do not buffer input packets
#   flags low_delay      - decode each frame as soon as it arrives
#   max_delay 0, reorder_queue_size 0 - do not wait to reorder late packets
#   probesize / analyzeduration - start fast instead of analyzing the stream for seconds
LOW_LATENCY_FFMPEG = ("rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|"
                      "reorder_queue_size;0|probesize;32768|analyzeduration;0")

PACKET_TEMPLATE =bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE = 9
THROTTLE_BYTE = 10
CHECKSUM_BYTE = 14
CHECKSUM_INPUT = (9, 10, 11)       # checksum = XOR of these bytes


@dataclass
class CarLinkConfig:
    """The car's addresses, the steering and throttle bytes, and the safety limits."""

    ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"

    # steering byte. MEASURED 2026-12-22: our car drives straight at 0x70 (0x80 pulls right, 0x6B left)
    steer_center: int = 0x70
    steer_range: int = 0x40
    # The two sides may differ (on our car the wheels turn LESS to the left). Set the byte change at
    # which the wheels stop turning further on each side (find it with drive_manual); None = steer_range.
    # MEASURED 2026-12-20 (docs/turns.md): turning circle to the LEFT 6.2 car lengths at 0x40, 5.1 at 0x60,
    # 4.5 at 0x7F; to the RIGHT 2.85 at 0x40. So the left side uses the whole byte range.
    steer_left_range: int = 0x6F      # from 0x70 down to byte 1, the same full-left byte as before
    steer_right_range: int = 0x5F     # full right at byte 0xCF: what the best real run (2026-12-22 01:29) drove with
                                      # (telemetry: wheel 100 -> byte 207). 0x40 from the new 0x70 center would be
                                      # only 0xB0, less than the 0xC0 the right circle (2.85) was measured at (#34)
    steer_invert: bool = False        # set True if Wheel > 50 turns the car LEFT

    # throttle byte: 0x80 = stop; above = forward, below = reverse (unless inverted)
    throttle_stop: int = 0x80
    throttle_deadband: int = 0x04     # smallest change that makes the motor move (calibrate!)
    throttle_forward_max: int = 0x40  # change from stop at Speed = 100 % (raise for more top speed)
    throttle_reverse_max: int = 0x14  # change from stop at Speed = -100 %
    throttle_invert: bool = False     # set True if positive Speed drives BACKWARD

    transport: str = "udp"            # video over "udp" (less delay) or "tcp"
    decoder_threads: int = 1          # 1 = no frame-threading delay (see VideoStream); 0 = all CPU cores

    max_speed: float = 100.0          # safety limit on |Speed| [%]; lower it for first tests
    send_hz: float = 20.0             # heartbeat rate
    command_timeout: float = 0.5      # stop the car if the program sends no command for this long [s]


def to_bytes(wheel: float, speed: float, cfg: CarLinkConfig):
    """Convert Wheel % and Speed % to the car's steering and throttle bytes."""
    wheel = min(max(wheel, 0.0), 100.0)
    speed = min(max(speed, -cfg.max_speed), cfg.max_speed)

    side_range = cfg.steer_right_range if wheel > 50 else cfg.steer_left_range
    steer = (wheel - 50.0) / 50.0 * (side_range if side_range is not None else cfg.steer_range)
    if cfg.steer_invert:
        steer = -steer
    steering = int(round(cfg.steer_center + steer))

    if abs(speed) < 0.5:
        delta = 0.0
    elif speed > 0:
        delta = cfg.throttle_deadband + (cfg.throttle_forward_max - cfg.throttle_deadband) * speed / 100.0
    else:
        delta = -(cfg.throttle_deadband + (cfg.throttle_reverse_max - cfg.throttle_deadband) * -speed / 100.0)
    if cfg.throttle_invert:
        delta = -delta
    throttle = int(round(cfg.throttle_stop + delta))
    return min(max(steering, 0), 255), min(max(throttle, 0), 255)


def build_packet(steering: int, throttle: int) -> bytes:
    """The 16-byte command packet of the car: template + steering + throttle + checksum (XOR)."""
    packet = bytearray(PACKET_TEMPLATE)
    packet[STEERING_BYTE] = steering
    packet[THROTTLE_BYTE] = throttle
    checksum = 0
    for i in CHECKSUM_INPUT:
        checksum ^= packet[i]
    packet[CHECKSUM_BYTE] = checksum
    return bytes(packet)


class VideoStream:
    """The car's live video, as fresh as possible.

    A thread reads frames as fast as they come (so nothing piles up in the decoder) and keeps
    only the newest one; read() returns it at once. Every frame carries the time it arrived.

        transport        "udp" (default: a lost packet is better than a late frame) or "tcp"
        decoder_threads  1 (default) or 0 = as many as the CPU has. With several threads FFmpeg
                         decodes several frames in parallel and returns each one a few frames
                         LATER (frame threading): up to (threads - 1) frames of extra delay.
                         One thread decodes a small video easily and adds no delay.
    """

    def __init__(self, url, transport: str = "udp", decoder_threads: int = 1):
        """Open the video and start the thread that reads it."""
        self.url = url
        self.fps = 0.0                # frames per second actually received
        self.gap_ms = 0.0             # longest gap between two frames in the last second (a stall = delay)
        self.skipped = 0              # frames replaced by a newer one before the program used them
        self._frame, self._time, self._id, self._returned = None, 0.0, 0, 0
        self._new = threading.Condition()
        self._running = True
        self.on_frame = None          # optional function(frame, receive_time), called for EVERY frame
        if isinstance(url, int):      # a local webcam (for testing the tools without the car)
            self._cap = cv2.VideoCapture(url)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = os.environ.get(
                "CAR_FFMPEG_OPTIONS", LOW_LATENCY_FFMPEG.replace("udp", transport))
            params = [cv2.CAP_PROP_N_THREADS, decoder_threads, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000]
            self._cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
            if not self._cap.isOpened() and transport == "udp":
                # some cameras do not stream over UDP: try TCP, still without buffering
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = LOW_LATENCY_FFMPEG.replace("udp", "tcp")
                self._cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
        if not self._cap.isOpened():
            raise ConnectionError(
                f"Cannot open the car's video: {url}\n"
                "  1. Is the car on, and is the laptop connected to the car's WiFi?\n"
                "  2. Try the same URL in VLC (Media > Open Network Stream).")
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        """Read every frame at once and keep only the newest, so no delay can build up."""
        window_start, count, longest, prev = time.monotonic(), 0, 0.0, None
        while self._running:
            ok, frame = self._cap.read()
            now = time.monotonic()
            if not ok:
                time.sleep(0.005)
                continue
            with self._new:
                if self._frame is not None and self._id != self._returned:
                    self.skipped += 1
                self._frame, self._time = frame, now
                self._id += 1
                self._new.notify_all()        # wake read() at once (no polling delay)
            if self.on_frame is not None:
                self.on_frame(frame, now)
            if prev is not None:
                longest = max(longest, now - prev)
            prev, count = now, count + 1
            if now - window_start >= 1.0:
                self.fps = count / (now - window_start)
                self.gap_ms = longest * 1000
                window_start, count, longest = now, 0, 0.0

    def read(self, timeout: float = 2.0):
        """Wait for a frame newer than the last one returned. Returns (frame, receive_time, frame_id),
        or (None, None, None) if no new frame came within `timeout` seconds."""
        with self._new:
            if not self._new.wait_for(lambda: self._frame is not None and self._id != self._returned, timeout):
                return None, None, None
            self._returned = self._id
            return self._frame, self._time, self._id   # the reader thread replaces, never changes, a frame

    def close(self):
        """Stop the thread and close the video."""
        self._running = False
        time.sleep(0.05)
        self._cap.release()


class CarLink:
    """Talks to the car. Use as a context manager so the car is always stopped at the end:

        with CarLink() as car:
            frame, t = car.read()
            car.drive(wheel=55, speed=30)
    """

    def __init__(self, cfg: CarLinkConfig = None, video: bool = True):
        """Open the command socket and, with `video`, the camera. The car gets "stop" until drive() is called."""
        self.cfg = cfg or CarLinkConfig()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._wheel, self._speed = 50.0, 0.0
        self._last_command = time.monotonic()
        self._running = True
        self.packets_sent = 0
        self.last_bytes = to_bytes(50.0, 0.0, self.cfg)

        self.video = None
        if video:
            try:
                self.video = VideoStream(self.cfg.rtsp_url, self.cfg.transport, self.cfg.decoder_threads)
            except ConnectionError:
                self._sock.close()
                raise
        threading.Thread(target=self._send_loop, daemon=True).start()

    # ------------------------------------------------------------------ video
    def read(self, timeout: float = 2.0):
        """Wait for a frame newer than the last one returned. Returns (frame, receive_time, frame_id)."""
        return self.video.read(timeout)

    @property
    def video_fps(self):
        """Frames per second that arrive from the camera."""
        return self.video.fps if self.video else 0.0

    @property
    def video_gap_ms(self):
        """The longest gap between two frames in the last second [ms]."""
        return self.video.gap_ms if self.video else 0.0

    @property
    def frames_skipped(self):
        """Frames that were replaced by a newer one before they were used."""
        return self.video.skipped if self.video else 0

    # --------------------------------------------------------------- commands
    def drive(self, wheel: float, speed: float):
        """Set the command and send it NOW (not at the next heartbeat - that would add up to
        50 ms of delay). The heartbeat keeps re-sending it until it changes."""
        # Reading the command and sending it happen under one lock, in drive() and in the
        # heartbeat. Otherwise the heartbeat could read the OLD command, then drive() sends the
        # new one, and then the heartbeat sends the old one after it: the car would follow a
        # stale command for up to one heartbeat (seen in results/real_20261214_151804).
        with self._lock:
            self._wheel, self._speed = wheel, speed
            self._last_command = time.monotonic()
            if to_bytes(wheel, speed, self.cfg) != self.last_bytes:
                self._send(wheel, speed)

    def _send_loop(self):
        """Repeat the last command `send_hz` times a second; send "stop" when the program went silent."""
        period = 1.0 / self.cfg.send_hz
        while self._running:
            with self._lock:
                speed = self._speed
                if time.monotonic() - self._last_command > self.cfg.command_timeout:
                    speed = 0.0             # the control program froze: stop for safety
                self._send(self._wheel, speed)
            time.sleep(period)

    def _send(self, wheel, speed):
        """Send one packet. Call it while holding self._lock."""
        steering, throttle = to_bytes(wheel, speed, self.cfg)
        try:
            self._sock.sendto(build_packet(steering, throttle), (self.cfg.ip, self.cfg.control_port))
            self.packets_sent += 1
            self.last_bytes = (steering, throttle)
        except OSError:
            pass                            # not connected to the car's WiFi; keep trying

    def stop(self):
        """Stop and center, sent several times (UDP packets can get lost)."""
        self.drive(50.0, 0.0)
        for _ in range(10):
            with self._lock:
                self._send(50.0, 0.0)
            time.sleep(0.05)

    def close(self):
        """Stop the car, then close the video and the socket."""
        self.stop()
        self._running = False
        time.sleep(0.1)
        if self.video is not None:
            self.video.close()
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
