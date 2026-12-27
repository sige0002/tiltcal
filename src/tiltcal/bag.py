"""Optional ROS 1 / ROS 2 bag input. No ROS installation required."""

from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np

_IMAGES = {"sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image"}


@contextmanager
def _open(path):
    try:
        from rosbags.highlevel import AnyReader, AnyReaderError
        from rosbags.typesys import Stores, get_typestore
    except ImportError as e:
        raise ValueError("Install the optional [bag] dependency for ROS support") from e
    try:
        with AnyReader([Path(path)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
            yield reader
    except AnyReaderError as e:
        raise ValueError(f"Cannot open ROS recording: {e}") from e


def _topic(reader, name, types):
    matches = [c for c in reader.connections if c.topic == name and c.msgtype in types]
    if not matches:
        options = sorted({c.topic for c in reader.connections if c.msgtype in types})
        raise ValueError(f"No matching stream {name!r}. Available: {', '.join(options) or 'none'}")
    return matches


def _stamp(msg):
    stamp = msg.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _decode(msg):
    if msg.__msgtype__ == "sensor_msgs/msg/CompressedImage":
        if "compressedDepth" in msg.format:
            raise ValueError("Select a color or mono camera")
        image = cv.imdecode(msg.data, cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError("Unreadable compressed image")
        return image
    formats = {
        "mono8": (1, None),
        "8uc1": (1, None),
        "bgr8": (3, cv.COLOR_BGR2GRAY),
        "rgb8": (3, cv.COLOR_RGB2GRAY),
        "rgba8": (4, cv.COLOR_RGBA2GRAY),
        "bgra8": (4, cv.COLOR_BGRA2GRAY),
    }
    fmt = msg.encoding.lower()
    if fmt not in formats:
        raise ValueError(f"Unsupported image encoding {fmt}")
    ch, op = formats[fmt]
    if msg.step < msg.width * ch or msg.data.size != msg.height * msg.step:
        raise ValueError("Invalid image row stride or byte count")
    pixels = msg.data.reshape(msg.height, msg.step)[:, : msg.width * ch]
    if op is None:
        return pixels.copy()
    return cv.cvtColor(pixels.reshape(msg.height, msg.width, ch), op)


def frames(path, topic, maximum=12, *, start=0.0, duration=None):
    """Select uniformly over eligible image indices, in recording order."""
    if (
        not np.isfinite(start)
        or start < 0
        or (duration is not None and (not np.isfinite(duration) or duration <= 0))
    ):
        raise ValueError("Check the start and duration in seconds")
    with _open(path) as reader:
        connections = _topic(reader, topic, _IMAGES)

        def records():
            return reader.messages(connections=connections)

        if start == 0 and duration is None:
            eligible = range(sum(c.msgcount for c in connections))
        else:
            first = None
            eligible = []
            for i, (c, _, raw) in enumerate(records()):
                stamp = _stamp(reader.deserialize(raw, c.msgtype))
                if first is None:
                    first = stamp
                if stamp - first >= round(start * 1e9) and (
                    duration is None or stamp - first < round((start + duration) * 1e9)
                ):
                    eligible.append(i)
        if not len(eligible):
            raise ValueError("No frames inside the requested interval")
        chosen = {
            eligible[i]
            for i in np.rint(np.linspace(0, len(eligible) - 1, min(maximum, len(eligible)))).astype(
                int
            )
        }
        for i, (c, _, raw) in enumerate(records()):
            if i in chosen:
                msg = reader.deserialize(raw, c.msgtype)
                yield f"{i}-{_stamp(msg)}", _decode(msg)
                chosen.remove(i)
                if not chosen:
                    break
