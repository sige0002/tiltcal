"""Exercise actual serialization, timestamp selection and image decoding."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tiltcal.bag import frames
from tiltcal.demo import render


@pytest.mark.parametrize("one", [True, False])
def test_bag_roundtrip(tmp_path, one):
    pytest.importorskip("rosbags")
    from rosbags.rosbag1 import Writer as Writer1
    from rosbags.rosbag2 import Writer as Writer2
    from rosbags.typesys import Stores, get_typestore

    source = tmp_path / "generated"
    render(source)
    store = get_typestore(Stores.ROS1_NOETIC if one else Stores.ROS2_HUMBLE)
    t = store.types
    path = tmp_path / ("test.bag" if one else "test")
    serialize = store.serialize_ros1 if one else store.serialize_cdr

    def header(stamp, frame):
        time = t["builtin_interfaces/msg/Time"](*divmod(stamp, 10**9))
        return t["std_msgs/msg/Header"](*([0] if one else []), time, frame)

    with Writer1(path) if one else Writer2(path, version=9) as w:

        def connect(topic, kind):
            return w.add_connection(topic, "sensor_msgs/msg/" + kind, typestore=store)

        def send(conn, stamp, msg):
            w.write(conn, stamp, serialize(msg, conn.msgtype))

        cam = connect("/left", "Image" if one else "CompressedImage")
        files = sorted(Path(source).glob("*.png"))
        start = 1700000000000000000
        for i, file in enumerate(files):
            ts = start + i * 50_000_000
            h = header(ts, "cam")
            im = cv.imread(str(file), cv.IMREAD_GRAYSCALE)
            if one:
                buf = np.pad(im, ((0, 0), (0, 3))).ravel()
                msg = t[cam.msgtype](h, *im.shape, "mono8", 0, im.shape[1] + 3, buf)
            else:
                msg = t[cam.msgtype](h, "png", np.frombuffer(file.read_bytes(), np.uint8))
            send(cam, ts + 15_000_000, msg)
    chosen = list(frames(path, "/left", 5, start=0.1, duration=0.25))
    assert len(chosen) == 5
    for i, (ident, image) in enumerate(chosen, 2):
        assert ident == f"{i}-{start + i * 50_000_000}"
        assert np.array_equal(image, cv.imread(str(files[i]), 0))
    assert len(list(frames(path, "/left"))) == 12
    with pytest.raises(ValueError, match="Available"):
        list(frames(path, "/missing"))
