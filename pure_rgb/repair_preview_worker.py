"""A live worker's reusable bridge to the installed PURE Neg screen-size healer."""

from collections import OrderedDict
import json
from pathlib import Path
import socket
import struct
import subprocess

import numpy as np


MAX_PREVIEW_PIXELS = 4_194_304  # Larger grids use PURE Neg's tiled healLarge path.


class RepairPreviewWorker:
    """Owned by one serial live-preview session; child starts on the first repair."""

    def __init__(self):
        self.process = None
        self.connection = None
        self.backend_stamp = None
        self.mapped_mask = None
        self.patches = OrderedDict()

    def close(self):
        self.patches.clear()
        self.release_session()

    def release_session(self):
        """Release raster state and transport, preserving only verified sparse patches."""
        self.mapped_mask = None
        self.backend_stamp = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process = None

    def _connect(self, root, backend_stamp):
        if self.process is not None and self.backend_stamp == backend_stamp:
            # Use the same verified fallback whether EOF arrives during the
            # next transfer or the old child already exited between frames.
            if self.process.poll() is not None:
                raise ConnectionError("除尘预览进程已退出")
            return
        if self.process is not None:
            self.close()
        connection, child = socket.socketpair()
        try:
            argv = [str(root / "runtime/node"), str(Path(__file__).with_name("repair_replay.cjs")),
                    "--preview-fd", str(child.fileno())]
            self.process = subprocess.Popen(argv, cwd=root, pass_fds=(child.fileno(),),
                                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL)
        except BaseException:
            connection.close()
            raise
        finally:
            child.close()
        connection.settimeout(0.02)
        self.connection = connection
        self.backend_stamp = backend_stamp

    def _transfer(self, buffer, *, receive, checkpoint):
        data = memoryview(buffer).cast("B")
        operation = self.connection.recv_into if receive else self.connection.send
        while data:
            if checkpoint is not None:
                checkpoint()
            try:
                size = operation(data)
            except socket.timeout:
                continue
            if not size:
                raise ConnectionError("除尘预览进程已退出")
            data = data[size:]

    def heal(self, root, backend_stamp, pixels, mask, checkpoint):
        """Return a freshly healed full grid. ICC stays with its owner in Python."""
        height, width = mask.shape
        try:
            self._connect(root, backend_stamp)
            self._transfer(struct.pack("<II", width, height), receive=False, checkpoint=checkpoint)
            self._transfer(np.ascontiguousarray(pixels), receive=False, checkpoint=checkpoint)
            self._transfer(np.ascontiguousarray(mask), receive=False, checkpoint=checkpoint)
            header = bytearray(4)
            self._transfer(header, receive=True, checkpoint=checkpoint)
            size, = struct.unpack("<I", header)
            if not 0 < size <= 65536:
                raise ConnectionError("除尘预览返回数据长度无效")
            metadata = bytearray(size)
            self._transfer(metadata, receive=True, checkpoint=checkpoint)
            result = json.loads(metadata)
            if (not isinstance(result, dict) or result.get("algorithm") != "PURE Neg heal"
                    or result.get("detector_calls") != 0 or not isinstance(result.get("healed"), dict)):
                raise ConnectionError("除尘预览返回状态无效")
            actual = np.empty(pixels.shape, dtype=pixels.dtype)
            self._transfer(actual, receive=True, checkpoint=checkpoint)
            return actual, result
        except BaseException:
            # A partial request or cancelled healer cannot serve the next frame.
            self.release_session()
            raise
