"""Align each measured observation with the joint command preceding it."""
from collections import deque

import numpy as np


class TemporalJointHistory:
    def __init__(self, length):
        self._length = int(length)
        self.observations = deque(maxlen=self._length)
        self.previous_command = None
        self._frame_bufs = None
        self._state_buf = None
        self._cmd_buf = None

    def observe(self, cameras, joints):
        if self.previous_command is None:
            self.commanded(joints)
        frame_copy = {name: frame.copy() for name, frame in cameras.items()}
        joint_copy = np.asarray(joints, dtype=np.float32).copy()
        cmd_copy = self.previous_command
        item = (frame_copy, joint_copy, cmd_copy)

        if not self.observations:
            self.observations.extend([item] * self._length)
            self._frame_bufs = {
                name: np.broadcast_to(arr, (self._length, *arr.shape)).copy()
                for name, arr in frame_copy.items()
            }
            self._state_buf = np.broadcast_to(joint_copy, (self._length, *joint_copy.shape)).copy()
            self._cmd_buf = np.broadcast_to(cmd_copy, (self._length, *cmd_copy.shape)).copy()
        else:
            self.observations.append(item)
            if self._frame_bufs is not None and self._length > 1:
                for name, buf in self._frame_bufs.items():
                    buf[:-1] = buf[1:]
                    buf[-1] = frame_copy[name]
                self._state_buf[:-1] = self._state_buf[1:]
                self._state_buf[-1] = joint_copy
                self._cmd_buf[:-1] = self._cmd_buf[1:]
                self._cmd_buf[-1] = cmd_copy
            elif self._frame_bufs is not None:
                for name, buf in self._frame_bufs.items():
                    buf[0] = frame_copy[name]
                self._state_buf[0] = joint_copy
                self._cmd_buf[0] = cmd_copy

    def commanded(self, joints):
        self.previous_command = np.asarray(joints, dtype=np.float32).copy()

    def inputs(self):
        if self._frame_bufs is not None and len(self.observations) == self._length:
            return (
                {name: buf.copy() for name, buf in self._frame_bufs.items()},
                {
                    "state_history": self._state_buf.copy(),
                    "command_history": self._cmd_buf.copy(),
                },
            )
        frames, states, commands = zip(*self.observations)
        cameras = {name: np.stack([row[name] for row in frames]) for name in frames[-1]}
        return cameras, {
            "state_history": np.asarray(states, dtype=np.float32),
            "command_history": np.asarray(commands, dtype=np.float32),
        }
