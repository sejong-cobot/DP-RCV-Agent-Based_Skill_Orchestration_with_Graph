"""Bounded, latest-only sensor transport; never blocks the physics controller.

Linux memfd keeps the transient RGB-D buffer in RAM without a queue or disk
archive. A nonblocking file lock excludes torn frames across the two processes.
The reader owns its returned arrays. No scene identities or geometry can pass
this explicitly checked observation schema.
"""
import fcntl
import json
import math
import mmap
import os
import re
import secrets
import struct

import numpy as np

HEADER = struct.Struct('<QQQ')
DATA_OFFSET = 16384
CAPACITY = 64 * 1024 * 1024
OBSERVATION_FIELDS = {'cameras', 'joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s'}
CAMERA_FIELDS = {'rgb', 'depth', 'intrinsics', 'camera_to_base'}


def _metadata_and_arrays(observation, object_id):
    if not isinstance(object_id, str) or not object_id or len(object_id) > 256:
        raise ValueError('A bounded policy object lifetime ID is required')
    if set(observation) != OBSERVATION_FIELDS or set(observation['cameras']) != {'source', 'target'}:
        raise ValueError('Only the commissioned RGB-D/encoder/vacuum observation is allowed')
    stamp = float(observation['timestamp_s'])
    if not math.isfinite(stamp) or stamp < 0 or type(observation['vacuum_ok']) is not bool:
        raise ValueError('Finite sensor timestamp and boolean vacuum feedback required')
    metadata = {'object_id': object_id, 'timestamp_s': stamp, 'vacuum_ok': observation['vacuum_ok'],
                'cameras': {}, 'arrays': []}
    for key in ('joint_positions', 'joint_velocities'):
        value = np.asarray(observation[key], dtype=float)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError('Six finite measured encoder values required')
        metadata[key] = value.tolist()
    arrays = []
    offset = 0
    for camera_id in ('source', 'target'):
        frame = observation['cameras'][camera_id]
        if set(frame) != CAMERA_FIELDS:
            raise ValueError('Only RGB-D and camera calibration are allowed')
        rgb = np.asarray(frame['rgb'])
        depth = np.asarray(frame['depth'])
        if (rgb.dtype != np.uint8 or depth.dtype not in (np.dtype('float32'), np.dtype('float64'))
                or depth.ndim != 2 or min(depth.shape) <= 0 or rgb.shape != (*depth.shape, 3)):
            raise ValueError('Registered uint8 RGB and floating point depth are required')
        calibration = {}
        for key, shape in [('intrinsics', (3, 3)), ('camera_to_base', (4, 4))]:
            value = np.asarray(frame[key], dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Finite camera calibration required')
            calibration[key] = value.tolist()
        k = np.asarray(calibration['intrinsics'])
        t = np.asarray(calibration['camera_to_base'])
        if (k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1., atol=1e-5)):
            raise ValueError('Metric intrinsics and rigid camera calibration required')
        metadata['cameras'][camera_id] = calibration
        for name, array in [('rgb', rgb), ('depth', depth)]:
            array = np.ascontiguousarray(array)
            metadata['arrays'].append({'camera': camera_id, 'name': name, 'offset': offset,
                                       'shape': list(array.shape), 'dtype': array.dtype.str,
                                       'nbytes': array.nbytes})
            arrays.append(array)
            offset += array.nbytes
    return metadata, arrays, offset


class LatestRGBDWriter:
    def __init__(self):
        self.fd = os.memfd_create('gap-latest-rgbd', os.MFD_CLOEXEC)
        os.ftruncate(self.fd, CAPACITY)
        self.mapping = mmap.mmap(self.fd, CAPACITY)
        self.sequence = 0
        self.last_timestamp = -1.
        self.descriptor = {'kind': 'latest_rgbd_memfd_v1', 'capacity': CAPACITY,
                           'path': f'/proc/{os.getpid()}/fd/{self.fd}', 'token': secrets.token_hex(16)}

    def publish(self, observation, *, object_id):
        metadata, arrays, data_bytes = _metadata_and_arrays(observation, object_id)
        metadata['token'] = self.descriptor['token']
        header = json.dumps(metadata, separators=(',', ':'), allow_nan=False).encode()
        if len(header) + HEADER.size > DATA_OFFSET or DATA_OFFSET + data_bytes > CAPACITY:
            raise ValueError('Observation exceeds bounded transport capacity')
        if metadata['timestamp_s'] <= self.last_timestamp:
            return False
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        try:
            for item, array in zip(metadata['arrays'], arrays, strict=True):
                target = np.ndarray(array.shape, dtype=array.dtype, buffer=self.mapping,
                                    offset=DATA_OFFSET + item['offset'])
                target[:] = array
                del target
            self.mapping[HEADER.size:HEADER.size + len(header)] = header
            self.sequence += 1
            self.mapping[:HEADER.size] = HEADER.pack(self.sequence, len(header), data_bytes)
            self.last_timestamp = metadata['timestamp_s']
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        return True

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
            os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class LatestRGBDReader:
    def __init__(self, descriptor):
        if (descriptor.get('kind') != 'latest_rgbd_memfd_v1' or descriptor.get('capacity') != CAPACITY
                or re.fullmatch(r'/proc/[0-9]+/fd/[0-9]+', descriptor.get('path', '')) is None):
            raise ValueError('Invalid latest RGB-D descriptor')
        self.token = descriptor['token']
        self.fd = os.open(descriptor['path'], os.O_RDONLY)
        self.mapping = mmap.mmap(self.fd, CAPACITY, access=mmap.ACCESS_READ)

    def read_latest(self, *, after_sequence=0):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            sequence, header_bytes, data_bytes = HEADER.unpack(self.mapping[:HEADER.size])
            if sequence <= after_sequence:
                return None
            if not 0 < header_bytes <= DATA_OFFSET - HEADER.size or data_bytes > CAPACITY - DATA_OFFSET:
                raise ValueError('Malformed RGB-D transport header')
            metadata = json.loads(self.mapping[HEADER.size:HEADER.size + header_bytes])
            if metadata['token'] != self.token:
                raise ValueError('RGB-D descriptor belongs to another stream')
            frames = {name: {k: np.asarray(v, dtype=float) for k, v in calibration.items()}
                      for name, calibration in metadata['cameras'].items()}
            expected_offset = 0
            if [(x['camera'], x['name']) for x in metadata['arrays']] != [
                    (camera, name) for camera in ('source', 'target') for name in ('rgb', 'depth')]:
                raise ValueError('Malformed RGB-D array order')
            for item in metadata['arrays']:
                dtype = np.dtype(item['dtype'])
                shape = tuple(item['shape'])
                nbytes = math.prod(shape) * dtype.itemsize
                if (dtype not in (np.dtype('uint8'), np.dtype('float32'), np.dtype('float64'))
                        or not shape or any(type(n) is not int or n <= 0 for n in shape)
                        or nbytes != item['nbytes'] or item['offset'] != expected_offset
                        or expected_offset + nbytes > data_bytes):
                    raise ValueError('Malformed bounded RGB-D array')
                frames[item['camera']][item['name']] = np.ndarray(
                    shape, dtype=dtype, buffer=self.mapping, offset=DATA_OFFSET + expected_offset).copy()
                expected_offset += nbytes
            if expected_offset != data_bytes:
                raise ValueError('RGB-D payload length mismatch')
            observation = {'cameras': frames, 'timestamp_s': metadata['timestamp_s'],
                           'vacuum_ok': metadata['vacuum_ok'],
                           **{key: np.asarray(metadata[key], dtype=float)
                              for key in ('joint_positions', 'joint_velocities')}}
            _metadata_and_arrays(observation, metadata['object_id'])
            return {'sequence': sequence, 'object_id': metadata['object_id'], 'observation': observation}
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def close(self):
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None
            os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
