"""Vectorized forward kinematics of one URDF chain (fixed and revolute joints only).

Used by preview for the per-sample tilt check and to thin approach/retract knots
offline without thousands of /compute_fk calls. Preview checks it against MoveIt FK
before trusting it.
"""
import xml.etree.ElementTree as ET

import numpy as np


def _rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _floats(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


class ChainFK:
    """FK from base_link to tip_link for joint rows ordered as joint_names."""

    def __init__(self, urdf_xml, base_link, tip_link, joint_names):
        model = ET.fromstring(urdf_xml)
        by_child = {joint.find("child").get("link"): joint for joint in model.findall("joint")}
        chain, link = [], tip_link
        while link != base_link:
            joint = by_child.get(link)
            if joint is None:
                raise ValueError(f"No URDF chain from {base_link} to {tip_link}")
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.steps = []
        for joint in reversed(chain):
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, :3] = _rpy_matrix(*_floats(origin.get("rpy"), [0, 0, 0]))
                transform[:3, 3] = _floats(origin.get("xyz"), [0, 0, 0])
            kind = joint.get("type")
            if kind == "fixed":
                self.steps.append((transform, None, None))
            elif kind in ("revolute", "continuous"):
                axis_node = joint.find("axis")
                axis = _floats(axis_node.get("xyz") if axis_node is not None else None, [1, 0, 0])
                axis = axis / np.linalg.norm(axis)
                name = joint.get("name")
                if name not in joint_names:
                    raise ValueError(f"Chain joint {name} is not in the trajectory joints")
                self.steps.append((transform, axis, list(joint_names).index(name)))
            else:
                raise ValueError(f"Unsupported chain joint type {kind}")

    def frames(self, joint_rows):
        """Return (positions (n,3), rotations (n,3,3)) of tip_link in base_link."""
        q = np.atleast_2d(np.asarray(joint_rows, dtype=float))
        rotation = np.broadcast_to(np.eye(3), (len(q), 3, 3)).copy()
        position = np.zeros((len(q), 3))
        for transform, axis, column in self.steps:
            position = position + rotation @ transform[:3, 3]
            rotation = rotation @ transform[:3, :3]
            if axis is not None:
                angle = q[:, column]
                k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                turn = (np.eye(3) + np.sin(angle)[:, None, None] * k
                        + (1 - np.cos(angle))[:, None, None] * (k @ k))
                rotation = rotation @ turn
        return position, rotation

    def positions(self, joint_rows):
        return self.frames(joint_rows)[0]


def rotation_quaternions(rotations):
    """(n,4) x,y,z,w of rotation matrices, signed by Eigen's rule like MoveIt /compute_fk."""
    out = []
    for m in np.asarray(rotations, dtype=float).reshape(-1, 3, 3):
        q = np.zeros(4)
        t = np.trace(m)
        if t > 0:
            t = np.sqrt(t + 1.0)
            q[3] = 0.5 * t
            t = 0.5 / t
            q[:3] = (m[2, 1] - m[1, 2]) * t, (m[0, 2] - m[2, 0]) * t, (m[1, 0] - m[0, 1]) * t
        else:
            i = 0
            if m[1, 1] > m[0, 0]:
                i = 1
            if m[2, 2] > m[i, i]:
                i = 2
            j, k = (i + 1) % 3, (i + 2) % 3
            t = np.sqrt(m[i, i] - m[j, j] - m[k, k] + 1.0)
            q[i] = 0.5 * t
            t = 0.5 / t
            q[3] = (m[k, j] - m[j, k]) * t
            q[j] = (m[j, i] + m[i, j]) * t
            q[k] = (m[k, i] + m[i, k]) * t
        out.append(q)
    return np.array(out).reshape(-1, 4)
