import numpy as np

from sync_grip_flow.motion.state_motion import compute_state_motion_strength


def test_state_motion_default_uses_full_state_norm():
    states = np.array([[0, 0], [1, 0], [2, 0], [2, 2]], dtype=float)

    motion = compute_state_motion_strength(states)

    np.testing.assert_allclose(motion, np.array([1, 1, 2], dtype=float))
