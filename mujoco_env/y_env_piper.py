"""AgileX Piper X environment (6-DOF arm + AGX parallel gripper).

Subclasses the OMY environment (mujoco_env/y_env.SimpleEnv); only the
robot-specific hooks differ:

  - the gripper has ONE actuator (the two fingers are coupled by an
    <equality> constraint in asset/piper_x/piper_x.xml), so self.q is
    [6 arm joints, 1 gripper stroke] and the stroke is in metres:
    0 = fingers together (closed), GRIPPER_STROKE = 0.05 m = fully open;
  - the home pose points the gripper vertically down, with TCP at
    [0.3, 0.0, 0.97] m and RPY [180, 0, 180] degrees. The lower height
    avoids the joint limit reached by this orientation at z=1.0 m.
"""
import numpy as np

from mujoco_env.transforms import rpy2r
from mujoco_env.y_env import SimpleEnv


class PiperXEnv(SimpleEnv):
    OBJECT_BODY = 'body_obj_apple'
    TASK_DESCRIPTION = 'Put the apple on the plate'
    VIEWER_TITLE = 'PiperX - low-latency stop-hold'
    VIEWER_SIZE = (1120, 800)
    IK_STALL_ITERATIONS = 6
    IK_ERROR_THRESHOLD = 1e-4
    IK_DAMPING = 1e-3
    # Precision collection speed: reduces the small rebound when releasing a key.
    TELEOP_TRANSLATION_STEP = 0.0035
    GRIPPER_STROKE = 0.05        # gripper_joint1 range in metres (0=closed, 0.05=open)

    N_GRIPPER_CTRL = 1           # single actuator; gripper_joint2 follows via <equality>
    GRIPPER_JOINT = 'gripper_joint1'
    GRIPPER_CLOSED_TH = 0.02     # qpos below this -> closed (0 m = fingers together)
    GRIPPER_OPEN_TH = 0.03       # qpos above this -> open enough for check_success

    IK_SEED = np.array([1.5936215193935685e-16, 1.5296189290766313, -1.2975466449527626, 1.4258171118114198, 1.0702344948152884e-16, 4.859725439680656e-16])  # matches the 'home' keyframe
    HOME_P = np.array([0.3, 0.0, 0.97])
    HOME_R = rpy2r(np.deg2rad([180, 0, 180]))

    def _gripper_ctrl(self, g):
        # action[-1]: 0=open, 1=closed  ->  ctrl in metres: 0.05=open, 0=closed
        return np.array([(1.0 - float(g)) * self.GRIPPER_STROKE])

    def _gripper_binary(self, qpos):
        return 1.0 if qpos[0] < self.GRIPPER_CLOSED_TH else 0.0

    def _gripper_is_open(self, qpos):
        return bool(np.all(qpos > self.GRIPPER_OPEN_TH))

    def commanded_gripper(self):
        # self.q[6] is the actuator ctrl in metres; normalize to 0=open..1=closed
        return float(1.0 - self.q[6] / self.GRIPPER_STROKE)


    def check_success(self):
        """Apple is supported inside the plate, settled, and released.

        Apples may rotate naturally: unlike the old cup task, no upright
        orientation is required. Real apple/plate contact prevents a hovering
        apple or an apple lying beside the plate from being saved as success.
        """
        model, data = self.env.model, self.env.data
        apple = model.body(self.OBJECT_BODY).id
        plate = model.body('body_obj_plate_11').id
        top = data.site_xpos[model.site('top_site_plate_11').id]
        center = data.xipos[apple]
        tcp = self.env.get_p_body('tcp_link')
        dof = int(model.jnt_dofadr[model.body(apple).jntadr[0]])
        # Collision geometry can be on a child body (the existing plate is).
        def belongs_to(geom, root):
            body = int(model.geom_bodyid[geom])
            while body and body != root:
                body = int(model.body_parentid[body])
            return body == root
        supported = any(
            contact.dist <= 0.001 and (
                (belongs_to(contact.geom1, apple) and belongs_to(contact.geom2, plate))
                or (belongs_to(contact.geom2, apple) and belongs_to(contact.geom1, plate)))
            for contact in data.contact
        )
        return bool(
            supported
            and np.linalg.norm(center[:2] - data.xpos[plate, :2]) < 0.055
            and 0.015 < center[2] - top[2] < 0.065
            and np.linalg.norm(data.qvel[dof:dof+3]) < 0.03
            and np.linalg.norm(data.qvel[dof+3:dof+6]) < 0.3
            and self.commanded_gripper() < 0.1
            and self._gripper_is_open(self.env.get_qpos_joint(self.GRIPPER_JOINT))
            and tcp[2] > 0.9
            and np.linalg.norm(tcp - center) > 0.12
        )

    def step(self, action):
        if self.action_type != 'eef_pose':
            return super().step(action)
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Expected a finite action of shape (7,)')
        if not np.any(action[:6]):
            # No Cartesian input means hold the last arm command. Keep accepting
            # the gripper command, without resolving IK from a lagging joint state.
            self.q[6:] = self._gripper_ctrl(np.clip(action[6], 0.0, 1.0))
            self.compute_q = self.q[:6].copy()
            if self.state_type == 'joint_angle':
                return self.get_joint_state()
            if self.state_type == 'ee_pose':
                return self.get_ee_pose()
            if self.state_type == 'delta_q':
                return self.get_delta_q()
            raise ValueError('state_type not recognized')
        previous_p, previous_R = self.p0.copy(), self.R0.copy()
        previous_arm = self.q[:6].copy()
        previous_last_q = self.last_q.copy()
        state = super().step(action)  # Also validates the action.
        action = np.asarray(action, dtype=float)
        self.env.store_state()
        try:
            self.env.forward(q=self.q[:6], joint_names=self.joint_names, increase_tick=False)
            p, R = self.env.get_pR_body('tcp_link')
        finally:
            self.env.restore_state()
        self.ik_position_error = float(np.linalg.norm(p - self.p0))
        self.ik_rotation_error = float(np.linalg.norm(R - self.R0))
        no_translation = not np.any(action[:3])
        position_tolerance = 0.003 if no_translation else 0.015
        limited = self.ik_position_error > position_tolerance or self.ik_rotation_error > 0.08
        if limited and no_translation:
            # Rotation must not silently translate the TCP when the requested
            # orientation reaches a joint limit. Reject this arm command and keep
            # the previous pose goal; preserve the new gripper command.
            self.p0, self.R0 = previous_p, previous_R
            self.q[:6] = previous_arm
            self.compute_q = previous_arm.copy()
            if self.state_type == 'delta_q':
                self.last_q = previous_last_q
                state = self.get_delta_q()
        elif limited:
            # Translational teleop retains anti-windup at the workspace boundary.
            self.p0, self.R0 = p.copy(), R.copy()
        self.ik_target_limited = limited
        return state
