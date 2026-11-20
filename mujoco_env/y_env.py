import sys
import random
import numpy as np
import xml.etree.ElementTree as ET
from mujoco_env.mujoco_parser import MuJoCoParserClass
from mujoco_env.utils import prettify, sample_xyzs, rotation_matrix, add_title_to_img
from mujoco_env.ik import solve_ik
from mujoco_env.transforms import rpy2r, r2rpy
import os
import copy
import glfw

class SimpleEnv:
    IK_STALL_ITERATIONS = None
    IK_ERROR_THRESHOLD = 1e-2
    IK_DAMPING = 1e-2
    TELEOP_TRANSLATION_STEP = 0.007  # metres per 20 Hz keyboard command
    # ---- robot hooks -----------------------------------------------------
    # Everything the environment hardcodes about the robot lives here so that
    # other arms can subclass (see mujoco_env/y_env_piper.py for the Piper X).
    # The arm is assumed to use joints 'joint1'..'joint6' with position
    # actuators, followed by the gripper actuator(s) in ctrl order.
    OBJECT_BODY = 'body_obj_mug_5'  # task object; subclasses may replace it
    N_GRIPPER_CTRL = 4          # gripper entries appended to self.q (one per actuator)
    GRIPPER_JOINT = 'rh_r1'     # joint read for the binary gripper state / success check
    GRIPPER_CLOSED_TH = 0.5     # qpos above this -> binary 'closed' in the state vector
    GRIPPER_OPEN_TH = 0.1       # qpos below this -> gripper open enough for success
    IK_SEED = np.deg2rad([0, 0, 0, 0, 0, 0])       # IK seed for the reset/home pose
    HOME_P = np.array([0.3, 0.0, 1.0])             # home tcp target
    HOME_R = rpy2r(np.deg2rad([90, -0., 90]))      # home tcp orientation

    def _gripper_ctrl(self, g):
        """action[-1] (0=open, 1=closed) -> one ctrl value per gripper actuator."""
        gripper_cmd = np.array([g] * 4)
        gripper_cmd[[1, 3]] *= 0.8
        return gripper_cmd

    def _gripper_binary(self, qpos):
        """gripper joint qpos -> 0.0 (open) / 1.0 (closed) for the state vector."""
        return 1.0 if qpos[0] > self.GRIPPER_CLOSED_TH else 0.0

    def _gripper_is_open(self, qpos):
        return bool(np.all(qpos < self.GRIPPER_OPEN_TH))

    def commanded_gripper(self):
        """Normalized commanded gripper (0=open .. 1=closed) for action[-1]."""
        return float(self.q[6])
    # ----------------------------------------------------------------------

    def __init__(self,
                 xml_path,
                action_type='eef_pose', 
                state_type='joint_angle',
                seed = None):
        """
        args:
            xml_path: str, path to the xml file
            action_type: str, type of action space, 'eef_pose','delta_joint_angle' or 'joint_angle'
            state_type: str, type of state space, 'joint_angle' or 'ee_pose'
            seed: int, seed for random number generator
        """
        # Load the xml file
        self.env = MuJoCoParserClass(name='Tabletop',rel_xml_path=xml_path)
        self.action_type = action_type
        self.state_type = state_type

        self.joint_names = ['joint1',
                    'joint2',
                    'joint3',
                    'joint4',
                    'joint5',
                    'joint6',]
        # Fail before creating GPU/window resources if task code and scene differ.
        available = self.env.get_body_names(prefix='body_obj_')
        missing = [name for name in (self.OBJECT_BODY, 'body_obj_plate_11')
                   if name not in available]
        if missing:
            raise ValueError(f'{type(self).__name__}: task/scene mismatch; missing {missing}, '
                             f'available task objects are {available}. '
                             'Use matching environment code and scene XML.')
        try:
            self.init_viewer()
            self.reset(seed)
        except BaseException as error:
            # Constructor failures do not reach collect()'s finally block.
            if getattr(self.env, 'viewer', None) is not None:
                try:
                    self.env.close_viewer()
                except Exception as cleanup_error:
                    error.add_note(f'Viewer cleanup also failed: {type(cleanup_error).__name__}')
            raise

    def init_viewer(self):
        '''
        Initialize the viewer
        '''
        self.env.reset()
        width, height = getattr(self, 'VIEWER_SIZE', (1400, 1000))
        self.env.init_viewer(
            width             = width,
            height            = height,
            title             = getattr(self, 'VIEWER_TITLE', None),
            distance          = 2.0,
            elevation         = -30, 
            transparent       = False,
            black_sky         = True,
            use_rgb_overlay = False,
            loc_rgb_overlay = 'top right',
        )
    def reset(self, seed = None):
        '''
        Reset the environment
        Move the robot to a initial position, set the object positions based on the seed
        '''
        if seed is not None or not hasattr(self, 'rng'):
            self.rng = np.random.default_rng(seed)
        self.env.reset(step=False)
        q_init = self.IK_SEED
        q_zero,ik_err_stack,ik_info = solve_ik(
            env = self.env,
            joint_names_for_ik = self.joint_names,
            body_name_trgt     = 'tcp_link',
            q_init       = q_init, # ik from the robot's home seed
            p_trgt       = self.HOME_P,
            R_trgt       = self.HOME_R,
            ik_err_th    = self.IK_ERROR_THRESHOLD,
            ik_eps       = self.IK_DAMPING,
        )
        self.env.forward(q=q_zero,joint_names=self.joint_names,increase_tick=False)

        # Set object positions
        obj_names = self.env.get_body_names(prefix='body_obj_')
        n_obj = len(obj_names)
        obj_xyzs = sample_xyzs(
            n_obj,
            x_range   = [+0.24,+0.4],
            y_range   = [-0.2,+0.2],
            z_range   = [0.82,0.82],
            min_dist  = 0.2,
            xy_margin = 0.0,
            rng = self.rng
        )
        for obj_idx in range(n_obj):
            self.env.set_p_base_body(body_name=obj_names[obj_idx],p=obj_xyzs[obj_idx,:])
            self.env.set_R_base_body(body_name=obj_names[obj_idx],R=np.eye(3,3))
        self.env.forward(increase_tick=False)

        # Set the initial pose of the robot (gripper commanded open)
        self.compute_q = q_zero.copy()
        self.last_q = copy.deepcopy(q_zero)
        self.q = np.concatenate([q_zero, self._gripper_ctrl(0.0)])
        for name in self.env.joint_names:
            if name and name.startswith(('gripper_joint', 'rh_')):
                value = self._gripper_ctrl(0.0)[0]
                if name == 'gripper_joint2':
                    value = -value
                self.env.forward(q=np.array([value]), joint_names=[name], increase_tick=False)
        self.p0, self.R0 = self.env.get_pR_body(body_name='tcp_link')
        mug_init_pose, plate_init_pose = self.get_obj_pose()
        self.obj_init_pose = np.concatenate([mug_init_pose, plate_init_pose],dtype=np.float32)
        for _ in range(100):
            self.step_env()
        print("DONE INITIALIZATION")
        mug_init_pose, plate_init_pose = self.get_obj_pose()
        self.obj_init_pose = np.concatenate([mug_init_pose, plate_init_pose], dtype=np.float32)
        self.gripper_state = False
        self.past_chars = []

    def step(self, action):
        '''
        Take a step in the environment
        args:
            action: np.array of shape (7,), action to take
        returns:
            state: np.array, state of the environment after taking the action
                - ee_pose: [px,py,pz,r,p,y]
                - joint_angle: [j1,j2,j3,j4,j5,j6]

        '''
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Expected a finite action of shape (7,)')
        if self.action_type == 'eef_pose':
            q = self.env.get_qpos_joints(joint_names=self.joint_names)
            self.p0 += action[:3]
            self.R0 = self.R0.dot(rpy2r(action[3:6]))
            q ,ik_err_stack,ik_info = solve_ik(
                env                = self.env,
                joint_names_for_ik = self.joint_names,
                body_name_trgt     = 'tcp_link',
                q_init             = q,
                p_trgt             = self.p0,
                R_trgt             = self.R0,
                max_ik_tick        = 50,
                stall_iterations   = self.IK_STALL_ITERATIONS,
                ik_stepsize        = 1.0,
                ik_eps             = self.IK_DAMPING,
                ik_err_th          = self.IK_ERROR_THRESHOLD,
                ik_th              = np.radians(5.0),
                render             = False,
                verbose_warning    = False,
            )
        elif self.action_type == 'delta_joint_angle':
            q = action[:-1] + self.q[:6]
        elif self.action_type == 'joint_angle':
            q = action[:-1]
        else:
            raise ValueError('action_type not recognized')
        
        ranges = self.env.model.jnt_range[:6]
        q = np.clip(q, ranges[:, 0], ranges[:, 1])
        gripper_cmd = self._gripper_ctrl(np.clip(action[-1], 0.0, 1.0))
        self.compute_q = q
        q = np.concatenate([q, gripper_cmd])

        self.q = q
        if self.state_type == 'joint_angle':
            return self.get_joint_state()
        elif self.state_type == 'ee_pose':
            return self.get_ee_pose()
        elif self.state_type == 'delta_q' or self.action_type == 'delta_joint_angle':
            dq =  self.get_delta_q()
            return dq
        else:
            raise ValueError('state_type not recognized')

    def step_env(self, nstep=1):
        """Advance fixed-command physics in one native call; preserve tick count."""
        nstep = int(nstep)
        if nstep < 1:
            raise ValueError('nstep must be positive')
        self.env.step(self.q, nstep=nstep)
        self.env.tick += nstep - 1

    def grab_image(self):
        '''
        grab images from the environment
        returns:
            rgb_agent: np.array, rgb image from the agent's view
            rgb_ego: np.array, rgb image from the egocentric
        '''
        self.rgb_agent = self.env.get_fixed_cam_rgb(
            cam_name='agentview')
        self.rgb_ego = self.env.get_fixed_cam_rgb(
            cam_name='egocentric')
        # self.rgb_top = self.env.get_fixed_cam_rgbd_pcd(
        #     cam_name='topview')
        self.rgb_side = (self.env.get_fixed_cam_rgb(cam_name='sideview')
                         if getattr(self, 'show_side_view', True) else None)
        return self.rgb_agent, self.rgb_ego
        

    def render(self, teleop=False):
        '''
        Render the environment
        '''
        self.env.plot_time()
        viewer = self.env.viewer
        if getattr(viewer, '_async_preview', None) is not None:
            viewer.plot_rgb_overlay(self.rgb_agent, loc='top right')
            viewer.plot_rgb_overlay(self.rgb_ego, loc='bottom right')
            viewer._async_titles = {'top right': 'Agent View', 'bottom right': 'Egocentric View'}
            if teleop:
                if self.rgb_side is not None:
                    viewer.plot_rgb_overlay(self.rgb_side, loc='top left')
                    viewer._async_titles['top left'] = 'Side View'
                viewer.add_overlay(text1='Key Pressed', text2=str(self.env.get_key_pressed_list()))
                viewer.add_overlay(text1='Key Repeated', text2=str(self.env.get_key_repeated_list()))
            self.env.render()
            return
        p_current, R_current = self.env.get_pR_body(body_name='tcp_link')
        R_current = R_current @ np.array([[1,0,0],[0,0,1],[0,1,0 ]])
        self.env.plot_sphere(p=p_current, r=0.02, rgba=[0.95,0.05,0.05,0.5])
        self.env.plot_capsule(p=p_current, R=R_current, r=0.01, h=0.2, rgba=[0.05,0.95,0.05,0.5])
        rgb_egocentric_view = add_title_to_img(self.rgb_ego,text='Egocentric View',shape=(640,480))
        rgb_agent_view = add_title_to_img(self.rgb_agent,text='Agent View',shape=(640,480))
        
        self.env.viewer_rgb_overlay(rgb_agent_view,loc='top right')
        self.env.viewer_rgb_overlay(rgb_egocentric_view,loc='bottom right')
        if teleop:
            if self.rgb_side is not None:
                rgb_side_view = add_title_to_img(self.rgb_side,text='Side View',shape=(640,480))
                self.env.viewer_rgb_overlay(rgb_side_view, loc='top left')
            self.env.viewer_text_overlay(text1='Key Pressed',text2='%s'%(self.env.get_key_pressed_list()))
            self.env.viewer_text_overlay(text1='Key Repeated',text2='%s'%(self.env.get_key_repeated_list()))
        self.env.render()

    def get_joint_state(self):
        '''
        Get the joint state of the robot
        returns:
            q: np.array, joint angles of the robot + gripper state (0 for open, 1 for closed)
            [j1,j2,j3,j4,j5,j6,gripper]
        '''
        qpos = self.env.get_qpos_joints(joint_names=self.joint_names)
        gripper = self.env.get_qpos_joint(self.GRIPPER_JOINT)
        gripper_cmd = self._gripper_binary(gripper)
        return np.concatenate([qpos, [gripper_cmd]],dtype=np.float32)
    
    def teleop_robot(self):
        '''
        Teleoperate the robot using keyboard
        returns:
            action: np.array, action to take
            done: bool, True if the user wants to reset the teleoperation
        
        Keys:
            ---------     -----------------------
               w       ->        backward
            s  a  d        left   forward   right
            ---------      -----------------------
            In x, y plane

            ---------
            R: Moving Up
            F: Moving Down
            ---------
            In z axis

            ---------
            Q: Tilt left
            E: Tilt right
            UP: Look Upward
            Down: Look Donward
            Right: Turn right
            Left: Turn left
            ---------
            For rotation

            ---------
            z: reset
            SPACEBAR: gripper open/close
            ---------   


        '''
        # char = self.env.get_key_pressed()
        dpos = np.zeros(3)
        drot = np.eye(3)
        if self.env.is_key_pressed_repeat(key=glfw.KEY_S):
            dpos += np.array([self.TELEOP_TRANSLATION_STEP,0.0,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_W):
            dpos += np.array([-self.TELEOP_TRANSLATION_STEP,0.0,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_A):
            dpos += np.array([0.0,-self.TELEOP_TRANSLATION_STEP,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_D):
            dpos += np.array([0.0,self.TELEOP_TRANSLATION_STEP,0.0])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_R):
            dpos += np.array([0.0,0.0,self.TELEOP_TRANSLATION_STEP])
        if self.env.is_key_pressed_repeat(key=glfw.KEY_F):
            dpos += np.array([0.0,0.0,-self.TELEOP_TRANSLATION_STEP])
        if  self.env.is_key_pressed_repeat(key=glfw.KEY_LEFT):
            drot = rotation_matrix(angle=0.1 * 0.3, direction=[0.0, 1.0, 0.0])[:3, :3]
        if  self.env.is_key_pressed_repeat(key=glfw.KEY_RIGHT):
            drot = rotation_matrix(angle=-0.1 * 0.3, direction=[0.0, 1.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_DOWN):
            drot = rotation_matrix(angle=0.1 * 0.3, direction=[1.0, 0.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_UP):
            drot = rotation_matrix(angle=-0.1 * 0.3, direction=[1.0, 0.0, 0.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_Q):
            drot = rotation_matrix(angle=0.1 * 0.3, direction=[0.0, 0.0, 1.0])[:3, :3]
        if self.env.is_key_pressed_repeat(key=glfw.KEY_E):
            drot = rotation_matrix(angle=-0.1 * 0.3, direction=[0.0, 0.0, 1.0])[:3, :3]
        if self.env.is_key_pressed_once(key=glfw.KEY_Z):
            return np.zeros(7, dtype=np.float32), True
        if self.env.is_key_pressed_once(key=glfw.KEY_SPACE):
            self.gripper_state =  not  self.gripper_state
        drot = r2rpy(drot)
        action = np.concatenate([dpos, drot, np.array([self.gripper_state],dtype=np.float32)],dtype=np.float32)
        return action, False
    
    def get_delta_q(self):
        '''
        Get the delta joint angles of the robot
        returns:
            delta: np.array, delta joint angles of the robot + gripper state (0 for open, 1 for closed)
            [dj1,dj2,dj3,dj4,dj5,dj6,gripper]
        '''
        delta = self.compute_q - self.last_q
        self.last_q = copy.deepcopy(self.compute_q)
        gripper = self.env.get_qpos_joint(self.GRIPPER_JOINT)
        gripper_cmd = self._gripper_binary(gripper)
        return np.concatenate([delta, [gripper_cmd]],dtype=np.float32)

    def check_success(self):
        '''
        ['body_obj_mug_5', 'body_obj_plate_11']
        Check if the mug is placed on the plate
        + Gripper should be open and move upward above 0.9
        '''
        p_mug = self.env.get_p_body('body_obj_mug_5')
        p_plate = self.env.get_p_body('body_obj_plate_11')
        if np.linalg.norm(p_mug[:2] - p_plate[:2]) < 0.1 and np.linalg.norm(p_mug[2] - p_plate[2]) < 0.6 and self._gripper_is_open(self.env.get_qpos_joint(self.GRIPPER_JOINT)):
            p = self.env.get_p_body('tcp_link')[2]
            if p > 0.9:
                return True
        return False
    
    def get_obj_pose(self):
        """Task object and plate world positions, in dataset obj_init order."""
        return (self.env.get_p_body(self.OBJECT_BODY),
                self.env.get_p_body('body_obj_plate_11'))

    def set_obj_pose(self, p_object, p_plate):
        """Restore both task objects and clear their free-joint velocities."""
        for name, position in ((self.OBJECT_BODY, p_object),
                               ('body_obj_plate_11', p_plate)):
            self.env.set_p_base_body(body_name=name, p=position)
            self.env.set_R_base_body(body_name=name, R=np.eye(3))
            joint = int(self.env.model.body(name).jntadr[0])
            dof = int(self.env.model.jnt_dofadr[joint])
            self.env.data.qvel[dof:dof+6] = 0
        self.env.forward(increase_tick=False)
        self.obj_init_pose = np.concatenate([p_object, p_plate], dtype=np.float32)


    def get_ee_pose(self):
        '''
        get the end effector pose of the robot + gripper state
        '''
        p, R = self.env.get_pR_body(body_name='tcp_link')
        rpy = r2rpy(R)
        return np.concatenate([p, rpy],dtype=np.float32)