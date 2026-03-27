import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util

class DoublePendulumEnv(gym.Env):
    metadata = {'render.modes': ['human'], "render_fps": 60}

    def __init__(self, reward_type='shaped'):
        super(DoublePendulumEnv, self).__init__()
        self.reward_type = reward_type
        
        # Screen dimensions
        self.screen_width = 800
        self.screen_height = 600
        self.dt = 1.0 / 60.0
        
        # Observation and Action spaces
        inf = np.inf
        # obs: cart pos, cart vel, pole1 angle, pole1 ang_vel, pole2 angle, pole2 ang_vel
        self.observation_space = spaces.Box(
            low=-inf, high=inf, shape=(6,), dtype=np.float32
        )
        # action: force applied to cart
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        self.window = None
        self.clock = None
        self.draw_options = None
        
        # We don't call reset() here anymore, gymnasium handles it

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.space = pymunk.Space()
        self.space.gravity = (0, 900)
        
        # 1. Cart
        mass_cart = 1.0
        size_cart = (50, 30)
        moment_cart = pymunk.moment_for_box(mass_cart, size_cart)
        self.cart_body = pymunk.Body(mass_cart, moment_cart)
        self.cart_body.position = (self.screen_width // 2, self.screen_height // 2)
        self.cart_shape = pymunk.Poly.create_box(self.cart_body, size_cart)
        self.cart_shape.color = (0, 0, 255, 255)
        self.space.add(self.cart_body, self.cart_shape)
        
        # 2. Track
        static_body = self.space.static_body
        groove_start = (0, self.screen_height // 2)
        groove_end = (self.screen_width, self.screen_height // 2)
        self.track_joint = pymunk.GrooveJoint(static_body, self.cart_body, groove_start, groove_end, (0, 0))
        self.space.add(self.track_joint)
        
        # 3. Pole 1
        mass_pole1 = 0.5
        length_pole1 = 100
        radius_pole1 = 5
        moment_pole1 = pymunk.moment_for_segment(mass_pole1, (0, 0), (0, -length_pole1), radius_pole1)
        self.pole1_body = pymunk.Body(mass_pole1, moment_pole1)
        self.pole1_body.position = self.cart_body.position
        self.pole1_shape = pymunk.Segment(self.pole1_body, (0, 0), (0, -length_pole1), radius_pole1)
        self.pole1_shape.color = (0, 255, 0, 255)
        self.pole1_shape.filter = pymunk.ShapeFilter(group=1)
        self.cart_shape.filter = pymunk.ShapeFilter(group=1)
        self.space.add(self.pole1_body, self.pole1_shape)
        
        self.joint1 = pymunk.PivotJoint(self.cart_body, self.pole1_body, self.cart_body.position)
        self.space.add(self.joint1)
        
        # 4. Pole 2
        mass_pole2 = 0.5
        length_pole2 = 100
        radius_pole2 = 5
        moment_pole2 = pymunk.moment_for_segment(mass_pole2, (0, 0), (0, -length_pole2), radius_pole2)
        self.pole2_body = pymunk.Body(mass_pole2, moment_pole2)
        self.pole2_body.position = (self.cart_body.position.x, self.cart_body.position.y - length_pole1)
        self.pole2_shape = pymunk.Segment(self.pole2_body, (0, 0), (0, -length_pole2), radius_pole2)
        self.pole2_shape.color = (255, 0, 0, 255)
        self.pole2_shape.filter = pymunk.ShapeFilter(group=1)
        self.space.add(self.pole2_body, self.pole2_shape)
        
        self.joint2 = pymunk.PivotJoint(self.pole1_body, self.pole2_body, self.pole2_body.position)
        self.space.add(self.joint2)
        
        # Initial unstable perturbations
        self.pole1_body.angle = self.np_random.uniform(-0.05, 0.05)
        self.pole2_body.angle = self.np_random.uniform(-0.05, 0.05)
        
        return self._get_obs(), {}
        
    def _get_obs(self):
        cart_x = self.cart_body.position.x - (self.screen_width / 2)
        cart_vx = self.cart_body.velocity.x
        
        def normalize_angle(angle):
            return (angle + np.pi) % (2 * np.pi) - np.pi
            
        p1_angle = normalize_angle(self.pole1_body.angle)
        p1_omega = self.pole1_body.angular_velocity
        
        p2_angle = normalize_angle(self.pole2_body.angle)
        p2_omega = self.pole2_body.angular_velocity
        
        return np.array([cart_x, cart_vx, p1_angle, p1_omega, p2_angle, p2_omega], dtype=np.float32)
        
    def step(self, action):
        # Action is a force applied to the cart
        force = float(action[0]) * 1000.0
        self.cart_body.apply_force_at_local_point((force, 0), (0, 0))
        
        # Step physics
        self.space.step(self.dt)
        
        obs = self._get_obs()
        cart_x, cart_vx, p1_angle, p1_omega, p2_angle, p2_omega = obs
        
        # Check termination
        out_of_bounds = abs(cart_x) > (self.screen_width / 2.0 - 50)
        p1_fallen = abs(p1_angle) > np.pi / 2
        p2_fallen = abs(p2_angle) > np.pi / 2
        terminated = bool(out_of_bounds or p1_fallen or p2_fallen)
        truncated = False
        
        # Reward Engineering
        baseline_reward = np.cos(p1_angle) + np.cos(p2_angle)
        
        if self.reward_type == 'baseline':
            reward = baseline_reward
        else:
            # Shaped reward
            # Normalize cart_x to approximately [-1, 1] range so the penalty term weight of 0.1 makes sense relative to cosine reward (max 2)
            norm_cart_x = cart_x / (self.screen_width / 2.0)
            
            center_penalty = abs(norm_cart_x) * 0.1
            velocity_penalty = (abs(p1_omega) + abs(p2_omega)) * 0.01
            action_penalty = (float(action[0])**2) * 0.001
            
            reward = baseline_reward - center_penalty - velocity_penalty - action_penalty
            
            if terminated:
                reward -= 10.0 # moderate penalty for failure to encourage survival
        
        return obs, reward, terminated, truncated, {}

    def render(self, mode='human'):
        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.screen_width, self.screen_height))
            self.clock = pygame.time.Clock()
            self.draw_options = pymunk.pygame_util.DrawOptions(self.window)
            
        self.window.fill((255, 255, 255))
        self.space.debug_draw(self.draw_options)
        pygame.display.flip()
        self.clock.tick(60)
        
    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
