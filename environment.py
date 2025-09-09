
# balance_gym_env.py
# Single-file Pygame game + Gymnasium wrapper

import math
import random
from typing import Optional, Dict, Any, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import pygame


# ============================================================
# ============  ORIGINAL GAME LOGIC (refactored)  ============
# ============================================================
class BalanceGame:
    """
    역삼각형 한 발 균형 게임 (Pygame)
    - 아래 꼭짓점(피벗) 고정 높이, 좌우 토크와 점프를 사용
    - 점프 중에는 간단한 '스텝 모델': 기울어진 각도만큼 발을 옮기고(피벗 x 이동),
      그 이동량만큼 각도를 반대 방향으로 줄임
    - 공중에서 a/d(좌우) 입력은 더 강한 토크(빠르게 기울임)

    공개 메서드
    ----------
    reset(seed)               : 상태 초기화
    apply_action(a_dict)      : {"lean_left":bool, "lean_right":bool, "jump":bool}
    update()                  : 한 타임스텝 물리 업데이트
    get_obs_dict() -> dict    : 관측을 위한 원시 상태 반환
    is_done() -> bool         : 쓰러짐(±90°) 여부
    is_success() -> bool      : (옵션) 안정 상태 판정
    get_rgb_array() -> ndarray: 현재 프레임 RGB(H,W,3)
    render_to_window()        : human 모드로 화면 업데이트
    close()                   : pygame 종료
    """

    def __init__(self, width: int = 640, height: int = 420, seed: Optional[int] = None):
        # Pygame 초기화는 필요 시에만 창을 띄울 수 있도록 분리
        pygame.font.init()
        self.WIDTH, self.HEIGHT = width, height

        # 색상 (검은 배경 + 네온 그린)
        self.BG = (8, 8, 8)
        self.NEON = (0, 255, 140)
        self.NEON_DIM = (0, 180, 100)
        self.RED = (255, 90, 90)

        # 폰트
        try:
            self.font = pygame.font.SysFont("malgungothic", 18)
        except Exception:
            self.font = pygame.font.SysFont(None, 18)

        # 월드/캐릭터
        self.GROUND_Y = self.HEIGHT - 28
        self.triangle_height = 140
        self.triangle_width = 78

        # 물리 파라미터 (원본 스크립트 기반)
        self.gravity_torque = 0.16
        self.fall_limit = 90.0
        self.DRIFT_BIAS_MAX = 0.0045
        self.NOISE_AMP = 0.001

        # 입력 토크 (지상/공중)
        self.INPUT_TORQUE_GROUND = 0.21
        self.AIR_TORQUE_MULT = 1.7  # 공중에서 더 빨리 기울이기

        # 단순 스텝 모델
        self.STEP_GAIN = 0.08       # step = angle * STEP_GAIN (px/frame)
        self.ANGLE_FROM_STEP = 0.55 # angle -= step * ANGLE_FROM_STEP (deg/px)

        # 내부 상태
        self.pivot_x = self.WIDTH // 2
        self.pivot_y = self.GROUND_Y
        self.angle = 0.0            # deg
        self.ang_vel = 0.0
        self.jumping = False
        self.jump_vel = 0.0

        self._prev_pivot_x = float(self.pivot_x)
        self._drift_bias = 0.0

        # 렌더링
        self._screen = None                   # human 모드용
        self._offscreen = pygame.Surface((self.WIDTH, self.HEIGHT))  # rgb_array 모드용
        self.clock = pygame.time.Clock()
        self.target_fps = 60

        self.rng = random.Random()
        self.seed(seed)
        self.reset(seed=seed)

    def seed(self, seed: Optional[int]):
        if seed is not None:
            self.rng.seed(seed)
            np.random.seed(seed)

    def reset(self, seed: Optional[int] = None):
        self.seed(seed)
        self.pivot_x = self.WIDTH // 2
        self.pivot_y = self.GROUND_Y
        self.angle = self.rng.uniform(-2.0, 2.0)  # 아주 미세한 시작 기울기
        self.ang_vel = 0.0
        self.jumping = False
        self.jump_vel = 0.0
        self._prev_pivot_x = float(self.pivot_x)
        self._drift_bias = self.rng.uniform(-self.DRIFT_BIAS_MAX, self.DRIFT_BIAS_MAX)

    # ----------------- 입력 적용 -----------------
    def apply_action(self, action: Dict[str, bool]):
        # 좌우 토크
        if action.get("lean_left", False):
            torque = self.INPUT_TORQUE_GROUND * (self.AIR_TORQUE_MULT if self.jumping else 1.0)
            self.ang_vel -= torque
        if action.get("lean_right", False):
            torque = self.INPUT_TORQUE_GROUND * (self.AIR_TORQUE_MULT if self.jumping else 1.0)
            self.ang_vel += torque

        # 점프
        if action.get("jump", False) and not self.jumping:
            self.jumping = True
            self.jump_vel = -8.0

    # ----------------- 한 스텝 업데이트 -----------------
    def update(self):
        # 회전 동역학
        tilt = abs(self.angle)
        self.ang_vel += self.gravity_torque * math.sin(math.radians(self.angle)) * (1 + tilt / 14.0)
        self.ang_vel += self._drift_bias
        self.ang_vel += self.rng.uniform(-self.NOISE_AMP, self.NOISE_AMP)

        # 각도 업데이트
        self.angle += self.ang_vel * 0.1

        # 점프 물리 + 단순 스텝 모델
        if self.jumping:
            # 수직
            self.pivot_y += self.jump_vel
            self.jump_vel += 0.5

            # 핵심: 기울기 비례 발 이동 + 그만큼 각도 반대로 보정
            step = self.angle * self.STEP_GAIN
            self.pivot_x += step
            self.angle -= step * self.ANGLE_FROM_STEP

            # 화면 밖 방지
            margin = self.triangle_width // 2 + 10
            self.pivot_x = int(max(margin, min(self.WIDTH - margin, self.pivot_x)))

            # 착지
            if self.pivot_y >= self.GROUND_Y:
                self.pivot_y = self.GROUND_Y
                self.jumping = False
                self.jump_vel = 0.0
                # 착지 시 각속도 감쇠(튐 완화)
                self.ang_vel *= 0.86

    # ----------------- 종료/성공 -----------------
    def is_done(self) -> bool:
        return abs(self.angle) >= self.fall_limit

    def is_success(self) -> bool:
        # (옵션) 매우 안정적(각도<5°, 각속도 낮음)일 때 성공으로 간주할 수도 있음
        return (not self.jumping) and (abs(self.angle) < 5.0) and (abs(self.ang_vel) < 0.5)

    # ----------------- 관측 -----------------
    def get_obs_dict(self) -> Dict[str, float]:
        # 수평 속도 근사(관측 용도)
        pivot_vx = float(self.pivot_x) - float(self._prev_pivot_x)
        self._prev_pivot_x = float(self.pivot_x)

        return {
            "angle_deg": float(self.angle),
            "ang_vel": float(self.ang_vel),
            "on_ground": 1.0 if (not self.jumping) else 0.0,
            "pivot_vx": float(pivot_vx),
        }

    # ----------------- 렌더링 -----------------
    def _rot(self, x, y, cx, cy, angle_deg):
        r = math.radians(angle_deg)
        dx, dy = x - cx, y - cy
        qx = cx + dx * math.cos(r) - dy * math.sin(r)
        qy = cy + dx * math.sin(r) + dy * math.cos(r)
        return qx, qy

    def _draw_triangle(self, surface, px, py, angle_deg):
        tl = (px - self.triangle_width // 2, py - self.triangle_height)
        tr = (px + self.triangle_width // 2, py - self.triangle_height)
        bt = (px, py)
        TL = self._rot(*tl, px, py, angle_deg)
        TR = self._rot(*tr, px, py, angle_deg)
        BT = self._rot(*bt, px, py, angle_deg)
        pygame.draw.polygon(surface, self.NEON, [TL, TR, BT], width=0)

    def _draw(self, surface):
        surface.fill(self.BG)
        pygame.draw.line(surface, self.NEON_DIM, (0, self.GROUND_Y + 2), (self.WIDTH, self.GROUND_Y + 2), 2)
        pygame.draw.circle(surface, self.NEON_DIM, (int(self.pivot_x), int(self.GROUND_Y)), 3)
        self._draw_triangle(surface, self.pivot_x, self.pivot_y, self.angle)

    def get_rgb_array(self) -> np.ndarray:
        self._draw(self._offscreen)
        arr = pygame.surfarray.array3d(self._offscreen)   # (W,H,3)
        return np.transpose(arr, (1, 0, 2))               # (H,W,3)

    def ensure_window(self):
        if self._screen is None:
            pygame.display.init()
            self._screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Balance Game (Gym)")

    def render_to_window(self):
        if self._screen is None:
            return
        # 이벤트 펌프(창 응답성 유지)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pass
        self._draw(self._screen)
        pygame.display.flip()
        self.clock.tick(self.target_fps)

    def close(self):
        try:
            pygame.display.quit()
        except Exception:
            pass
        try:
            pygame.quit()
        except Exception:
            pass


# ============================================================
# =================  Gymnasium Environment  ==================
# ============================================================
class BalanceBalanceEnv(gym.Env):
    """
    Custom Gymnasium Env wrapping BalanceGame.

    Observation space (Box, normalized):
        - 역삼각형이 기울어진 정도와 그 변화 위주
        obs[0] = angle_norm     = clip(angle_deg / 90,   [-1,1])
        obs[1] = ang_vel_norm   = clip(ang_vel  / 20,    [-1,1])   (스케일 경험적)
        obs[2] = on_ground      = 0 or 1

    Action space (Discrete):
        0: 아무것도 안 함
        1: 왼쪽으로 기울이기 (A)        -> 지상/공중 모두 토크, 공중은 더 큼
        2: 오른쪽으로 기울이기 (D)
        3: 점프 (SPACE)                -> 공중에서 A,D를 누르면 더 빨리 기울어짐(토크 계수 ↑)

    Reward (정밀 설계):
        - Shaping:
            * 각도 개선 보상: +k_delta * (|θ_prev| - |θ|)/90
            * 자세 패널티:    -k_angle * |angle_norm|
            * 회전 패널티:    -k_angvel * |ang_vel_norm|
        - Success:
            * 30초 연속(누적) 안정( |θ|<θ_ok & |ω|<ω_ok & 지상 )이면 +100, 종료
        - Penalty:
            * 넘어짐(|θ|≥90°) -100, 종료
        - Efficiency Penalty:
            * 점프 행동 시 -k_jump
            * 점프 남용 억제: 점프 스팸 레벨에 비례하여 추가 패널티 (recent_jump_level)

    Gym API:
        reset(), step(), render(), close()
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        width: int = 640,
        height: int = 420,
        render_mode: Optional[str] = None,
        max_episode_steps: int = 4000,  # ≈ ~66s at 60FPS
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.game = BalanceGame(width=width, height=height, seed=seed)
        self.dt = 1.0 / self.metadata["render_fps"]
        self._max_steps = max_episode_steps

        # Observation space: (3,)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Action space: Discrete(4)
        self.action_space = spaces.Discrete(4)

        # Reward coefficients
        self.k_delta = 0.7
        self.k_angle = 0.25
        self.k_angvel = 0.15
        self.k_jump = 0.02
        self.k_jump_spam = 0.015

        # 성공 판정
        self.theta_ok = 5.0   # deg
        self.omega_ok = 0.5   # |
        self.success_time = 30.0  # seconds

        # trackers
        self._steps = 0
        self._last_abs_angle = 0.0
        self._stable_time = 0.0
        self._recent_jump_level = 0.0  # 점프 스팸 지표(지수감쇄)

        if self.render_mode == "human":
            self.game.ensure_window()

    # --------------- utils ---------------
    def _obs(self, d: Dict[str, float]) -> np.ndarray:
        angle_norm = float(np.clip(d["angle_deg"] / 90.0, -1.0, 1.0))
        ang_vel_norm = float(np.clip(d["ang_vel"] / 20.0, -1.0, 1.0))
        on_ground = float(d["on_ground"])  # 0 or 1
        return np.array([angle_norm, ang_vel_norm, on_ground], dtype=np.float32)

    def _action_to_dict(self, a: int) -> Dict[str, bool]:
        return {
            "lean_left":  a == 1,
            "lean_right": a == 2,
            "jump":       a == 3,
        }

    # --------------- Gym API ---------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self.game.reset(seed=seed)
        self._steps = 0
        self._stable_time = 0.0
        self._recent_jump_level = 0.0
        d = self.game.get_obs_dict()
        self._last_abs_angle = abs(d["angle_deg"])
        obs = self._obs(d)

        if self.render_mode == "human":
            self.game.ensure_window()
            self.game.render_to_window()

        return obs, {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"

        # 1) action 적용
        a_dict = self._action_to_dict(action)
        self.game.apply_action(a_dict)

        # 2) 한 스텝 물리 업데이트
        self.game.update()
        d = self.game.get_obs_dict()
        obs = self._obs(d)

        # 3) 보상 계산
        curr_abs_angle = abs(d["angle_deg"])
        angle_improve = (self._last_abs_angle - curr_abs_angle) / 90.0
        self._last_abs_angle = curr_abs_angle

        reward = 0.0
        reward += self.k_delta * angle_improve
        reward -= self.k_angle * abs(obs[0])
        reward -= self.k_angvel * abs(obs[1])

        # 점프 효율 페널티 및 스팸 억제
        if action == 3:
            reward -= self.k_jump
            self._recent_jump_level = min(5.0, self._recent_jump_level + 1.0)
        else:
            # 지수 감쇄
            self._recent_jump_level *= 0.95
        reward -= self.k_jump_spam * self._recent_jump_level

        # 안정 시간(성공 판정용)
        if (obs[2] > 0.5) and (curr_abs_angle < self.theta_ok) and (abs(d["ang_vel"]) < self.omega_ok):
            self._stable_time += self.dt
        else:
            # 조건을 벗어나면 연속 안정 시간 초기화
            self._stable_time = 0.0

        terminated = False
        truncated = False
        info = {"stable_time": self._stable_time}

        # 실패(넘어짐)
        if self.game.is_done():
            reward -= 100.0
            terminated = True

        # 성공(30초 연속 안정)
        if not terminated and (self._stable_time >= self.success_time):
            reward += 100.0
            terminated = True
            info["success"] = True
        else:
            info["success"] = False

        # 스텝 제한
        self._steps += 1
        if (not terminated) and (self._steps >= self._max_steps):
            truncated = True

        if self.render_mode == "human":
            self.game.render_to_window()

        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self.game.get_rgb_array()
        elif self.render_mode == "human":
            # step()에서 이미 그려줌
            return None
        else:
            return None

    def close(self):
        self.game.close()


# ------------------------------------------------------------
# Quick manual test
# ------------------------------------------------------------
if __name__ == "__main__":
    # 랜덤 policy로 간단 테스트
    env = BalanceBalanceEnv(render_mode="human", max_episode_steps=1000)
    obs, info = env.reset()
    ep_ret = 0.0
    while True:
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        ep_ret += r
        if term or trunc:
            print(f"Episode finished | return={ep_ret:.2f} | stable_time={info.get('stable_time',0):.2f}s | success={info.get('success', False)}")
            obs, info = env.reset()
            ep_ret = 0.0
