import pygame
import sys
import math
import random

# =========================
# 초기 설정
# =========================
pygame.init()
WIDTH, HEIGHT = 640, 420
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("한 발 균형 잡기 - Simple ep Model")

# 색상
BG = (8, 8, 8)
NEON = (0, 255, 140)
NEON_DIM = (0, 180, 100)
RED = (255, 90, 90)

# 폰트(한글)
try:
    font = pygame.font.SysFont("malgungothic", 32)
except:
    font = pygame.font.SysFont(None, 32)

# =========================
# 월드/캐릭터
# =========================
GROUND_Y = HEIGHT - 28     # 바닥선(고정)
pivot_x = WIDTH // 2
pivot_y = GROUND_Y

triangle_height = 140
triangle_width  = 78

# 각도/각속도
angle = random.uniform(-2.0, 2.0)   # deg
angular_velocity = 0.0

# 기본 물리(자연스럽게 쓰러지기)
gravity_torque = 0.16
fall_limit = 90

# 미세 드리프트/노이즈
DRIFT_BIAS_MAX = 0.0045
drift_bias = random.uniform(-DRIFT_BIAS_MAX, DRIFT_BIAS_MAX)
NOISE_AMP = 0.001

# 입력(A/D로 몸에 힘)
INPUT_TORQUE = 0.21

# 점프
jumping = False
jump_velocity = 0.0

# === 단순 스텝 모델 파라미터 ===
#   step = angle * STEP_GAIN (픽셀/프레임) 만큼 발 이동
#   angle -= step * ANGLE_FROM_STEP (deg/픽셀) 만큼 반대 방향으로 각도 감소
STEP_GAIN = 0.08          # (↑) 발 더 많이 옮김
ANGLE_FROM_STEP = 0.55    # (↑) 각도 더 빨리 펴짐
AIR_FRICTION = 0.94       # 공중에서 수평 움직임 감쇠(지나친 흔들림 방지용, 수평 힘은 별도로 안 씀)

score = 0
clock = pygame.time.Clock()

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def rotate_point(x, y, cx, cy, angle_deg):
    rad = math.radians(angle_deg)
    dx, dy = x - cx, y - cy
    qx = cx + dx * math.cos(rad) - dy * math.sin(rad)
    qy = cy + dx * math.sin(rad) + dy * math.cos(rad)
    return qx, qy

def draw_triangle(surface, px, py, angle_deg):
    top_left  = (px - triangle_width//2, py - triangle_height)
    top_right = (px + triangle_width//2, py - triangle_height)
    bottom    = (px, py)
    tl = rotate_point(*top_left,  px, py, angle_deg)
    tr = rotate_point(*top_right, px, py, angle_deg)
    bt = rotate_point(*bottom,    px, py, angle_deg)
    pygame.draw.polygon(surface, NEON, [tl, tr, bt], width=0)

# =========================
# 메인 루프
# =========================
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    keys = pygame.key.get_pressed()

    # A/D: 몸에 힘 주기(토크)
    if keys[pygame.K_a]:
        angular_velocity -= INPUT_TORQUE
    if keys[pygame.K_d]:
        angular_velocity += INPUT_TORQUE

    # 점프 시작
    if keys[pygame.K_SPACE] and not jumping:
        jumping = True
        jump_velocity = -8.0

    # 기본 회전 물리
    tilt = abs(angle)
    angular_velocity += gravity_torque * math.sin(math.radians(angle)) * (1 + tilt/14.0)
    angular_velocity += drift_bias
    angular_velocity += random.uniform(-NOISE_AMP, NOISE_AMP)

    # 각도 갱신
    angle += angular_velocity * 0.1

    # 점프 중: 단순 스텝 모델 적용
    if jumping:
        # 수직
        pivot_y += jump_velocity
        jump_velocity += 0.5

        # ⬇️ 핵심: 기울어진 방향만큼 발 이동 & 그만큼 각도 반대로 줄이기
        step = angle * STEP_GAIN                 # (픽셀) 기울기 비례 발 이동
        pivot_x += step
        angle -= step * ANGLE_FROM_STEP          # (deg) 이동한 만큼 각도 반대로 보정

        # 화면 밖 방지
        margin = triangle_width // 2 + 10
        pivot_x = clamp(pivot_x, margin, WIDTH - margin)

        # 공중에서 미세 감쇠(수평 잔떨림 완화)
        pivot_x = pivot_x * AIR_FRICTION + (1 - AIR_FRICTION) * pivot_x

        # 착지
        if pivot_y >= GROUND_Y:
            pivot_y = GROUND_Y
            jumping = False
            jump_velocity = 0.0
            # 각속도 약간 감쇠(튐 완화)
            angular_velocity *= 0.86

    # 게임오버: ±90°
    if angle > fall_limit or angle < -fall_limit:
        screen.fill(BG)
        over = font.render(f"넘어졌습니다! 점수: {score}", True, RED)
        screen.blit(over, (WIDTH//2 - over.get_width()//2, HEIGHT//2 - 20))
        pygame.display.flip()
        pygame.time.wait(1100)

        # 리셋
        angle = random.uniform(-2.0, 2.0)
        angular_velocity = 0.0
        drift_bias = random.uniform(-DRIFT_BIAS_MAX, DRIFT_BIAS_MAX)
        score = 0
        pivot_y = GROUND_Y
        pivot_x = WIDTH // 2
        continue

    score += 1

    # 렌더(바닥 고정)
    screen.fill(BG)
    pygame.draw.line(screen, NEON_DIM, (0, GROUND_Y + 2), (WIDTH, GROUND_Y + 2), 2)
    pygame.draw.circle(screen, NEON_DIM, (int(pivot_x), int(GROUND_Y)), 3)
    draw_triangle(screen, pivot_x, pivot_y, angle)

    score_text = font.render(f"점수: {score}", True, NEON)
    screen.blit(score_text, (10, 10))

    pygame.display.flip()
    clock.tick(60)
