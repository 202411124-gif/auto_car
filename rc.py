import math
import random
import sys
import os
import pygame

"""
Pygame Highway Drift Racing (Top-Down)
- Controls: W/S accelerate & brake/reverse, A/D steer, Shift to drift (rear lock feel), R to restart, Esc to quit
- Max speed: 300 km/h
- Avoid NPC cars and off-road; collision or off-road = game over
- Curvy highway with sinusoidal centerline and lane markings

Update:
- High Score saved to 'highscore.txt' and shown on HUD.
- Overtake scoring: when you pass an NPC, gain points equal to your speed (km/h) at that moment.
- Each NPC has a unique id; once counted, it NEVER scores again (even if recycled or met again).
- Brake works only when holding S; taillights + red afterimages only while braking.
- NPCs spawn ahead (above), move upward (y decreases), slower than player, vertical orientation.
"""

# ------------------------ Config ------------------------ #
WIDTH, HEIGHT = 1280, 720
FPS = 60

# Convert km/h to pixels per second (game scale)
KMH_TO_PXPS = 3.0   # 300 km/h -> 900 px/s
MAX_SPEED_KMH = 300
MAX_SPEED = MAX_SPEED_KMH * KMH_TO_PXPS

ACCEL = 600.0         # px/s^2 forward accel
BRAKE_ACCEL = 800.0   # px/s^2 when holding S while moving forward
REVERSE_ACCEL = 400.0 # px/s^2 reverse accel (capped low)
FRICTION = 2.0        # longitudinal drag factor per second

BASE_GRIP = 10.0
DRIFT_GRIP = 3.2      # slipperier drift
STEER_AT_MAX = math.radians(115)
STEER_AT_MIN = math.radians(180)

# Drift (rear lock feel)
HANDBRAKE_DECEL = 520.0
DRIFT_YAW_MULT   = 1.20
DRIFT_SIDE_GAIN  = 2.4

# Road
ROAD_WIDTH = 520
LANE_COUNT = 4
LANE_MARK_SPACING = 70
EDGE_RUMBLE_WIDTH = 24

# NPCs
NPC_COUNT = 32
NPC_MIN_SPEED_FACTOR = 0.45   # always slower than player
NPC_MAX_SPEED_FACTOR = 0.85
NPC_SAFE_GAP = 220
VIEW_DISTANCE = 8000

# Spawn (ahead only)
AHEAD_NEAR_MIN = 200
AHEAD_NEAR_MAX = 700
AHEAD_FAR_MIN  = 1200
AHEAD_FAR_MAX  = VIEW_DISTANCE
GUARANTEE_ONSCREEN_AT_START = 2

# High score persistence
HIGHSCORE_FILE = "highscore.txt"

# Colors
WHITE = (240, 240, 240)
BLACK = (10, 10, 10)
GREY = (35, 35, 35)
ROAD_GREY = (50, 50, 50)
RUMBLE = (90, 90, 90)
CENTERLINE = (240, 240, 240)
HUD = (255, 255, 255)
GAMEOVER_BG = (0, 0, 0)
DRIFT_BADGE = (255, 160, 110)
WHEEL_COLOR = (30, 30, 30)
BODY_COLOR = (245, 245, 245)
BODY_OUTLINE = (25, 25, 25)
WINDOW_COLOR = (200, 220, 235, 180)

# NPC palette (bright for visibility)
NPC_BODY_COLORS = [
    (255, 120, 100), (255, 190, 80), (110, 200, 255),
    (140, 255, 160), (200, 160, 255), (255, 90, 160),
    (255, 255, 140)
]
NPC_STRIPE_COLORS = [(40,40,40), (0,0,0), (255,255,255)]

# Smoke (tire)
SMOKE_COLOR = (220, 220, 220)
SMOKE_PER_WHEEL = 2
SMOKE_MIN_SPEED_KMH = 10
SMOKE_LIFETIME = 0.9
SMOKE_INIT_RADIUS = 6
SMOKE_END_RADIUS = 30

# Taillight afterimage (only while braking with S)
TAILGLOW_COLOR = (255, 60, 40)
TAILGLOW_LIFETIME = 0.35
TAILGLOW_INIT_R = 4
TAILGLOW_END_R = 12

# -------------------------------------------------------- #

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Highway Drift Racing - WASD + Shift")
clock = pygame.time.Clock()
font = pygame.font.SysFont("D2Coding", 28)

def clamp(v, a, b):
    return max(a, min(b, v))

def load_highscore():
    try:
        if os.path.exists(HIGHSCORE_FILE):
            with open(HIGHSCORE_FILE, "r", encoding="utf-8") as f:
                return int(f.read().strip() or "0")
    except:
        pass
    return 0

def save_highscore(value):
    try:
        with open(HIGHSCORE_FILE, "w", encoding="utf-8") as f:
            f.write(str(int(value)))
    except:
        pass

# ------------------------ Track ------------------------ #
class Track:
    def __init__(self, seed=42):
        random.seed(seed)
        self.A1 = random.uniform(180, 260)
        self.A2 = random.uniform(80, 140)
        self.f1 = random.uniform(0.0009, 0.0015)
        self.f2 = random.uniform(0.0016, 0.0025)
        self.phase = random.uniform(0, math.tau)

    def center_x(self, y):
        return WIDTH//2 + (self.A1 * math.sin(self.f1 * y) +
                         self.A2 * math.sin(self.f2 * y + self.phase))

    def tangent_angle(self, y, dy=1.0):
        x1 = self.center_x(y)
        x2 = self.center_x(y + dy)
        dx = x2 - x1
        return math.atan2(1.0, dx)

    def draw(self, surf, cam_y, cam_x):
        start_y = cam_y - HEIGHT//2 - 64
        end_y   = cam_y + HEIGHT//2 + 64
        step = 8

        surf.fill(GREY)

        y = start_y
        while y < end_y:
            ang = self.tangent_angle(y)
            cx = self.center_x(y)
            nx = math.cos(ang)
            ny = math.sin(ang)
            px = -ny
            py = nx

            half = ROAD_WIDTH / 2
            p1 = (cx + px * half, y + py * half)
            p2 = (cx - px * half, y - py * half)

            y2 = y + step
            ang2 = self.tangent_angle(y2)
            cx2 = self.center_x(y2)
            nx2 = math.cos(ang2)
            ny2 = math.sin(ang2)
            px2 = -ny2
            py2 = nx2
            p3 = (cx2 - px2 * half, y2 - py2 * half)
            p4 = (cx2 + px2 * half, y2 + py2 * half)

            poly = [
                (p1[0] - cam_x + WIDTH/2, p1[1] - cam_y + HEIGHT/2),
                (p2[0] - cam_x + WIDTH/2, p2[1] - cam_y + HEIGHT/2),
                (p3[0] - cam_x + WIDTH/2, p3[1] - cam_y + HEIGHT/2),
                (p4[0] - cam_x + WIDTH/2, p4[1] - cam_y + HEIGHT/2),
            ]
            pygame.draw.polygon(surf, ROAD_GREY, poly)

            # Rumble edges
            edge_half = half + EDGE_RUMBLE_WIDTH
            ep1 = (cx + px * edge_half, y + py * edge_half)
            ep2 = (cx - px * edge_half, y - py * edge_half)
            ep3 = (cx2 - px2 * edge_half, y2 - py2 * edge_half)
            ep4 = (cx2 + px2 * edge_half, y2 + py2 * edge_half)
            epoly = [
                (ep1[0] - cam_x + WIDTH/2, ep1[1] - cam_y + HEIGHT/2),
                (p1[0] - cam_x + WIDTH/2,  p1[1] - cam_y + HEIGHT/2),
                (p4[0] - cam_x + WIDTH/2,  p4[1] - cam_y + HEIGHT/2),
                (ep4[0] - cam_x + WIDTH/2, ep4[1] - cam_y + HEIGHT/2),
            ]
            pygame.draw.polygon(surf, RUMBLE, epoly)
            epoly2 = [
                (p2[0] - cam_x + WIDTH/2,  p2[1] - cam_y + HEIGHT/2),
                (ep2[0] - cam_x + WIDTH/2, ep2[1] - cam_y + HEIGHT/2),
                (ep3[0] - cam_x + WIDTH/2, ep3[1] - cam_y + HEIGHT/2),
                (p3[0] - cam_x + WIDTH/2,  p3[1] - cam_y + HEIGHT/2),
            ]
            pygame.draw.polygon(surf, RUMBLE, epoly2)

            # Lane markings
            for lane in range(1, LANE_COUNT):
                frac = (lane / LANE_COUNT) - 0.5
                lane_offset = frac * ROAD_WIDTH
                lp1 = (cx + px * lane_offset, y  + py * lane_offset)
                lp2 = (cx2 + px2 * lane_offset, y2 + py2 * lane_offset)

                if int(y // LANE_MARK_SPACING) % 2 == 0:
                    pygame.draw.line(
                        surf, CENTERLINE,
                        (lp1[0] - cam_x + WIDTH/2, lp1[1] - cam_y + HEIGHT/2),
                        (lp2[0] - cam_x + WIDTH/2, lp2[1] - cam_y + HEIGHT/2), 2
                    )

            y += step

    def world_to_lane_frame(self, x, y):
        cx = self.center_x(y)
        ang = self.tangent_angle(y)
        nx = math.cos(ang)
        ny = math.sin(ang)
        px = -ny
        py = nx
        dx = x - cx
        lateral = dx * px
        return y, lateral, ang

# ------------------------ Particles ------------------------ #
class SmokeParticle:
    __slots__ = ("x","y","vx","vy","age","life","init_r","end_r")
    def __init__(self, x, y, vx, vy):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.age = 0.0
        self.life = SMOKE_LIFETIME
        self.init_r = SMOKE_INIT_RADIUS
        self.end_r = SMOKE_END_RADIUS
    def update(self, dt):
        self.age += dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= (1.0 - 0.4*dt)
        self.vy *= (1.0 - 0.4*dt)
        return self.age < self.life
    def draw(self, surf, cam_y, cam_x):
        t = clamp(self.age / self.life, 0.0, 1.0)
        r = self.init_r + (self.end_r - self.init_r) * t
        alpha = int(180 * (1.0 - t))
        smoke = pygame.Surface((int(r*2)+2, int(r*2)+2), pygame.SRCALPHA)
        pygame.draw.circle(smoke, (SMOKE_COLOR[0], SMOKE_COLOR[1], SMOKE_COLOR[2], alpha), (int(r)+1, int(r)+1), int(r))
        cx = self.x - cam_x + WIDTH/2
        cy = self.y - cam_y + HEIGHT/2
        surf.blit(smoke, (cx - r, cy - r), special_flags=pygame.BLEND_PREMULTIPLIED)

class TailGlow:
    __slots__ = ("x","y","age","life","init_r","end_r")
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.age = 0.0
        self.life = TAILGLOW_LIFETIME
        self.init_r = TAILGLOW_INIT_R
        self.end_r = TAILGLOW_END_R
    def update(self, dt):
        self.age += dt
        return self.age < self.life
    def draw(self, surf, cam_y, cam_x):
        t = clamp(self.age / self.life, 0.0, 1.0)
        r = self.init_r + (self.end_r - self.init_r) * t
        alpha = int(220 * (1.0 - t))
        glow = pygame.Surface((int(r*2)+2, int(r*2)+2), pygame.SRCALPHA)
        pygame.draw.circle(glow, (TAILGLOW_COLOR[0], TAILGLOW_COLOR[1], TAILGLOW_COLOR[2], alpha), (int(r)+1, int(r)+1), int(r))
        cx = self.x - cam_x + WIDTH/2
        cy = self.y - cam_y + HEIGHT/2
        surf.blit(glow, (cx - r, cy - r), special_flags=pygame.BLEND_PREMULTIPLIED)

# ------------------------ Car (player & NPC base) ------------------------ #
class Car:
    def __init__(self, x, y, color=BODY_COLOR, is_npc=False, stripe_color=None):
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.angle = -math.pi/2
        self.color = color
        self.is_npc = is_npc
        self.stripe_color = stripe_color
        self.length = 68
        self.width  = 36
        self.wheel_l = 16
        self.wheel_w = 8
        self.braking = False  # S pressed

    def speed(self):
        return math.hypot(self.vx, self.vy)
    def kmh(self):
        return self.speed() / KMH_TO_PXPS

    def rear_light_world_positions(self):
        rear_x = -self.length * 0.34
        half_w = self.width * 0.42
        gap_y = 4
        lights_local = [
            (rear_x, -half_w + 3),
            (rear_x + 6, -half_w + 3 + gap_y),
            (rear_x,  half_w - 3),
            (rear_x + 6,  half_w - 3 - gap_y)
        ]
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        out = []
        for lx, ly in lights_local:
            wx = self.x + ca*lx - sa*ly
            wy = self.y + sa*lx + ca*ly
            out.append((wx, wy))
        return out

    def wheel_world_positions(self):
        rear_x = -self.length * 0.3
        half_w = self.width * 0.42
        rear_left_local  = (rear_x, -half_w)
        rear_right_local = (rear_x,  half_w)
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        def to_world(pt):
            lx, ly = pt
            wx = self.x + ca*lx - sa*ly
            wy = self.y + sa*lx + ca*ly
            return (wx, wy)
        return to_world(rear_left_local), to_world(rear_right_local)

    def _draw_body_surface(self, show_brake=False):
        s = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        pygame.draw.rect(s, self.color, (0, 0, self.length, self.width), border_radius=8)
        pygame.draw.rect(s, BODY_OUTLINE, (0, 0, self.length, self.width), 2, border_radius=8)
        if self.is_npc and self.stripe_color:
            stripe_w = 8
            pygame.draw.rect(s, self.stripe_color, (self.length*0.15, 2, stripe_w, self.width-4), border_radius=3)
            pygame.draw.rect(s, self.stripe_color, (self.length*0.50, 2, stripe_w, self.width-4), border_radius=3)
        else:
            wnd_rect = (self.length*0.55, 4, self.length*0.35, self.width-8)
            wnd = pygame.Surface((int(wnd_rect[2]), int(wnd_rect[3])), pygame.SRCALPHA)
            wnd.fill(WINDOW_COLOR)
            s.blit(wnd, (int(wnd_rect[0]), int(wnd_rect[1])))
        # wheels
        wheel_l = self.wheel_l; wheel_w = self.wheel_w
        margin_x = 6; margin_y = 4
        pygame.draw.rect(s, WHEEL_COLOR, (margin_x, margin_y, wheel_l, wheel_w), border_radius=2)
        pygame.draw.rect(s, WHEEL_COLOR, (self.length - margin_x - wheel_l, margin_y, wheel_l, wheel_w), border_radius=2)
        pygame.draw.rect(s, WHEEL_COLOR, (margin_x, self.width - margin_y - wheel_w, wheel_l, wheel_w), border_radius=2)
        pygame.draw.rect(s, WHEEL_COLOR, (self.length - margin_x - wheel_l, self.width - margin_y - wheel_w, wheel_l, wheel_w), border_radius=2)
        # brake lights (player only)
        if show_brake and not self.is_npc:
            light_w, light_h = 6, 4
            red = (255, 50, 40)
            rear_x = 4
            y1 = 5
            y2 = self.width - 5 - light_h
            pygame.draw.rect(s, red, (rear_x, y1, light_w, light_h))
            pygame.draw.rect(s, red, (rear_x+8, y1+3, light_w, light_h))
            pygame.draw.rect(s, red, (rear_x, y2, light_w, light_h))
            pygame.draw.rect(s, red, (rear_x+8, y2-3, light_w, light_h))
        return s

    def update(self, dt, keys, drifting=False):
        # Brake lights only when S is pressed
        self.braking = bool(keys[pygame.K_s]) and self.speed() > 5.0

        forward = (1 if keys[pygame.K_w] else 0) + (-1 if keys[pygame.K_s] else 0)
        steer = (1 if keys[pygame.K_d] else 0) + (-1 if keys[pygame.K_a] else 0)

        ca = math.cos(self.angle); sa = math.sin(self.angle)
        v_forward =  ca * self.vx + sa * self.vy
        v_side    = -sa * self.vx + ca * self.vy

        if forward > 0:
            v_forward += ACCEL * dt
        elif forward < 0:
            if v_forward > 0:
                v_forward -= BRAKE_ACCEL * dt
            else:
                v_forward -= REVERSE_ACCEL * dt

        v_forward = clamp(v_forward, -MAX_SPEED * 0.35, MAX_SPEED)
        v_forward -= v_forward * FRICTION * dt * (0.26 if drifting else 0.12)

        if drifting:
            brake = HANDBRAKE_DECEL * (0.35 + 0.65 * clamp(abs(v_forward)/MAX_SPEED, 0.0, 1.0))
            if v_forward > 0: v_forward = max(0.0, v_forward - brake * dt)
            elif v_forward < 0: v_forward = min(0.0, v_forward + brake * dt)
            slip_gain = DRIFT_SIDE_GAIN * (0.25 + 0.75 * clamp(self.speed()/MAX_SPEED, 0.0, 1.0))
            v_side += slip_gain * steer * dt

        grip = DRIFT_GRIP if drifting else BASE_GRIP
        v_side -= v_side * grip * dt

        speed_mag = abs(v_forward)
        sf = clamp(speed_mag / MAX_SPEED, 0.0, 1.0)
        max_yaw_rate = (1-sf) * STEER_AT_MIN + sf * STEER_AT_MAX
        yaw_multiplier = DRIFT_YAW_MULT if drifting else 1.0
        self.angle += steer * max_yaw_rate * yaw_multiplier * dt

        self.vx =  ca * v_forward - sa * v_side
        self.vy =  sa * v_forward + ca * v_side
        self.x += self.vx * dt
        self.y += self.vy * dt

    def draw(self, surf, cam_y, cam_x):
        body = self._draw_body_surface(show_brake=self.braking)
        rotated = pygame.transform.rotate(body, -math.degrees(self.angle))
        rect = rotated.get_rect(center=(self.x - cam_x + WIDTH/2, self.y - cam_y + HEIGHT/2))
        surf.blit(rotated, rect)
        return rotated, rect

    def mask_and_rect(self):
        body = self._draw_body_surface(show_brake=self.braking)
        rotated = pygame.transform.rotate(body, -math.degrees(self.angle))
        rect = rotated.get_rect(center=(self.x, self.y))
        mask = pygame.mask.from_surface(rotated)
        return mask, rect

# ------------------------ NPC Car ------------------------ #
_next_npc_id = 1  # global counter

def next_npc_id():
    global _next_npc_id
    nid = _next_npc_id
    _next_npc_id += 1
    return nid

class NPCCar(Car):
    def __init__(self, lane_offset, progress_y):
        color = random.choice(NPC_BODY_COLORS)
        stripe = random.choice(NPC_STRIPE_COLORS)
        super().__init__(0, progress_y, color=color, is_npc=True, stripe_color=stripe)
        self.lane_offset = lane_offset
        self.progress = progress_y
        self.speed_target = random.uniform(NPC_MIN_SPEED_FACTOR, NPC_MAX_SPEED_FACTOR)
        self.length = 66
        self.width  = 34
        self.last_rel = None     # for overtake detection (npc.progress - player.y)
        self.npc_id = next_npc_id()
        self.scored = False      # once True, never scores again

    def update_ai(self, dt, track: Track, player_speed: float):
        # slower than player
        speed_px = clamp(player_speed * self.speed_target, 80.0, 700.0)
        # move upward (y decreases)
        self.progress -= speed_px * dt

        cy = self.progress
        cx = track.center_x(cy)
        ang = track.tangent_angle(cy)
        # Face upward along the road
        self.angle = ang - math.pi
        # lateral offset by lane
        self.x = cx + math.cos(ang + math.pi/2) * self.lane_offset
        self.y = cy

# ------------------------ Game helpers ------------------------ #
def create_npc_at(track: Track, player_y, dist_min, dist_max):
    base = player_y - random.uniform(dist_min, dist_max)  # ahead
    lane = random.randint(0, LANE_COUNT-1)
    lane_frac = (lane / LANE_COUNT) - 0.5 + (1/(2*LANE_COUNT))
    offset = lane_frac * ROAD_WIDTH * 0.85
    npc = NPCCar(offset, base)
    npc.update_ai(0, track, 0)
    npc.last_rel = npc.progress - player_y
    return npc

def spawn_npcs(track: Track, player_y):
    npcs = []
    used_progress = []

    def place_one(dist_min, dist_max):
        base = player_y - random.uniform(dist_min, dist_max)  # ahead
        tries = 0
        while any(abs(base - p) < NPC_SAFE_GAP for p in used_progress) and tries < 20:
            base -= random.uniform(120, 260)
            tries += 1
        used_progress.append(base)
        lane = random.randint(0, LANE_COUNT-1)
        lane_frac = (lane / LANE_COUNT) - 0.5 + (1/(2*LANE_COUNT))
        offset = lane_frac * ROAD_WIDTH * 0.85
        npc = NPCCar(offset, base)
        npc.update_ai(0, track, 0)
        npc.last_rel = npc.progress - player_y
        npcs.append(npc)

    for _ in range(GUARANTEE_ONSCREEN_AT_START):
        place_one(120, 360)
    for _ in range(10):
        place_one(AHEAD_NEAR_MIN, AHEAD_NEAR_MAX)
    while len(npcs) < NPC_COUNT:
        place_one(AHEAD_FAR_MIN, AHEAD_FAR_MAX)

    return npcs

def ensure_onscreen_npc(track, npcs, player_y):
    """If no NPC is within view, spawn one just ahead."""
    onscreen = [n for n in npcs if abs(n.progress - player_y) <= HEIGHT//2]
    if len(onscreen) == 0:
        npc = create_npc_at(track, player_y, 180, 320)
        npcs.append(npc)

def draw_hud(surf, car: Car, game_over: bool, drifting: bool, score: int, highscore: int):
    spd = f"{int(car.kmh()):3d} km/h"
    text = font.render(spd, True, HUD)
    surf.blit(text, (20, 18))

    score_text = font.render(f"Score: {score}", True, HUD)
    surf.blit(score_text, (20, 50))

    best_text = font.render(f"Best:  {highscore}", True, HUD)
    surf.blit(best_text, (20, 82))

    if drifting:
        badge = font.render("DRIFT", True, DRIFT_BADGE)
        surf.blit(badge, (20, 114))

    if game_over:
        overlay = pygame.Surface((WIDTH, HEIGHT))
        overlay.set_alpha(170)
        overlay.fill(GAMEOVER_BG)
        surf.blit(overlay, (0,0))
        go1 = font.render("GAME OVER", True, WHITE)
        go2 = font.render("R: 재시작   ESC: 종료", True, WHITE)
        surf.blit(go1, (WIDTH//2 - go1.get_width()//2, HEIGHT//2 - 40))
        surf.blit(go2, (WIDTH//2 - go2.get_width()//2, HEIGHT//2 + 4))

# ------------------------ Main Loop ------------------------ #
def reset_game():
    global track, player, npcs, camera_y, smoke_particles, tailglows, score, highscore
    # keep highscore between rounds
    if 'highscore' not in globals():
        highscore = load_highscore()

    track = Track(seed=random.randint(0, 99999))
    start_y = 0
    start_x = track.center_x(start_y)
    player = Car(start_x, start_y - 50, color=BODY_COLOR, is_npc=False)
    player.angle = -math.pi/2
    npcs = spawn_npcs(track, player.y)
    camera_y = player.y
    smoke_particles = []
    tailglows = []
    score = 0

camera_x = 0
camera_y = 0
smoke_particles = []
tailglows = []
score = 0
highscore = load_highscore()
reset_game()

game_over = False

while True:
    dt = clock.tick(FPS) / 1000.0

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()
            if event.key == pygame.K_r:
                # save best before reset
                if score > highscore:
                    highscore = score
                    save_highscore(highscore)
                reset_game()
                game_over = False

    keys = pygame.key.get_pressed()
    drifting = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
    braking_now = bool(keys[pygame.K_s])

    if not game_over:
        _, lateral, _ = track.world_to_lane_frame(player.x, player.y)
        offroad = abs(lateral) > (ROAD_WIDTH * 0.5)

        # update player
        player.update(dt, keys, drifting=drifting)
        camera_x = player.x
        camera_y = player.y

        # tire smoke (only while drifting)
        if drifting and player.kmh() > SMOKE_MIN_SPEED_KMH:
            rl, rr = player.wheel_world_positions()
            speed_factor = clamp(player.kmh()/MAX_SPEED_KMH, 0.0, 1.0)
            count = int(SMOKE_PER_WHEEL * (0.6 + 0.8*speed_factor))
            for pos in (rl, rr):
                for _ in range(count):
                    jitter = (random.uniform(-20, 20), random.uniform(-20, 20))
                    pvx = -player.vx*0.1 + jitter[0]
                    pvy = -player.vy*0.1 + jitter[1]
                    smoke_particles.append(SmokeParticle(pos[0], pos[1], pvx, pvy))

        # taillight afterimages ONLY while braking (S)
        if braking_now:
            for (lx, ly) in player.rear_light_world_positions():
                tailglows.append(TailGlow(lx, ly))

        # NPC updates + overtake detection
        for npc in npcs:
            npc.update_ai(dt, track, player.speed())
            # detect crossing: npc ahead -> behind, and not scored before
            rel = npc.progress - player.y  # <0: ahead, >=0: behind
            if (not npc.scored) and npc.last_rel is not None and npc.last_rel < 0.0 and rel >= 0.0:
                score_gain = int(player.kmh())
                score += score_gain
                npc.scored = True  # mark permanently scored
                # update highscore live
                if score > highscore:
                    highscore = score
                    save_highscore(highscore)
            npc.last_rel = rel

        # recycle NPCs that moved far below (behind player) — keep same id/scored state
        for npc in npcs:
            if npc.progress > player.y + 1200:
                npc.progress = player.y - random.uniform(AHEAD_FAR_MIN, AHEAD_FAR_MAX)
                npc.speed_target = random.uniform(NPC_MIN_SPEED_FACTOR, NPC_MAX_SPEED_FACTOR)
                lane = random.randint(0, LANE_COUNT-1)
                lane_frac = (lane / LANE_COUNT) - 0.5 + (1/(2*LANE_COUNT))
                npc.lane_offset = lane_frac * ROAD_WIDTH * 0.85
                npc.update_ai(0, track, 0)
                npc.last_rel = npc.progress - player.y
                # npc.scored flag remains as-is (never scores again if already scored)

        # ensure at least one NPC visible
        ensure_onscreen_npc(track, npcs, player.y)

        # collisions / offroad
        if offroad:
            game_over = True
        else:
            p_mask, p_rect = player.mask_and_rect()
            for npc in npcs:
                if abs(npc.y - player.y) > 1200:
                    continue
                n_mask, n_rect = npc.mask_and_rect()
                offset = (int(n_rect.left - p_rect.left), int(n_rect.top - p_rect.top))
                if p_mask.overlap(n_mask, offset):
                    game_over = True
                    break

    else:
        # persist highscore on game over as well
        if score > highscore:
            highscore = score
            save_highscore(highscore)

    # draw world
    track.draw(screen, camera_y, camera_x)

    # smoke
    new_smoke = []
    for s in smoke_particles:
        if s.update(dt):
            s.draw(screen, camera_y, camera_x)
            new_smoke.append(s)
    smoke_particles = new_smoke

    # taillight afterimages
    new_glow = []
    for g in tailglows:
        if g.update(dt):
            g.draw(screen, camera_y, camera_x)
            new_glow.append(g)
    tailglows = new_glow

    # NPCs
    for npc in npcs:
        if abs(npc.y - camera_y) < HEIGHT + VIEW_DISTANCE:
            npc.draw(screen, camera_y, camera_x)

    # player
    player.draw(screen, camera_y, camera_x)

    draw_hud(screen, player, game_over, drifting, score, highscore)
    pygame.display.flip()
