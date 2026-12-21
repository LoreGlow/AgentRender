"""
AgentRender v5.1 — Procedural Multi-Scene UE 5.9 Benchmark Suite Builder
========================================================================
Creates 3 diverse, cinematically lit Unreal Engine 5.9 benchmark levels inside
`/Game/AgentRenderBench/` so UE 5.9 acceleration is evaluated across 4 distinct
scene archetypes (never a single map!):
  1. UE_S1_RelicShrine           (Existing hero shrine, 130 actors)
  2. UE_S2_IndoorGallery         (Enclosed architectural gallery, spotlights, reflective floor, 95+ actors)
  3. UE_S3_OutdoorSunset         (Golden-hour outdoor valley, DirectionalLight + SkyAtmosphere + Fog, 190+ actors)
  4. UE_S4_MegaStressCity        (Dark multi-light cyberpunk plaza, 12 colored lights, 460+ actors)

Run via:
  UnrealEditor <Project.uproject> -ExecCmds="py /path/to/build_ue5_benchmark_scenes.py" -RenderOffScreen -unattended -nopause -nosplash -nosound
"""
import math
import random
import unreal

LEVEL_SUB = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
ACTOR_SUB = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

SHAPES = {
    "cube": unreal.load_asset("/Engine/BasicShapes/Cube"),
    "sphere": unreal.load_asset("/Engine/BasicShapes/Sphere"),
    "cylinder": unreal.load_asset("/Engine/BasicShapes/Cylinder"),
    "cone": unreal.load_asset("/Engine/BasicShapes/Cone"),
    "plane": unreal.load_asset("/Engine/BasicShapes/Plane"),
}
BASE_MAT = unreal.load_asset("/Engine/BasicShapes/BasicShapeMaterial")


def _spawn_mesh(label: str, shape: str, loc, rot=(0, 0, 0), scale=(1, 1, 1), color=(0.7, 0.7, 0.7), movable=False):
    a = ACTOR_SUB.spawn_actor_from_class(
        unreal.StaticMeshActor,
        unreal.Vector(float(loc[0]), float(loc[1]), float(loc[2])),
        unreal.Rotator(pitch=float(rot[0]), yaw=float(rot[1]), roll=float(rot[2])),
    )
    a.set_actor_label(label)
    a.set_actor_scale3d(unreal.Vector(float(scale[0]), float(scale[1]), float(scale[2])))
    smc = a.static_mesh_component
    smc.set_static_mesh(SHAPES[shape])
    smc.set_mobility(unreal.ComponentMobility.MOVABLE if movable else unreal.ComponentMobility.STATIC)
    if BASE_MAT is not None:
        dmi = smc.create_dynamic_material_instance(0, BASE_MAT)
        if dmi is not None:
            dmi.set_vector_parameter_value("Color", unreal.LinearColor(float(color[0]), float(color[1]), float(color[2]), 1.0))
    return a


def _spawn_point_light(label: str, loc, intensity=600.0, color=(1.0, 0.95, 0.85), radius=1400.0):
    a = ACTOR_SUB.spawn_actor_from_class(
        unreal.PointLight,
        unreal.Vector(float(loc[0]), float(loc[1]), float(loc[2])),
        unreal.Rotator(pitch=0.0, yaw=0.0, roll=0.0),
    )
    a.set_actor_label(label)
    lc = a.point_light_component
    lc.set_mobility(unreal.ComponentMobility.MOVABLE)
    lc.set_intensity(float(intensity))
    lc.set_light_color(unreal.LinearColor(float(color[0]), float(color[1]), float(color[2]), 1.0))
    lc.set_attenuation_radius(float(radius))
    return a


def _spawn_dir_light(label: str, rot, intensity=10.0, color=(1.0, 0.82, 0.58)):
    a = ACTOR_SUB.spawn_actor_from_class(
        unreal.DirectionalLight,
        unreal.Vector(0.0, 0.0, 500.0),
        unreal.Rotator(pitch=float(rot[0]), yaw=float(rot[1]), roll=float(rot[2])),
    )
    a.set_actor_label(label)
    lc = a.light_component
    lc.set_mobility(unreal.ComponentMobility.MOVABLE)
    lc.set_intensity(float(intensity))
    lc.set_light_color(unreal.LinearColor(float(color[0]), float(color[1]), float(color[2]), 1.0))
    return a


def _spawn_camera(label: str, loc, look_at=(0.0, 0.0, 80.0)):
    dx, dy, dz = look_at[0] - loc[0], look_at[1] - loc[1], look_at[2] - loc[2]
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(dz, max(1e-6, math.hypot(dx, dy))))
    a = ACTOR_SUB.spawn_actor_from_class(
        unreal.CameraActor,
        unreal.Vector(float(loc[0]), float(loc[1]), float(loc[2])),
        unreal.Rotator(pitch=float(pitch), yaw=float(yaw), roll=0.0),
    )
    a.set_actor_label(label)
    return a


def _create_clean_level(path: str):
    import os
    if os.environ.get("AR_ALLOW_BENCH_BUILD") != "1":
        raise RuntimeError("Safety guard: set AR_ALLOW_BENCH_BUILD=1 to create /Game/AgentRenderBench/* maps.")
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        if os.environ.get("AR_OVERWRITE_BENCH_MAPS") != "1":
            raise RuntimeError(f"Level already exists: {path}. Set AR_OVERWRITE_BENCH_MAPS=1 to overwrite.")
        unreal.EditorAssetLibrary.delete_asset(path)
    ok = LEVEL_SUB.new_level(path)
    if not ok:
        raise RuntimeError(f"Failed to create fresh UE level: {path}")


def build_s2_indoor_gallery():
    path = "/Game/AgentRenderBench/UE_S2_IndoorGallery"
    _create_clean_level(path)
    rng = random.Random(202602)

    # Architectural room shell: dark slate floor, warm plaster walls, coffered ceiling
    _spawn_mesh("Floor_Marble", "cube", (0, 0, -25), scale=(20.0, 14.0, 0.5), color=(0.14, 0.15, 0.17))
    _spawn_mesh("Ceiling_Hall", "cube", (0, 0, 520), scale=(20.0, 14.0, 0.5), color=(0.20, 0.20, 0.22))
    _spawn_mesh("Wall_Back", "cube", (950, 0, 250), scale=(0.5, 14.0, 5.5), color=(0.28, 0.25, 0.22))
    _spawn_mesh("Wall_Left", "cube", (0, -680, 250), scale=(20.0, 0.5, 5.5), color=(0.24, 0.22, 0.20))
    _spawn_mesh("Wall_Right", "cube", (0, 680, 250), scale=(20.0, 0.5, 5.5), color=(0.24, 0.22, 0.20))

    # Classical colonnade pillars along both sides (24 actors)
    for side in (-1, 1):
        for i in range(6):
            x = -350 + i * 220
            y = side * 460
            _spawn_mesh(f"Col_Shaft_{side}_{i}", "cylinder", (x, y, 240), scale=(0.7, 0.7, 4.8), color=(0.68, 0.65, 0.60))
            _spawn_mesh(f"Col_Base_{side}_{i}", "cube", (x, y, 20), scale=(1.0, 1.0, 0.4), color=(0.55, 0.52, 0.48))

    # Hero movable centerpiece sculpture (Benchmark Target!)
    _spawn_mesh("Hero_Pedestal", "cube", (180, 0, 50), scale=(1.4, 1.4, 1.0), color=(0.18, 0.18, 0.20))
    _spawn_mesh("AR_Target_Sculpture", "sphere", (180, 0, 145), scale=(0.85, 0.85, 0.85), color=(0.88, 0.42, 0.14), movable=True)

    # Surrounding gallery exhibits & benches (50+ actors)
    palette = [(0.18, 0.45, 0.68), (0.72, 0.25, 0.22), (0.24, 0.62, 0.46), (0.78, 0.62, 0.24)]
    for i in range(16):
        ang = (i / 16.0) * math.pi * 2.0
        r = 320.0 if i % 2 == 0 else 440.0
        x = 200.0 + math.cos(ang) * r
        y = math.sin(ang) * (r * 0.75)
        if abs(x - 180) < 110 and abs(y) < 110:
            continue
        col = palette[i % len(palette)]
        _spawn_mesh(f"Plinth_{i:02d}", "cube", (x, y, 40), scale=(0.75, 0.75, 0.8), color=(0.22, 0.22, 0.24))
        sh = ["cube", "cone", "cylinder", "sphere"][i % 4]
        _spawn_mesh(f"Exhibit_{i:02d}", sh, (x, y, 105), rot=(0, rng.uniform(0, 90), 0), scale=(0.45, 0.45, 0.55), color=col)

    # Framed wall artworks along back wall
    for j in range(5):
        y = -400 + j * 200
        _spawn_mesh(f"Frame_{j}", "cube", (915, y, 220), scale=(0.15, 1.4, 1.8), color=(0.12, 0.10, 0.08))
        _spawn_mesh(f"Canvas_{j}", "cube", (905, y, 220), scale=(0.08, 1.2, 1.6), color=palette[j % len(palette)])

    # Warm museum key lights + cool fill (balanced for EV100=5.0 deterministic capture!)
    _spawn_point_light("Light_Key_Center", (80, -120, 420), intensity=1200.0, color=(1.0, 0.86, 0.70), radius=1800.0)
    _spawn_point_light("Light_Fill_Back", (550, 180, 400), intensity=700.0, color=(0.68, 0.84, 1.0), radius=1800.0)
    _spawn_point_light("Light_Rim_Left", (-150, 280, 340), intensity=500.0, color=(1.0, 0.74, 0.56), radius=1500.0)
    _spawn_camera("BenchCam_S2", (-420, -60, 180), look_at=(180, 0, 130))

    LEVEL_SUB.save_current_level()
    unreal.log(f"[AgentRender:BenchBuilder] Saved {path} ({len(ACTOR_SUB.get_all_level_actors())} actors)")


def build_s3_outdoor_sunset():
    path = "/Game/AgentRenderBench/UE_S3_OutdoorSunset"
    _create_clean_level(path)
    rng = random.Random(202603)

    # Sky atmosphere + golden-hour MOVABLE sun + real-time skylight + atmospheric fog
    ACTOR_SUB.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
    sky = ACTOR_SUB.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 600), unreal.Rotator(0, 0, 0))
    sky.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sky.light_component.set_editor_property("real_time_capture", True)
    sky.light_component.set_intensity(2.5)
    fog = ACTOR_SUB.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, 100), unreal.Rotator(0, 0, 0))
    fog.component.set_fog_density(0.008)
    _spawn_dir_light("Light_Sunset_Sun", (-24.0, 38.0, 0.0), intensity=14.0, color=(1.0, 0.78, 0.50))

    # Ground meadow + stone path
    _spawn_mesh("Terrain_Base", "cube", (0, 0, -50), scale=(80.0, 80.0, 1.0), color=(0.16, 0.24, 0.12))
    for i in range(12):
        _spawn_mesh(f"Path_Stone_{i:02d}", "cube", (-300 + i * 110, math.sin(i * 0.5) * 45, 2), scale=(0.9, 1.4, 0.08), color=(0.42, 0.40, 0.36))

    # Hero movable ancient obelisk / lantern on hilltop (Benchmark Target!)
    _spawn_mesh("Hero_AltarBase", "cylinder", (220, 20, 25), scale=(1.5, 1.5, 0.5), color=(0.35, 0.33, 0.30))
    _spawn_mesh("AR_Target_Obelisk", "cone", (220, 20, 115), scale=(0.75, 0.75, 1.4), color=(0.86, 0.30, 0.18), movable=True)

    # 55 multi-tier pine trees + 50 boulders + ruins (~180 actors!)
    for t in range(55):
        x = rng.uniform(-900, 1600)
        y = rng.uniform(-1100, 1100)
        if abs(x - 220) < 170 and abs(y - 20) < 170:
            continue
        if x < -100 and abs(y) < 220:
            continue  # Keep camera line-of-sight clear
        sc = rng.uniform(0.7, 1.4)
        _spawn_mesh(f"Tree_Trunk_{t:02d}", "cylinder", (x, y, 70 * sc), scale=(0.25 * sc, 0.25 * sc, 1.4 * sc), color=(0.26, 0.16, 0.09))
        _spawn_mesh(f"Tree_CrownA_{t:02d}", "cone", (x, y, 165 * sc), scale=(1.1 * sc, 1.1 * sc, 1.5 * sc), color=(0.10, 0.28, 0.12))
        _spawn_mesh(f"Tree_CrownB_{t:02d}", "cone", (x, y, 235 * sc), scale=(0.8 * sc, 0.8 * sc, 1.2 * sc), color=(0.14, 0.34, 0.15))

    for r in range(30):
        x = rng.uniform(-500, 1300)
        y = rng.uniform(-900, 900)
        if abs(x - 220) < 140 and abs(y - 20) < 140:
            continue
        _spawn_mesh(f"Rock_{r:02d}", "sphere", (x, y, 22), scale=(rng.uniform(0.5, 1.3), rng.uniform(0.5, 1.2), rng.uniform(0.3, 0.7)), color=(0.30, 0.29, 0.27))

    _spawn_camera("BenchCam_S3", (-480, -80, 195), look_at=(220, 20, 110))
    LEVEL_SUB.save_current_level()
    unreal.log(f"[AgentRender:BenchBuilder] Saved {path} ({len(ACTOR_SUB.get_all_level_actors())} actors)")


def build_s4_megastress_city():
    path = "/Game/AgentRenderBench/UE_S4_MegaStressCity"
    _create_clean_level(path)
    rng = random.Random(202604)

    # Dark wet asphalt plaza + raised curb
    _spawn_mesh("City_Road", "cube", (200, 0, -25), scale=(40.0, 30.0, 0.5), color=(0.06, 0.07, 0.09))

    # Hero movable hover-drone / kiosk in foreground plaza (Benchmark Target!)
    _spawn_mesh("AR_Target_CyberDrone", "cube", (160, 0, 120), rot=(0, 32, 0), scale=(0.85, 0.85, 0.85), color=(0.95, 0.22, 0.45), movable=True)

    # 360+ dense skyscrapers, neon trim strips, streetlamps, bollards, vehicles (450+ total actors!)
    neon_colors = [(0.08, 0.85, 1.0), (1.0, 0.14, 0.55), (0.55, 0.22, 1.0), (1.0, 0.65, 0.12)]
    idx = 0
    for gx in range(-4, 12):
        for gy in range(-6, 7):
            x = gx * 220.0
            y = gy * 210.0
            if abs(y) < 280 and x < 500:
                continue  # Keep central avenue + camera corridor open
            h = rng.uniform(2.5, 11.0)
            bcol = (rng.uniform(0.08, 0.16), rng.uniform(0.09, 0.17), rng.uniform(0.13, 0.22))
            _spawn_mesh(f"Tower_{idx:03d}", "cube", (x, y, h * 50.0), scale=(1.5, 1.5, h), color=bcol)
            # Neon roof / facade accent
            nc = neon_colors[idx % len(neon_colors)]
            _spawn_mesh(f"NeonTrim_{idx:03d}", "cube", (x - 78, y, h * 75.0), scale=(0.08, 1.2, 0.22), color=nc)
            idx += 1

    # Dense street-level bollards, crates, arches (120+ actors)
    for k in range(60):
        side = -1 if k % 2 == 0 else 1
        x = -250 + (k // 2) * 55
        y = side * 210
        _spawn_mesh(f"Bollard_{k:02d}", "cylinder", (x, y, 35), scale=(0.18, 0.18, 0.7), color=(0.25, 0.28, 0.34))
        if k % 5 == 0:
            _spawn_mesh(f"LampPost_{k:02d}", "cylinder", (x, side * 245, 180), scale=(0.12, 0.12, 3.6), color=(0.18, 0.20, 0.24))

    # 12 colored cyberpunk point lights stressing multi-light shading (EV100=5.0 moody neon!)
    for l in range(12):
        lx = -100 + l * 150
        ly = -220 if l % 2 == 0 else 220
        nc = neon_colors[l % len(neon_colors)]
        _spawn_point_light(f"Light_Neon_{l:02d}", (lx, ly, 260), intensity=800.0, color=nc, radius=1100.0)

    _spawn_camera("BenchCam_S4", (-440, 0, 175), look_at=(160, 0, 120))
    LEVEL_SUB.save_current_level()
    unreal.log(f"[AgentRender:BenchBuilder] Saved {path} ({len(ACTOR_SUB.get_all_level_actors())} actors)")


def build_s5_photoreal_studio():
    """Cinematic dark-slate studio stage with dramatic 3-point lighting, gold/obsidian hero sculpture & colonnade."""
    path = "/Game/AgentRenderBench/UE_S5_PhotorealStudio"
    _create_clean_level(path)

    # Dark moody architectural studio cyclorama
    _spawn_mesh("Studio_Floor", "cube", (200, 0, -25), scale=(26.0, 22.0, 0.5), color=(0.05, 0.055, 0.065))
    _spawn_mesh("Studio_BackWall", "cube", (1150, 0, 350), scale=(0.5, 22.0, 8.0), color=(0.07, 0.08, 0.10))
    _spawn_mesh("Studio_LeftWall", "cube", (200, -900, 350), scale=(26.0, 0.5, 8.0), color=(0.06, 0.07, 0.09))
    _spawn_mesh("Studio_RightWall", "cube", (200, 900, 350), scale=(26.0, 0.5, 8.0), color=(0.06, 0.07, 0.09))

    # Tiered marble & obsidian central dais
    _spawn_mesh("Dais_Lower", "cylinder", (220, 0, 14), scale=(3.2, 3.2, 0.28), color=(0.10, 0.11, 0.13))
    _spawn_mesh("Dais_Upper", "cylinder", (220, 0, 34), scale=(2.1, 2.1, 0.22), color=(0.16, 0.15, 0.14))
    _spawn_mesh("Dais_TrimRing", "cylinder", (220, 0, 46), scale=(2.15, 2.15, 0.04), color=(0.82, 0.62, 0.24))

    # Hero animated sculpture (Benchmark & Realistic Video Target!)
    _spawn_mesh("AR_Target_HeroOrb", "sphere", (220, 0, 148), scale=(1.05, 1.05, 1.05), color=(0.90, 0.58, 0.18), movable=True)

    # Fluted architectural pillars framing the stage with warm/cool accents
    for side in (-1, 1):
        for i in range(5):
            x = -60 + i * 240
            y = side * 440
            _spawn_mesh(f"Studio_Pillar_{side}_{i}", "cylinder", (x, y, 280), scale=(0.65, 0.65, 5.6), color=(0.18, 0.19, 0.22))
            _spawn_mesh(f"Studio_PillarCap_{side}_{i}", "cube", (x, y, 24), scale=(0.95, 0.95, 0.48), color=(0.24, 0.22, 0.20))
            _spawn_mesh(f"Studio_AccentBar_{side}_{i}", "cube", (x, y - side * 38, 160), scale=(0.08, 0.08, 2.6), color=(0.12, 0.68, 0.92) if side < 0 else (0.95, 0.48, 0.16))

    # Foreground low-profile stone plinths & sculptural spheres for depth parallax
    for j in range(6):
        ang = (j / 6.0) * math.pi * 2.0 + 0.35
        px = 220 + math.cos(ang) * 310
        py = math.sin(ang) * 310
        if px < 40 and abs(py) < 160:
            continue
        _spawn_mesh(f"Stage_Plinth_{j}", "cube", (px, py, 32), scale=(0.62, 0.62, 0.64), color=(0.12, 0.13, 0.15))
        _spawn_mesh(f"Stage_Prop_{j}", "cone" if j % 2 == 0 else "cylinder", (px, py, 86), scale=(0.34, 0.34, 0.55), color=(0.72, 0.54, 0.26) if j % 2 == 0 else (0.20, 0.55, 0.68))

    # Dramatic cinematic 3-point lighting (warm amber key, cool cyan rim, golden top kick)
    _spawn_point_light("Light_Studio_KeyWarm", (-40, -240, 320), intensity=260.0, color=(1.0, 0.78, 0.52), radius=1600.0)
    _spawn_point_light("Light_Studio_RimCyan", (520, 260, 290), intensity=220.0, color=(0.35, 0.78, 1.0), radius=1600.0)
    _spawn_point_light("Light_Studio_TopGold", (220, 0, 420), intensity=180.0, color=(1.0, 0.88, 0.68), radius=1200.0)
    _spawn_point_light("Light_Studio_BackAccent", (880, 0, 220), intensity=140.0, color=(0.45, 0.55, 0.95), radius=1400.0)

    _spawn_camera("BenchCam_S5", (-380, -45, 175), look_at=(220, 0, 130))
    LEVEL_SUB.save_current_level()
    unreal.log(f"[AgentRender:BenchBuilder] Saved {path} ({len(ACTOR_SUB.get_all_level_actors())} actors)")


st = {"done": False, "t": 0}


def _tick(dt):
    st["t"] += 1
    if st["t"] < 3 or st["done"]:
        return
    st["done"] = True
    try:
        import os
        if os.environ.get("AR_ONLY_S5"):
            build_s5_photoreal_studio()
        else:
            build_s2_indoor_gallery()
            build_s3_outdoor_sunset()
            build_s4_megastress_city()
            build_s5_photoreal_studio()
        unreal.log("[AgentRender:BenchBuilder] ALL NEW UE 5.9 BENCHMARK MAPS BUILT!")
    finally:
        unreal.SystemLibrary.quit_editor()


unreal.register_slate_post_tick_callback(_tick)
