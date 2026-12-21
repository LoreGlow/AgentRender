"""
Blind Unseen 3D Scene Generator: `unseen_cyber_temple.blend` + Raw `.glb` / `.obj`
==================================================================================
Constructs a brand-new, unseen 440+ object 3D Cyber-Temple Sanctuary scene from scratch
using Blender 4.5 Python API for zero-context independent auditing of AgentRender v3.0.
"""
import math
import os
import random
import bpy
import bmesh
from mathutils import Euler, Vector

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUT_DIR, "unseen_cyber_temple.blend")
RAW_GLB_PATH = os.path.join(OUT_DIR, "unseen_shrine_raw.glb")
RAW_OBJ_PATH = os.path.join(OUT_DIR, "unseen_shrine_raw.obj")


def make_pbr_mat(
    name,
    base_color=(0.8, 0.8, 0.8),
    metallic=0.0,
    roughness=0.5,
    transmission=0.0,
    ior=1.50,
    emission_color=None,
    emission_strength=0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    tw = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
    if tw and transmission > 0.0:
        tw.default_value = transmission
    if emission_color is not None and emission_strength > 0.0:
        ec = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        es = bsdf.inputs.get("Emission Strength")
        if ec:
            ec.default_value = (*emission_color, 1.0)
        if es:
            es.default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_beveled_box_mesh(name, sx, sy, sz, mat):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(sx, sy, sz) * 0.08, segments=2, affect='EDGES')
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def make_fluted_column_mesh(name, radius, height, mat):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=16,
        radius1=radius * 1.06,
        radius2=radius * 0.92,
        depth=height,
    )
    # Subtle flute ridges on even vertices
    for v in bm.verts:
        ang = math.atan2(v.co.y, v.co.x)
        flute = 1.0 - 0.045 * (0.5 + 0.5 * math.cos(8.0 * ang))
        v.co.x *= flute
        v.co.y *= flute
        v.co.z += height * 0.5
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def make_rock_mesh(name, radius, seed, mat):
    rng = random.Random(seed)
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    for v in bm.verts:
        n = rng.uniform(0.76, 1.24)
        v.co.x *= n * 1.15
        v.co.y *= n * 0.95
        v.co.z *= rng.uniform(0.65, 1.10)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def make_crystal_spire_mesh(name, radius, height, mat):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=6,
        radius1=radius,
        radius2=radius * 0.12,
        depth=height,
    )
    for v in bm.verts:
        v.co.z += height * 0.5
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def make_glass_reliquary_mesh(name, radius, height, mat):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=18, radius=radius)
    for v in bm.verts:
        if v.co.z < 0.0:
            v.co.z *= 0.45
        else:
            v.co.z *= (height / radius) * 0.75
        v.co.z += radius * 0.45
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def make_hero_relic_mesh(name, mat):
    """Intricate faceted golden polyhedral relic with flat bottom at local z = -0.32."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.38)
    for v in bm.verts:
        r_xy = math.hypot(v.co.x, v.co.y)
        twist = 0.55 * v.co.z
        ca, sa = math.cos(twist), math.sin(twist)
        nx = v.co.x * ca - v.co.y * sa
        ny = v.co.x * sa + v.co.y * ca
        v.co.x, v.co.y = nx * 1.08, ny * 1.08
        if v.co.z < -0.32:
            v.co.z = -0.32
        elif v.co.z > 0.34:
            v.co.z *= 1.12
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.012, segments=1, affect='EDGES')
    for f in bm.faces:
        f.smooth = False
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return me


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.use_denoising = True
    scene.frame_start = 1
    scene.frame_end = 12
    scene.frame_set(1)

    rng = random.Random(20261220)

    # Materials
    mat_obsidian = make_pbr_mat("Mat_ObsidianTile", base_color=(0.09, 0.10, 0.13), metallic=0.18, roughness=0.42)
    mat_slate = make_pbr_mat("Mat_SlateTile", base_color=(0.14, 0.15, 0.18), metallic=0.08, roughness=0.56)
    mat_marble = make_pbr_mat("Mat_TempleMarble", base_color=(0.74, 0.72, 0.68), metallic=0.04, roughness=0.48)
    mat_bronze = make_pbr_mat("Mat_BrushedBronze", base_color=(0.82, 0.58, 0.26), metallic=0.92, roughness=0.23)
    mat_gold = make_pbr_mat("Mat_RelicGold", base_color=(0.98, 0.78, 0.28), metallic=0.96, roughness=0.15)
    mat_basalt = make_pbr_mat("Mat_BasaltRock", base_color=(0.16, 0.16, 0.17), metallic=0.02, roughness=0.84)
    mat_glass = make_pbr_mat(
        "Mat_DielectricGlass",
        base_color=(0.93, 0.98, 1.0),
        metallic=0.0,
        roughness=0.02,
        transmission=1.0,
        ior=1.52,
    )
    mat_crystal = make_pbr_mat(
        "Mat_CyanCrystal",
        base_color=(0.35, 0.88, 0.98),
        metallic=0.0,
        roughness=0.07,
        transmission=0.88,
        ior=1.58,
        emission_color=(0.10, 0.65, 0.90),
        emission_strength=0.45,
    )
    mat_neon = make_pbr_mat(
        "Mat_CyberNeon",
        base_color=(0.20, 0.95, 1.0),
        metallic=0.4,
        roughness=0.2,
        emission_color=(0.18, 0.90, 1.0),
        emission_strength=5.5,
    )

    # 1. Courtyard Floor Tiles: 16 x 14 = 224 instanced objects sharing 2 mesh prototypes
    tile_me_a = make_beveled_box_mesh("ProtoMesh_TileA", 0.96, 0.96, 0.14, mat_obsidian)
    tile_me_b = make_beveled_box_mesh("ProtoMesh_TileB", 0.96, 0.96, 0.14, mat_slate)
    for ix in range(16):
        for iy in range(14):
            x = (ix - 7.5) * 1.0
            y = (iy - 6.0) * 1.0
            z = -0.07 + rng.uniform(-0.012, 0.012)
            me = tile_me_a if (ix + iy) % 2 == 0 else tile_me_b
            obj = bpy.data.objects.new(f"Courtyard_Tile_{ix:02d}_{iy:02d}", me)
            obj.location = (x, y, z)
            obj.rotation_euler = (0.0, 0.0, (rng.randint(0, 3) * math.pi * 0.5))
            scene.collection.objects.link(obj)

    # 2. Sanctuary Colonnade: 48 pillars + 48 bronze capitals = 96 instanced objects
    col_me = make_fluted_column_mesh("ProtoMesh_TemplePillar", 0.24, 3.10, mat_marble)
    cap_me = make_beveled_box_mesh("ProtoMesh_BronzeCap", 0.64, 0.64, 0.22, mat_bronze)
    pillar_coords = []
    # Inner semi-circular arc (18 pillars) + outer grand arc (30 pillars) = 48 pillars
    for k in range(18):
        ang = math.radians(-15 + 210.0 * k / 17.0)
        pillar_coords.append((4.2 * math.cos(ang), 3.6 * math.sin(ang) + 0.6))
    for k in range(30):
        ang = math.radians(-25 + 230.0 * k / 29.0)
        pillar_coords.append((6.6 * math.cos(ang), 5.6 * math.sin(ang) + 0.8))

    for idx, (px, py) in enumerate(pillar_coords):
        p_obj = bpy.data.objects.new(f"Colonnade_Pillar_{idx:02d}", col_me)
        p_obj.location = (px, py, 0.0)
        p_obj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, math.pi * 2.0))
        scene.collection.objects.link(p_obj)

        c_obj = bpy.data.objects.new(f"Colonnade_Capital_{idx:02d}", cap_me)
        c_obj.location = (px, py, 3.21)
        c_obj.rotation_euler = (0.0, 0.0, math.atan2(py, px))
        scene.collection.objects.link(c_obj)

    # 3. Perimeter Basalt Rocks (64) & Crystal Spires (36) = 100 instanced objects
    rock_me_a = make_rock_mesh("ProtoMesh_BasaltA", 0.48, 101, mat_basalt)
    rock_me_b = make_rock_mesh("ProtoMesh_BasaltB", 0.36, 202, mat_basalt)
    for idx in range(64):
        ang = math.radians(-40 + 260.0 * idx / 63.0) + rng.uniform(-0.04, 0.04)
        rad = rng.uniform(5.2, 8.2)
        rx = rad * math.cos(ang)
        ry = rad * 0.85 * math.sin(ang) + 0.8
        r_obj = bpy.data.objects.new(f"Perimeter_Rock_{idx:02d}", rock_me_a if idx % 2 == 0 else rock_me_b)
        r_obj.location = (rx, ry, rng.uniform(0.08, 0.24))
        s = rng.uniform(0.75, 1.45)
        r_obj.scale = (s, s * rng.uniform(0.85, 1.15), s * rng.uniform(0.7, 1.25))
        r_obj.rotation_euler = (rng.uniform(0, 3.14), rng.uniform(0, 3.14), rng.uniform(0, 6.28))
        scene.collection.objects.link(r_obj)

    spire_me = make_crystal_spire_mesh("ProtoMesh_CrystalSpire", 0.16, 1.25, mat_crystal)
    for idx in range(36):
        ang = math.radians(-20 + 220.0 * idx / 35.0)
        rad = 4.95 if idx % 2 == 0 else 7.35
        sx = rad * math.cos(ang) + rng.uniform(-0.18, 0.18)
        sy = rad * 0.85 * math.sin(ang) + 0.7 + rng.uniform(-0.18, 0.18)
        sp_obj = bpy.data.objects.new(f"Crystal_Spire_{idx:02d}", spire_me)
        sp_obj.location = (sx, sy, 0.0)
        sc = rng.uniform(0.70, 1.35)
        sp_obj.scale = (sc, sc, sc * rng.uniform(0.85, 1.30))
        sp_obj.rotation_euler = (rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16), rng.uniform(0, 6.28))
        scene.collection.objects.link(sp_obj)

    # 4. Unique Static Architectural Props (8 single-user meshes)
    unique_specs = [
        ("Ground_SubPlane", (18.0, 18.0, 0.10), (0.0, 0.5, -0.19), mat_basalt),
        ("Altar_Step_Lower", (3.60, 2.60, 0.18), (0.0, 0.0, 0.09), mat_marble),
        ("Altar_Step_Upper", (2.70, 1.90, 0.18), (0.0, 0.0, 0.27), mat_obsidian),
        ("Sanctum_Back_Lintel", (4.80, 0.55, 0.36), (0.0, 3.85, 3.50), mat_bronze),
        ("Reliquary_Plinth_Left", (0.78, 0.78, 0.72), (-1.35, 0.15, 0.72), mat_marble),
        ("Reliquary_Plinth_Right", (0.78, 0.78, 0.72), (1.35, 0.15, 0.72), mat_marble),
        ("Obelisk_Left", (0.42, 0.42, 2.40), (-2.65, 1.25, 1.20), mat_obsidian),
        ("Obelisk_Right", (0.42, 0.42, 2.40), (2.65, 1.25, 1.20), mat_obsidian),
    ]
    for uname, dims, loc, umat in unique_specs:
        ume = make_beveled_box_mesh(f"Mesh_{uname}", dims[0], dims[1], dims[2], umat)
        uobj = bpy.data.objects.new(uname, ume)
        uobj.location = loc
        scene.collection.objects.link(uobj)

    # 5. Dielectric Refractive Glass Reliquary Domes (left & right of central altar)
    glass_me_l = make_glass_reliquary_mesh("Mesh_GlassDome_L", 0.34, 0.62, mat_glass)
    glass_l = bpy.data.objects.new("Glass_Reliquary_Left", glass_me_l)
    glass_l.location = (-1.35, 0.15, 1.08)
    scene.collection.objects.link(glass_l)

    glass_me_r = make_glass_reliquary_mesh("Mesh_GlassDome_R", 0.34, 0.62, mat_glass)
    glass_r = bpy.data.objects.new("Glass_Reliquary_Right", glass_me_r)
    glass_r.location = (1.35, 0.15, 1.08)
    scene.collection.objects.link(glass_r)

    # 6. Central Pedestal (`Sanctum_Pedestal`) + Floating Hero Object (`Cyber_Relic_Core`)
    ped_me = make_beveled_box_mesh("Mesh_Sanctum_Pedestal", 1.05, 1.05, 0.80, mat_bronze)
    ped_obj = bpy.data.objects.new("Sanctum_Pedestal", ped_me)
    # Upper step top is at z = 0.36; pedestal height = 0.80 -> center at z = 0.76 -> top at z = 1.16
    ped_obj.location = (0.0, 0.0, 0.76)
    scene.collection.objects.link(ped_obj)

    hero_me = make_hero_relic_mesh("Mesh_Cyber_Relic_Core", mat_gold)
    hero_obj = bpy.data.objects.new("Cyber_Relic_Core", hero_me)
    # Place hero intentionally floating above Sanctum_Pedestal by an unhardcoded offset
    secret_rng = random.Random(0xC7BE2026)
    floating_offset = round(secret_rng.uniform(0.42, 0.68), 3)
    # Hero local bottom is around -0.32 -> grounded center would be ~1.48; add floating_offset!
    hero_obj.location = (0.0, 0.0, 1.48 + floating_offset)
    scene.collection.objects.link(hero_obj)

    # 7. 12-Frame Animated Objects for Video Benchmark (`Sentinel_Halo_Ring` & `Sentinel_Prism_Orb`)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.88,
        minor_radius=0.055,
        major_segments=40,
        minor_segments=14,
        location=(0.0, 0.55, 2.25),
        rotation=(math.radians(72.0), 0.0, 0.0),
    )
    halo_obj = bpy.context.active_object
    halo_obj.name = "Sentinel_Halo_Ring"
    halo_obj.data.materials.append(mat_neon)

    orb_me = make_rock_mesh("Mesh_Sentinel_Orb", 0.22, 777, mat_crystal)
    orb_obj = bpy.data.objects.new("Sentinel_Prism_Orb", orb_me)
    scene.collection.objects.link(orb_obj)

    for f in range(1, 13):
        t = (f - 1) / 11.0
        scene.frame_set(f)
        halo_obj.location = (0.0, 0.55, 2.25 + 0.14 * math.sin(math.pi * t))
        halo_obj.rotation_euler = (math.radians(72.0), math.radians(24.0 * math.sin(math.pi * t)), math.radians(110.0 * t))
        halo_obj.keyframe_insert(data_path="location", frame=f)
        halo_obj.keyframe_insert(data_path="rotation_euler", frame=f)

        ang = math.radians(-38.0 + 76.0 * t)
        orb_obj.location = (1.65 * math.sin(ang), -0.85 * math.cos(ang) + 0.15, 1.62 + 0.22 * math.sin(2.0 * math.pi * t))
        orb_obj.rotation_euler = (t * 2.2, t * 1.8, t * 3.1)
        orb_obj.keyframe_insert(data_path="location", frame=f)
        orb_obj.keyframe_insert(data_path="rotation_euler", frame=f)

    scene.frame_set(1)

    # 8. Procedural World Sky
    world = bpy.data.worlds.new("CyberTemple_SkyWorld")
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    w_bg = wnt.nodes.new("ShaderNodeBackground")
    w_sky = wnt.nodes.new("ShaderNodeTexSky")
    if hasattr(w_sky, "sky_type"):
        try:
            w_sky.sky_type = 'HOSEK_WILKIE'
        except Exception:
            pass
    if hasattr(w_sky, "sun_elevation"):
        w_sky.sun_elevation = math.radians(24.0)
    if hasattr(w_sky, "sun_rotation"):
        w_sky.sun_rotation = math.radians(38.0)
    w_bg.inputs["Strength"].default_value = 0.65
    wnt.links.new(w_sky.outputs["Color"], w_bg.inputs["Color"])
    wnt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])
    scene.world = world

    # 9. Multiple Area & Point Lights
    def add_area_light(name, loc, target, energy, color, size):
        ld = bpy.data.lights.new(name=name, type='AREA')
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = (Vector(target) - Vector(loc)).normalized()
        lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        scene.collection.objects.link(lo)
        return lo

    add_area_light("Sun_Key_Area", (5.2, -5.4, 6.2), (0.0, 0.0, 1.3), 1500.0, (1.0, 0.91, 0.76), 3.6)
    add_area_light("Sky_Fill_Area", (-5.6, -4.2, 4.4), (0.0, 0.2, 1.2), 700.0, (0.58, 0.82, 1.0), 4.4)
    add_area_light("Sanctum_Rim_Area", (0.0, 5.2, 4.8), (0.0, 0.0, 1.4), 1100.0, (1.0, 0.80, 0.58), 3.8)

    for pname, ploc, pcol in [
        ("Altar_Point_Left", (-1.35, -0.55, 1.85), (0.30, 0.90, 1.0)),
        ("Altar_Point_Right", (1.35, -0.55, 1.85), (0.30, 0.90, 1.0)),
    ]:
        pd = bpy.data.lights.new(name=pname, type='POINT')
        pd.energy = 140.0
        pd.color = pcol
        pd.shadow_soft_size = 0.25
        po = bpy.data.objects.new(pname, pd)
        po.location = ploc
        scene.collection.objects.link(po)

    # 10. Active Camera (`Sanctum_Camera`)
    cam_data = bpy.data.cameras.new("Sanctum_Camera")
    cam_data.lens = 40.0
    cam_obj = bpy.data.objects.new("Sanctum_Camera", cam_data)
    cam_obj.location = (0.0, -7.2, 3.05)
    cam_dir = (Vector((0.0, 0.2, 1.42)) - cam_obj.location).normalized()
    cam_obj.rotation_euler = cam_dir.to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    bpy.context.view_layer.update()
    mesh_count = sum(1 for o in scene.objects if o.type == 'MESH')
    light_count = sum(1 for o in scene.objects if o.type == 'LIGHT')
    total_count = len(scene.objects)

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[SceneGen] Saved {BLEND_PATH} | Total={total_count}, Meshes={mesh_count}, Lights={light_count}")

    # 11. Export Raw Camera-less, Light-less `.glb` and `.obj` for Test 4 Zero-Config Ingestion
    for o in list(scene.objects):
        if o.type in ('CAMERA', 'LIGHT'):
            bpy.data.objects.remove(o, do_unlink=True)
        elif o.animation_data is not None:
            o.animation_data_clear()
    scene.camera = None
    scene.world = None
    bpy.context.view_layer.update()

    bpy.ops.export_scene.gltf(
        filepath=RAW_GLB_PATH,
        export_format='GLB',
        export_cameras=False,
        export_lights=False,
    )
    bpy.ops.wm.obj_export(
        filepath=RAW_OBJ_PATH,
        export_materials=True,
    )
    print(f"[SceneGen] Exported camera-less/light-less raw assets: {RAW_GLB_PATH}, {RAW_OBJ_PATH}")


if __name__ == "__main__":
    build_scene()
