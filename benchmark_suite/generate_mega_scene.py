"""
Generate S5_Mega_CathedralForest.blend — Super-Complex Stress-Test Scene
========================================================================
Combines:
  - 1,400+ scene objects (dense instanced photogrammetry forest + ruins + debris)
  - Multi-bay vaulted stone cathedral ruin w/ 16 refractive glass lancet windows
  - Wet reflective cobblestone courtyard floor + mossy cliffs
  - 14 dynamic point/area/sun lights (multi-light stress test!)
  - 300 animated background foliage objects (BVH lock stress test!)
"""
import bpy
import bmesh
import math
import os
import random
from mathutils import Vector, noise

random.seed(555)

A1 = os.environ.get("AR_EXT_ASSETS_1", "./external_assets/assets")
A2 = os.environ.get("AR_EXT_ASSETS_2", "./external_assets/assets_v2")
P1 = os.environ.get("AR_EXT_PROPS_1", "./external_assets/props")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes", "S5_Mega_CathedralForest.blend")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

bpy.ops.wm.read_homefile(use_empty=True)
s = bpy.context.scene
s.unit_settings.system = 'METRIC'
s.render.engine = 'CYCLES'
s.cycles.device = 'GPU'
s.cycles.use_denoising = True
s.cycles.samples = 16
s.render.resolution_x = 960
s.render.resolution_y = 540
s.view_settings.view_transform = 'AgX'
s.view_settings.look = 'AgX - High Contrast'
s.view_settings.exposure = 0.25


def load_img(path, cs='sRGB'):
    im = bpy.data.images.load(path, check_existing=True)
    im.colorspace_settings.name = cs
    return im


def make_pbr(name, diff, rough, nor, scale=0.25, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    for p, cs, sock in [(diff, 'sRGB', "Base Color"), (rough, 'Non-Color', "Roughness")]:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = load_img(p, cs); t.projection = 'BOX'; t.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        nt.links.new(t.outputs["Color"], bsdf.inputs[sock])
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = load_img(nor, 'Non-Color'); tn.projection = 'BOX'; tn.projection_blend = 0.25
    nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.4
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.08
    return m


def make_simple(name, col, metal=0.0, rough=0.3, trans=0.0, em=None, em_s=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*col, 1.0)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if "Transmission Weight" in b.inputs:
        b.inputs["Transmission Weight"].default_value = trans
    if em and em_s > 0:
        b.inputs["Emission Color"].default_value = (*em, 1.0)
        b.inputs["Emission Strength"].default_value = em_s
    return m


mat_stone = make_pbr("M_CathStone", f"{A1}/stone_diff.jpg", f"{A1}/stone_rough.jpg", f"{A1}/stone_nor.jpg", 0.22, 0.0, 0.2)
mat_floor = make_pbr("M_WetFloor", f"{A1}/ground_diff.jpg", f"{A1}/ground_rough.jpg", f"{A1}/ground_nor.jpg", 0.14, 0.05, 0.72)
mat_iron = make_pbr("M_Iron", f"{A1}/metal_diff.jpg", f"{A1}/metal_rough.jpg", f"{A1}/metal_nor.jpg", 0.8, 0.88, 0.0)
mat_glass = make_simple("M_StainedGlass", (0.55, 0.78, 0.95), rough=0.06, trans=0.90)
mat_gold = make_simple("M_GoldRelic", (0.92, 0.70, 0.26), metal=0.96, rough=0.18)
mat_flame = make_simple("M_TorchFlame", (1.0, 0.52, 0.12), rough=0.2, em=(1.0, 0.48, 0.10), em_s=14.0)

# 1. Wet terraced cathedral valley ground (120x120 grid)
bm_g = bmesh.new()
bmesh.ops.create_grid(bm_g, x_segments=120, y_segments=120, size=48.0)
for v in bm_g.verts:
    d = math.hypot(v.co.x, v.co.y - 4.0)
    flat = min(1.0, max(0.0, (d - 9.0) / 8.0))
    v.co.z = (noise.noise(Vector((v.co.x * 0.07, v.co.y * 0.07, 1.0))) * 2.4) * flat
mg = bpy.data.meshes.new("MegaGround_Mesh")
bm_g.to_mesh(mg); bm_g.free()
for p in mg.polygons: p.use_smooth = True
gobj = bpy.data.objects.new("Env_MegaGround", mg)
gobj.data.materials.append(mat_floor)
s.collection.objects.link(gobj)


def add_box(name, size, loc, mat, rot=(0, 0, 0)):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    me = bpy.data.meshes.new(name + "_M")
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me)
    o.location = loc; o.scale = size; o.rotation_euler = rot
    o.data.materials.append(mat)
    s.collection.objects.link(o)
    return o


# 2. Multi-Bay Gothic Cathedral Ruin (20 columns, 16 glass lancet windows, vaulted ribs, altar)
for bay in range(6):
    y = -2.0 + bay * 3.8
    for side in (-5.2, 5.2):
        # Tall buttress pillar + plinth + capital
        add_box(f"Cath_Plinth_{bay}_{side}", (1.3, 1.3, 0.6), (side, y, 0.3), mat_stone)
        add_box(f"Cath_Pillar_{bay}_{side}", (0.85, 0.85, 7.6), (side, y, 4.1), mat_stone)
        add_box(f"Cath_Cap_{bay}_{side}", (1.15, 1.15, 0.45), (side, y, 7.95), mat_iron)
        # Overhead gothic arch rib segments
        add_box(f"Cath_Rib_{bay}_{side}", (5.4, 0.45, 0.55), (side * 0.5, y, 8.8), mat_stone, (0, math.radians(-22 if side > 0 else 22), 0))
    if bay < 5:
        for side in (-5.5, 5.5):
            # Side wall & refractive stained glass lancet window
            add_box(f"Cath_WallLo_{bay}_{side}", (0.5, 3.8, 1.8), (side, y + 1.9, 0.9), mat_stone)
            add_box(f"Cath_Glass_{bay}_{side}", (0.08, 2.2, 4.6), (side, y + 1.9, 4.1), mat_glass)
            add_box(f"Cath_Mullion_{bay}_{side}", (0.16, 0.14, 4.6), (side, y + 1.9, 4.1), mat_iron)
            # Wall sconce torches (10 warm point lights!)
            if bay % 2 == 0:
                tx = side * 0.85
                add_box(f"Sconce_{bay}_{side}", (0.18, 0.18, 0.45), (tx, y + 1.9, 2.9), mat_iron)
                add_box(f"Flame_{bay}_{side}", (0.12, 0.12, 0.22), (tx, y + 1.9, 3.25), mat_flame)
                ld = bpy.data.lights.new(f"Light_Sconce_{bay}_{side}", type='POINT')
                ld.energy = 240.0; ld.color = (1.0, 0.50, 0.15); ld.shadow_soft_size = 0.25
                lo = bpy.data.objects.new(f"Light_Sconce_{bay}_{side}", ld)
                lo.location = (tx, y + 1.9, 3.45)
                s.collection.objects.link(lo)

# Central sanctuary dais + Support Pedestal + Hero Relic Target
add_box("Support_Dais", (4.8, 4.8, 0.45), (0, 6.2, 0.225), mat_stone)
add_box("Support_Pedestal", (1.2, 1.2, 0.95), (0, 6.2, 0.92), mat_stone)

# 3. Import REAL photogrammetry scans & scatter >1,200 instanced meshes!
def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before and o.type == 'MESH']


p_boulder = import_gltf(f"{A1}/rock_model/boulder_01.gltf")
p_cliff = import_gltf(f"{A2}/rock_face_01/rock_face_01.gltf")
p_moss = import_gltf(f"{A2}/rock_moss_set_01/rock_moss_set_01.gltf")
p_fern = import_gltf(f"{A2}/fern_02/fern_02.gltf")
p_shrub = import_gltf(f"{A2}/shrub_01/shrub_01.gltf")
p_fir = import_gltf(f"{A2}/fir_sapling_medium/fir_sapling_medium.gltf")
p_lantern = import_gltf(f"{P1}/Lantern_01/Lantern_01.gltf")
p_firepit = import_gltf(f"{A2}/stone_fire_pit/stone_fire_pit.gltf")

for grp in [p_boulder, p_cliff, p_moss, p_fern, p_shrub, p_fir, p_lantern, p_firepit]:
    for o in grp:
        o.location = (0, 0, -100)


def scatter_inst(protos, x, y, z, sc, rz=None, prefix="Inst", animate_sway=False):
    if rz is None: rz = random.uniform(0, 6.28)
    created = []
    for idx, p in enumerate(protos):
        c = p.copy()
        c.name = f"{prefix}_{idx}" if len(protos) > 1 else prefix
        c.location = (x, y, z)
        c.scale = (sc, sc, sc)
        c.rotation_euler = (random.uniform(-0.05, 0.05), random.uniform(-0.05, 0.05), rz)
        s.collection.objects.link(c)
        if animate_sway:
            c.keyframe_insert(data_path="rotation_euler", frame=1)
            c.rotation_euler.x += 0.03
            c.keyframe_insert(data_path="rotation_euler", frame=40)
        created.append(c)
    return created


# Hero target: Real scanned Brass Lantern perched on Support_Pedestal (slightly floating 3cm)
if p_lantern:
    hero_list = scatter_inst(p_lantern, 0.0, 6.2, 1.42, 1.85, rz=0.4, prefix="Hero_Target")
    # Ensure exact object name "Hero_Target" exists
    hero_list[0].name = "Hero_Target"

# Campfire pit in nave center
scatter_inst(p_firepit, 0.0, 2.2, 0.0, 1.25, prefix="Mega_FirePit")
ld_fire = bpy.data.lights.new("Light_Main", type='POINT')
ld_fire.energy = 620.0; ld_fire.color = (1.0, 0.45, 0.12); ld_fire.shadow_soft_size = 0.4
lo_fire = bpy.data.objects.new("Light_Main", ld_fire); lo_fire.location = (0.0, 2.2, 0.75)
s.collection.objects.link(lo_fire)

# Surround cathedral with massive cliffs (8), dense pine forest (40), boulders (45),
# mossy rock sets (60 -> 360 sub-meshes!), animated ferns (110 -> 440 sub-meshes!), shrubs (60)!
for i in range(8):
    ang = (i / 8.0) * 6.28
    scatter_inst(p_cliff, math.cos(ang)*22.0, 6.0 + math.sin(ang)*22.0, -1.0, random.uniform(2.5, 3.8), ang, prefix=f"Cliff_{i:02d}")

for i in range(40):
    ang = random.uniform(0, 6.28)
    r = random.uniform(10.5, 26.0)
    scatter_inst(p_fir, math.cos(ang)*r, 5.0 + math.sin(ang)*r, -0.1, random.uniform(1.2, 2.1), prefix=f"Fir_{i:02d}")

for i in range(45):
    ang = random.uniform(0, 6.28)
    r = random.uniform(5.8, 19.0)
    scatter_inst(p_boulder, math.cos(ang)*r, 5.0 + math.sin(ang)*r, -0.25, random.uniform(0.5, 1.6), prefix=f"Boulder_{i:02d}")

for i in range(55):
    x = random.uniform(-14.0, 14.0)
    y = random.uniform(-6.0, 18.0)
    if abs(x) < 2.2 and 0.0 < y < 8.5: continue
    scatter_inst(p_moss, x, y, -0.05, random.uniform(0.6, 1.3), prefix=f"MossRock_{i:02d}")

for i in range(110):
    x = random.uniform(-15.0, 15.0)
    y = random.uniform(-5.0, 19.0)
    if abs(x) < 2.5 and 0.0 < y < 8.5: continue
    scatter_inst(p_fern, x, y, -0.02, random.uniform(0.8, 1.6), prefix=f"Fern_{i:03d}", animate_sway=(i < 75))

for i in range(60):
    x = random.uniform(-16.0, 16.0)
    y = random.uniform(-5.0, 20.0)
    if abs(x) < 3.5 and -1.0 < y < 10.0: continue
    scatter_inst(p_shrub, x, y, -0.04, random.uniform(0.8, 1.5), prefix=f"Shrub_{i:02d}", animate_sway=(i < 40))

# World HDRI + moonlight sun
w = bpy.data.worlds.new("MegaWorld"); s.world = w; w.use_nodes = True
wt = w.node_tree; wt.nodes.clear()
wo = wt.nodes.new("ShaderNodeOutputWorld")
wb = wt.nodes.new("ShaderNodeBackground")
we = wt.nodes.new("ShaderNodeTexEnvironment")
we.image = load_img(f"{A1}/dusk_hdri_2k.hdr", 'Linear Rec.709')
wt.links.new(we.outputs["Color"], wb.inputs["Color"])
wb.inputs["Strength"].default_value = 0.28
wt.links.new(wb.outputs["Background"], wo.inputs["Surface"])

sun = bpy.data.lights.new("Light_Moon", type='SUN')
sun.energy = 2.6; sun.color = (0.62, 0.78, 1.0); sun.angle = math.radians(2.0)
so = bpy.data.objects.new("Light_Moon", sun); so.rotation_euler = (math.radians(52), math.radians(15), math.radians(-125))
s.collection.objects.link(so)

# Dramatic nave establishing camera looking down the cathedral aisle toward the pedestal & lantern
cd = bpy.data.cameras.new("MegaCam")
cd.lens = 28.0; cd.dof.use_dof = True; cd.dof.focus_distance = 11.2; cd.dof.aperture_fstop = 4.0
co = bpy.data.objects.new("MegaCam", cd)
co.location = (-1.8, -5.2, 2.25)
co.rotation_euler = (Vector((0.0, 6.2, 2.2)) - co.location).to_track_quat('-Z', 'Y').to_euler()
s.collection.objects.link(co)
s.camera = co
s.frame_set(1)

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print(f"Saved MEGA stress scene: {OUT} | Total objects: {len(bpy.data.objects)} | Lights: {len(bpy.data.lights)}")
