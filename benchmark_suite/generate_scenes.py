"""
AgentRender-Bench Scene Generator
=================================
Deterministically generates 3 diverse standardized .blend scenes to complement
S1_Outdoor_Foliage (RainySanctuary_v4_Clean.blend):
  - S2_Indoor_CornellGlass.blend : High-bounce indoor studio + glass/mirror spheres
  - S3_Arch_Daylight.blend       : Daylight courtyard + hard sun shadows + metallic pillars
  - S4_Hero_CloseUp.blend        : Macro pedestal + rim lighting + shallow DoF
"""
import bpy
import bmesh
import math
import os
from mathutils import Vector

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes")
os.makedirs(OUT_DIR, exist_ok=True)


def reset_scene():
    bpy.ops.wm.read_homefile(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'GPU'
    s.cycles.use_denoising = True
    s.cycles.samples = 16
    s.render.resolution_x = 960
    s.render.resolution_y = 540
    s.view_settings.view_transform = 'AgX'
    return s


def make_mat(name, color, metallic=0.0, roughness=0.5, transmission=0.0, emission=None, em_str=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if emission and em_str > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return m


def add_mesh(name, bm, mat, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), smooth=False):
    me = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(me); bm.free()
    if smooth:
        for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new(name, me)
    o.location = loc; o.rotation_euler = rot; o.scale = scale
    if mat: o.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(o)
    return o


def add_box(name, size, loc, mat, rot=(0, 0, 0)):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)
    return add_mesh(name, bm, mat, loc, rot, size)


def add_sphere(name, r, loc, mat, sub=3):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
    return add_mesh(name, bm, mat, loc, smooth=True)


def add_cam(loc, tgt, lens=35.0, fstop=4.0):
    cd = bpy.data.cameras.new("BenchCam")
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.focus_distance = (Vector(tgt) - Vector(loc)).length
    cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new("BenchCam", cd)
    co.location = loc
    co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.collection.objects.link(co)
    bpy.context.scene.camera = co
    return co


def build_s2_indoor_cornell():
    s = reset_scene()
    m_white = make_mat("M_White", (0.78, 0.78, 0.76), roughness=0.75)
    m_red = make_mat("M_RedWall", (0.68, 0.14, 0.12), roughness=0.72)
    m_teal = make_mat("M_TealWall", (0.12, 0.48, 0.56), roughness=0.72)
    m_glass = make_mat("M_Glass", (0.95, 0.98, 1.0), roughness=0.04, transmission=0.95)
    m_chrome = make_mat("M_Chrome", (0.92, 0.92, 0.95), metallic=0.98, roughness=0.06)
    m_gold = make_mat("M_Gold", (0.92, 0.72, 0.28), metallic=0.95, roughness=0.20)

    # Cornell box room (6x6x4.5m)
    add_box("Support_Floor", (6.0, 6.0, 0.2), (0, 0, -0.1), m_white)
    add_box("Wall_Ceiling", (6.0, 6.0, 0.2), (0, 0, 4.5), m_white)
    add_box("Wall_Back", (6.0, 0.2, 4.5), (0, 3.0, 2.25), m_white)
    add_box("Wall_Left", (0.2, 6.0, 4.5), (-3.0, 0, 2.25), m_red)
    add_box("Wall_Right", (0.2, 6.0, 4.5), (3.0, 0, 2.25), m_teal)

    # Hero pedestal + target glass/chrome objects
    add_box("Support_Pedestal", (1.2, 1.2, 0.8), (-0.7, 0.5, 0.4), m_white)
    add_sphere("Hero_Target", 0.42, (-0.7, 0.5, 1.26), m_glass)   # slightly floating by 4cm for grounding task
    add_sphere("Prop_Chrome", 0.52, (1.1, 1.1, 0.52), m_chrome)
    add_box("Prop_GoldBlock", (0.7, 0.7, 1.1), (1.2, -0.6, 0.55), m_gold, rot=(0, 0, 0.45))

    # Overhead softbox area light + subtle accent light
    ld = bpy.data.lights.new("Light_Main", type='AREA')
    ld.energy = 260.0; ld.size = 2.4; ld.color = (1.0, 0.96, 0.90)
    lo = bpy.data.objects.new("Light_Main", ld); lo.location = (0, 0.2, 4.25)
    s.collection.objects.link(lo)

    ld2 = bpy.data.lights.new("Light_Accent", type='POINT')
    ld2.energy = 60.0; ld2.color = (0.85, 0.92, 1.0)
    lo2 = bpy.data.objects.new("Light_Accent", ld2); lo2.location = (-1.6, -1.2, 1.8)
    s.collection.objects.link(lo2)

    add_cam((0.0, -4.4, 1.85), (0.0, 0.4, 1.25), lens=32.0, fstop=5.6)
    p = os.path.join(OUT_DIR, "S2_Indoor_CornellGlass.blend")
    bpy.ops.wm.save_as_mainfile(filepath=p)
    print("Saved:", p)


def build_s3_arch_daylight():
    s = reset_scene()
    m_stone = make_mat("M_CourtyardStone", (0.52, 0.50, 0.46), roughness=0.68)
    m_marble = make_mat("M_Marble", (0.82, 0.80, 0.76), roughness=0.24)
    m_bronze = make_mat("M_Bronze", (0.76, 0.54, 0.26), metallic=0.92, roughness=0.28)
    m_water = make_mat("M_PoolWater", (0.08, 0.22, 0.28), roughness=0.04, metallic=0.1)

    add_box("Support_Ground", (24.0, 24.0, 0.4), (0, 0, -0.2), m_stone)
    add_box("Pool_Surface", (5.5, 8.0, 0.05), (0, 2.5, 0.025), m_water)

    # Colonnade pillars casting crisp hard daylight shadows
    for side in (-4.2, 4.2):
        for y in (-3.0, 0.0, 3.0, 6.0, 9.0):
            bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=0.38, radius2=0.34, depth=4.8)
            add_mesh(f"Col_{side}_{y}", bm, m_marble, (side, y, 2.4), smooth=True)
        add_box(f"Beam_{side}", (0.9, 13.5, 0.55), (side, 3.0, 5.05), m_marble)

    # Hero bronze statue monolith on marble plinth
    add_box("Support_Plinth", (1.6, 1.6, 0.6), (0.0, 2.5, 0.3), m_marble)
    add_box("Hero_Target", (0.55, 0.55, 1.85), (0.0, 2.5, 1.58), m_bronze, rot=(0, 0, 0.35))

    # Bright daylight sun + blue sky world
    sun = bpy.data.lights.new("Light_Main", type='SUN')
    sun.energy = 4.5; sun.color = (1.0, 0.94, 0.84); sun.angle = math.radians(1.0)
    so = bpy.data.objects.new("Light_Main", sun); so.rotation_euler = (math.radians(48), math.radians(12), math.radians(-52))
    s.collection.objects.link(so)

    w = bpy.data.worlds.new("SkyWorld"); s.world = w; w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.32, 0.54, 0.88, 1.0)
    bg.inputs["Strength"].default_value = 0.75

    add_cam((-2.8, -7.8, 2.2), (0.0, 2.5, 1.6), lens=32.0, fstop=8.0)
    p = os.path.join(OUT_DIR, "S3_Arch_Daylight.blend")
    bpy.ops.wm.save_as_mainfile(filepath=p)
    print("Saved:", p)


def build_s4_hero_closeup():
    s = reset_scene()
    m_slate = make_mat("M_DarkSlate", (0.07, 0.08, 0.10), roughness=0.28, metallic=0.1)
    m_brass = make_mat("M_BrushedBrass", (0.88, 0.66, 0.28), metallic=0.96, roughness=0.22)
    m_core = make_mat("M_EmissiveCore", (0.12, 0.75, 1.0), roughness=0.1, emission=(0.12, 0.78, 1.0), em_str=5.5)

    add_box("Support_Table", (8.0, 8.0, 0.2), (0, 0, -0.1), m_slate)
    add_box("Back_Wall", (8.0, 0.2, 5.0), (0, 3.0, 2.5), m_slate)

    # Pedestal + Hero ornate artifact (macro close-up -> tests larger ROI coverage)
    bm_p = bmesh.new(); bmesh.ops.create_cone(bm_p, cap_ends=True, segments=32, radius1=0.65, radius2=0.55, depth=0.35)
    add_mesh("Support_Pedestal", bm_p, m_slate, (0, 0, 0.175), smooth=True)

    bm_h = bmesh.new(); bmesh.ops.create_icosphere(bm_h, subdivisions=2, radius=0.45)
    add_mesh("Hero_Target", bm_h, m_brass, (0, 0, 0.85), scale=(0.8, 0.8, 1.25))
    add_sphere("Artifact_Core", 0.22, (0, 0, 0.85), m_core)

    # 3-point dramatic studio lighting
    for name, loc, energy, col, sz in [
        ("Light_Main", (-2.2, -2.0, 2.4), 220.0, (1.0, 0.85, 0.68), 1.4),
        ("Light_Rim", (2.4, 1.8, 2.0), 340.0, (0.45, 0.78, 1.0), 1.0),
        ("Light_Fill", (1.8, -2.4, 1.1), 75.0, (0.85, 0.90, 1.0), 2.0),
    ]:
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy = energy; ld.color = col; ld.size = sz
        lo = bpy.data.objects.new(name, ld); lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.85)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        s.collection.objects.link(lo)

    w = bpy.data.worlds.new("DarkStudio"); s.world = w; w.use_nodes = True
    w.node_tree.nodes.get("Background").inputs["Color"].default_value = (0.01, 0.015, 0.025, 1.0)

    add_cam((0.35, -2.45, 1.05), (0.0, 0.0, 0.80), lens=50.0, fstop=2.2)
    p = os.path.join(OUT_DIR, "S4_Hero_CloseUp.blend")
    bpy.ops.wm.save_as_mainfile(filepath=p)
    print("Saved:", p)


if __name__ == "__main__":
    build_s2_indoor_cornell()
    build_s3_arch_daylight()
    build_s4_hero_closeup()
    print("All 3 procedural benchmark scenes generated successfully.")
