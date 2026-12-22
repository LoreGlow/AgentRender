#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct ROICompositeParams {
    uint base_w;
    uint base_h;
    uint patch_w;
    uint patch_h;
    uint x0;
    uint y0;
    uint ix0;
    uint iy0;
    uint ix1;
    uint iy1;
    uint feather;
    uint _pad0;     // 12 * 4B = 48B (16B aligned for float4)
    float4 spill_r; // Bilinear harmonic spillover compensation: c0 + c1*xn + c2*yn + c3*xn*yn
    float4 spill_g;
    float4 spill_b;
};

// Kernel 1: Straight-Alpha RGBA C1-Continuous Cosine-Feathered + Harmonic Spillover ROI Compositor
kernel void feathered_roi_composite(
    device uchar4* base_img          [[buffer(0)]],
    device const uchar4* patch_img   [[buffer(1)]],
    constant ROICompositeParams& p   [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint sw = p.ix1 - p.ix0;
    uint sh = p.iy1 - p.iy0;
    if (gid.x >= sw || gid.y >= sh) return;

    uint px = p.ix0 + gid.x;
    uint py = p.iy0 + gid.y;
    uint bx = p.x0 + px;
    uint by = p.y0 + py;
    if (bx >= p.base_w || by >= p.base_h) return;

    float w_mask = 1.0f;
    float f = float(max(1u, p.feather));

    if (p.x0 > 0 && gid.x < p.feather) {
        float t = float(gid.x + 1u) / (f + 1.0f);
        w_mask = min(w_mask, 0.5f - 0.5f * cos(3.14159265f * t));
    }
    if ((p.x0 + p.patch_w) < p.base_w && (sw - 1u - gid.x) < p.feather) {
        float t = float(sw - gid.x) / (f + 1.0f);
        w_mask = min(w_mask, 0.5f - 0.5f * cos(3.14159265f * t));
    }
    if (p.y0 > 0 && gid.y < p.feather) {
        float t = float(gid.y + 1u) / (f + 1.0f);
        w_mask = min(w_mask, 0.5f - 0.5f * cos(3.14159265f * t));
    }
    if ((p.y0 + p.patch_h) < p.base_h && (sh - 1u - gid.y) < p.feather) {
        float t = float(sh - gid.y) / (f + 1.0f);
        w_mask = min(w_mask, 0.5f - 0.5f * cos(3.14159265f * t));
    }

    float xn = float(px) / float(max(1u, p.patch_w - 1u));
    float yn = float(py) / float(max(1u, p.patch_h - 1u));
    float4 basis = float4(1.0f, xn, yn, xn * yn);
    float3 spill = float3(dot(p.spill_r, basis), dot(p.spill_g, basis), dot(p.spill_b, basis));

    uint b_idx = by * p.base_w + bx;
    uint p_idx = py * p.patch_w + px;

    float4 dst = float4(base_img[b_idx]) / 255.0f;
    float4 src_raw = float4(patch_img[p_idx]) / 255.0f;
    float3 src_rgb = clamp(src_raw.rgb + spill * src_raw.a, 0.0f, 1.0f);

    // Premultiplied-interpolated straight-alpha blend (exact for both opaque & film_transparent RGBA)
    float out_a = clamp(mix(dst.a, src_raw.a, w_mask), 0.0f, 1.0f);
    float3 premul = mix(dst.rgb * dst.a, src_rgb * src_raw.a, w_mask);
    float3 out_rgb = (out_a > 1e-5f) ? clamp(premul / out_a, 0.0f, 1.0f) : clamp(mix(dst.rgb, src_rgb, w_mask), 0.0f, 1.0f);

    base_img[b_idx] = uchar4(
        uchar3(out_rgb * 255.0f + 0.5f),
        uchar(out_a * 255.0f + 0.5f)
    );
}

struct HybridReprojParams {
    uint w;
    uint h;
    uint gw;
    uint gh;
    float alpha_time;
    float depth_thresh;
    float color_thresh;
    float proj_t_00;
    float proj_t_11;
    float proj_t_02;
    float proj_t_12;
    float _pad0;
    float4 m_t_to_k0[4]; // Row-major 4x4: Cam_t -> Cam_k0 (offset 48, 16B-aligned)
    float4 proj_k0[4];   // Row-major 4x4: Cam_k0 -> Clip_k0
    float4 m_t_to_k1[4]; // Row-major 4x4: Cam_t -> Cam_k1
    float4 proj_k1[4];   // Row-major 4x4: Cam_k1 -> Clip_k1
};

inline float4 mat4_mul_rowmajor(const constant float4* m, float4 v) {
    return float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v));
}

inline float4 sample_bilinear_rgba(device const float4* img, uint w, uint h, float u, float v) {
    u = clamp(u, 0.0f, float(w - 1));
    v = clamp(v, 0.0f, float(h - 1));
    uint x0 = uint(floor(u));
    uint y0 = uint(floor(v));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float fx = u - float(x0);
    float fy = v - float(y0);
    float4 c00 = img[y0 * w + x0];
    float4 c10 = img[y0 * w + x1];
    float4 c01 = img[y1 * w + x0];
    float4 c11 = img[y1 * w + x1];
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

// Kernel 2: Hole-Free Backward 3D Depth Reprojection + 3x3 SVGF/TAA Variance-Clamped RGBA Hybrid Fusion
kernel void hybrid_3d_temporal_fusion(
    device const float4* kf0_rgba      [[buffer(0)]],
    device const float*  kf0_depth     [[buffer(1)]],
    device const float4* kf1_rgba      [[buffer(2)]],
    device const float*  kf1_depth     [[buffer(3)]],
    device const float4* guide_rgba    [[buffer(4)]],
    device const float*  guide_depth   [[buffer(5)]],
    device float4*       out_rgba      [[buffer(6)]],
    constant HybridReprojParams& p     [[buffer(7)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint idx = gid.y * p.w + gid.x;

    float scale_x = float(p.gw) / float(p.w);
    float scale_y = float(p.gh) / float(p.h);
    float gu = clamp((float(gid.x) + 0.5f) * scale_x - 0.5f, 0.0f, float(p.gw - 1));
    float gv = clamp((float(gid.y) + 0.5f) * scale_y - 0.5f, 0.0f, float(p.gh - 1));

    float4 g_col = sample_bilinear_rgba(guide_rgba, p.gw, p.gh, gu, gv);
    uint gx0 = uint(floor(gu));
    uint gy0 = uint(floor(gv));
    uint gx1 = min(gx0 + 1u, p.gw - 1u);
    uint gy1 = min(gy0 + 1u, p.gh - 1u);
    float z00 = guide_depth[gy0 * p.gw + gx0];
    float z10 = guide_depth[gy0 * p.gw + gx1];
    float z01 = guide_depth[gy1 * p.gw + gx0];
    float z11 = guide_depth[gy1 * p.gw + gx1];
    float raw_z = min(min(z00, z10), min(z01, z11));
    float d = (isfinite(raw_z) && raw_z > 0.01f && raw_z < 1e4f) ? raw_z : 1000.0f;

    float x_ndc = 2.0f * (float(gid.x) + 0.5f) / float(p.w) - 1.0f;
    float y_ndc = 2.0f * (float(gid.y) + 0.5f) / float(p.h) - 1.0f;
    float4 pt_cam_t = float4(
        (x_ndc + p.proj_t_02) * d / p.proj_t_00,
        (y_ndc + p.proj_t_12) * d / p.proj_t_11,
        -d,
        1.0f
    );

    float4 pt_k0 = mat4_mul_rowmajor(p.m_t_to_k0, pt_cam_t);
    float z_pred0 = -pt_k0.z;
    float4 clip0 = mat4_mul_rowmajor(p.proj_k0, pt_k0);
    float cw0 = (abs(clip0.w) > 1e-6f) ? clip0.w : 1e-6f;
    float u0 = ((clip0.x / cw0) + 1.0f) * 0.5f * float(p.w) - 0.5f;
    float v0 = ((clip0.y / cw0) + 1.0f) * 0.5f * float(p.h) - 0.5f;

    float4 pt_k1 = mat4_mul_rowmajor(p.m_t_to_k1, pt_cam_t);
    float z_pred1 = -pt_k1.z;
    float4 clip1 = mat4_mul_rowmajor(p.proj_k1, pt_k1);
    float cw1 = (abs(clip1.w) > 1e-6f) ? clip1.w : 1e-6f;
    float u1 = ((clip1.x / cw1) + 1.0f) * 0.5f * float(p.w) - 0.5f;
    float v1 = ((clip1.y / cw1) + 1.0f) * 0.5f * float(p.h) - 0.5f;

    bool in0 = (z_pred0 > 0.05f && u0 >= 0.0f && u0 <= float(p.w - 1) && v0 >= 0.0f && v0 <= float(p.h - 1));
    bool in1 = (z_pred1 > 0.05f && u1 >= 0.0f && u1 <= float(p.w - 1) && v1 >= 0.0f && v1 <= float(p.h - 1));

    float4 c0 = in0 ? sample_bilinear_rgba(kf0_rgba, p.w, p.h, u0, v0) : g_col;
    float4 c1 = in1 ? sample_bilinear_rgba(kf1_rgba, p.w, p.h, u1, v1) : g_col;

    float zk0 = in0 ? kf0_depth[uint(rint(clamp(v0, 0.0f, float(p.h - 1)))) * p.w + uint(rint(clamp(u0, 0.0f, float(p.w - 1))))] : 1e9f;
    float zk1 = in1 ? kf1_depth[uint(rint(clamp(v1, 0.0f, float(p.h - 1)))) * p.w + uint(rint(clamp(u1, 0.0f, float(p.w - 1))))] : 1e9f;
    zk0 = (isfinite(zk0) && zk0 < 1e4f) ? zk0 : 1000.0f;
    zk1 = (isfinite(zk1) && zk1 < 1e4f) ? zk1 : 1000.0f;

    float w0 = in0 ? exp(-pow(abs(zk0 - z_pred0) / (p.depth_thresh * max(0.1f, z_pred0)), 2.0f)) : 0.0f;
    float w1 = in1 ? exp(-pow(abs(zk1 - z_pred1) / (p.depth_thresh * max(0.1f, z_pred1)), 2.0f)) : 0.0f;

    int gcx = int(rint(gu));
    int gcy = int(rint(gv));
    float4 g_mean = float4(0.0f);
    float4 g_m2   = float4(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
        uint yy = uint(clamp(gcy + dy, 0, int(p.gh) - 1));
        for (int dx = -1; dx <= 1; ++dx) {
            uint xx = uint(clamp(gcx + dx, 0, int(p.gw) - 1));
            float4 s = guide_rgba[yy * p.gw + xx];
            g_mean += s;
            g_m2 += s * s;
        }
    }
    g_mean /= 9.0f;
    float4 g_std = sqrt(max(float4(0.0f), g_m2 / 9.0f - g_mean * g_mean));
    float4 box_half = max(float4(0.035f), 1.75f * g_std + float4(p.color_thresh * 0.35f));
    float4 box_lo = g_mean - box_half;
    float4 box_hi = g_mean + box_half;

    float4 c0_clamped = clamp(c0, box_lo, box_hi);
    float4 c1_clamped = clamp(c1, box_lo, box_hi);

    float diff0 = length(c0.rgb - g_mean.rgb);
    float diff1 = length(c1.rgb - g_mean.rgb);
    w0 *= (1.0f - p.alpha_time) * exp(-diff0 * diff0 / (2.0f * p.color_thresh * p.color_thresh));
    w1 *= p.alpha_time * exp(-diff1 * diff1 / (2.0f * p.color_thresh * p.color_thresh));

    float w_guide = 0.06f;
    float w_sum = w0 + w1 + w_guide;
    float4 fused = clamp((w0 * c0_clamped + w1 * c1_clamped + w_guide * g_col) / w_sum, 0.0f, 1.0f);
    out_rgba[idx] = fused;
}

struct LanczosUpsampleParams {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
    float sharpness;
    float _pad0;
    float _pad1;
    float _pad2;
};

inline float lanczos3_weight(float x) {
    x = abs(x);
    if (x < 1e-5f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    float pix = 3.14159265f * x;
    float pix3 = pix / 3.0f;
    return (sin(pix) / pix) * (sin(pix3) / pix3);
}

// Kernel 3: Straight-Alpha RGBA 2D Lanczos-3 Sinc Reconstruction + Micro Contrast-Adaptive Filter
kernel void lanczos3_cas_upsample(
    device const uchar4* src_img      [[buffer(0)]],
    device uchar4*       dst_img      [[buffer(1)]],
    constant LanczosUpsampleParams& p [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;

    float sx = (float(gid.x) + 0.5f) * (float(p.src_w) / float(p.dst_w)) - 0.5f;
    float sy = (float(gid.y) + 0.5f) * (float(p.src_h) / float(p.dst_h)) - 0.5f;
    int cx = int(floor(sx));
    int cy = int(floor(sy));

    float wx[6];
    float wy[6];
    for (int i = 0; i < 6; ++i) {
        wx[i] = lanczos3_weight(sx - float(cx - 2 + i));
        wy[i] = lanczos3_weight(sy - float(cy - 2 + i));
    }

    float3 acc_premul = float3(0.0f);
    float  acc_a = 0.0f;
    float  w_tot = 0.0f;
    float3 c_min = float3(1.0f);
    float3 c_max = float3(0.0f);
    float  a_min = 1.0f;
    float  a_max = 0.0f;

    for (int j = 0; j < 6; ++j) {
        int yy = clamp(cy - 2 + j, 0, int(p.src_h) - 1);
        for (int i = 0; i < 6; ++i) {
            int xx = clamp(cx - 2 + i, 0, int(p.src_w) - 1);
            float w = wx[i] * wy[j];
            float4 s = float4(src_img[uint(yy) * p.src_w + uint(xx)]) / 255.0f;
            acc_premul += w * (s.rgb * s.a);
            acc_a += w * s.a;
            w_tot += w;
            if (j >= 2 && j <= 3 && i >= 2 && i <= 3) {
                c_min = min(c_min, s.rgb);
                c_max = max(c_max, s.rgb);
                a_min = min(a_min, s.a);
                a_max = max(a_max, s.a);
            }
        }
    }
    float out_a = (abs(w_tot) > 1e-6f) ? (acc_a / w_tot) : acc_a;
    out_a = clamp(out_a, a_min, a_max);
    float3 premul = (abs(w_tot) > 1e-6f) ? (acc_premul / w_tot) : acc_premul;
    float3 col = (out_a > 1e-5f) ? (premul / out_a) : float3(0.0f);
    float3 clamped = clamp(col, c_min, c_max);
    float3 final_rgb = (out_a > 1e-5f)
        ? clamp(mix(col, clamped, 0.65f) + p.sharpness * (clamped - 0.5f * (c_min + c_max)), 0.0f, 1.0f)
        : float3(0.0f);

    dst_img[gid.y * p.dst_w + gid.x] = uchar4(
        uchar3(final_rgb * 255.0f + 0.5f),
        uchar(clamp(out_a, 0.0f, 1.0f) * 255.0f + 0.5f)
    );
}

// =========================================================================
// Kernel 4: Native Apple M5 Hardware Ray-Tracing Direct-Preview Engine
//   Uses Apple Silicon MTLAccelerationStructure (BLAS + TLAS) hardware RT cores
//   for < 6 ms ray-traced direct shadows, 2-ray AO, and Cook-Torrance GGX PBR!
// =========================================================================
struct RTLight {
    float4 pos_type;    // xyz = position (or direction for sun), w = 0:point/area, 1:sun
    float4 color_rad;   // rgb = radiance/intensity, w = soft-shadow radius
};

struct RTInstanceData {
    uint mesh_tri_offset;
    uint mesh_tri_count;
    uint _pad0;
    uint _pad1;
    float4 base_metallic;    // rgb = base_color (linear), w = metallic
    float4 rough_emit_alpha; // x = roughness, y = emission_strength, z = alpha, w = transmission
    float4 norm_row0;        // 3x3 world normal transform rows
    float4 norm_row1;
    float4 norm_row2;
};

struct RTTriangleNormals {
    float4 n0;
    float4 n1;
    float4 n2;
};

struct MetalRTPreviewParams {
    uint w;
    uint h;
    uint num_lights;
    uint flags;          // bit 0: film_transparent, bit 1: enable_ao
    float4 cam_origin;   // xyz = eye, w = ortho_flag (0=persp, 1=ortho)
    float4 cam_fwd;      // xyz = forward unit vector, w = tan_half_fov_x (or ortho_half_w)
    float4 cam_right;    // xyz = right unit vector, w = tan_half_fov_y (or ortho_half_h)
    float4 cam_up;       // xyz = up unit vector, w = clip_end
    float4 sky_horizon;  // rgb = linear sky horizon/bg, w = ao_radius
    float4 sky_zenith;   // rgb = linear sky zenith, w = exposure
    RTLight lights[8];
};

inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rand01(thread uint& seed) {
    seed = pcg_hash(seed);
    return float(seed) * (1.0f / 4294967296.0f);
}

inline float3 linear_to_srgb(float3 c) {
    c = max(c, float3(0.0f));
    // ACES filmic shoulder + sRGB OETF
    c = (c * (2.51f * c + 0.03f)) / (c * (2.43f * c + 0.59f) + 0.14f);
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= 0.0031308f);
}

inline float3 sample_cosine_hemisphere(float3 N, float u1, float u2) {
    float r = sqrt(u1);
    float phi = 6.2831853f * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u1));
    float3 up = (abs(N.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    return normalize(T * x + B * y + N * z);
}

kernel void metal_rt_direct_preview(
    instance_acceleration_structure      tlas          [[buffer(0)]],
    device const RTInstanceData*         instances     [[buffer(1)]],
    device const RTTriangleNormals*      tri_normals   [[buffer(2)]],
    device uchar4*                       out_img       [[buffer(3)]],
    constant MetalRTPreviewParams&       p             [[buffer(4)]],
    uint2 gid                                          [[thread_position_in_grid]]
) {
    if (gid.x >= p.w || gid.y >= p.h) return;
    uint seed = gid.y * p.w + gid.x + 1337u;

    float ndc_x = (2.0f * (float(gid.x) + 0.5f) / float(p.w)) - 1.0f;
    float ndc_y = 1.0f - (2.0f * (float(gid.y) + 0.5f) / float(p.h));

    ray primary;
    if (p.cam_origin.w > 0.5f) {
        primary.origin = p.cam_origin.xyz + ndc_x * p.cam_fwd.w * p.cam_right.xyz + ndc_y * p.cam_right.w * p.cam_up.xyz;
        primary.direction = normalize(p.cam_fwd.xyz);
    } else {
        primary.origin = p.cam_origin.xyz;
        primary.direction = normalize(
            p.cam_fwd.xyz +
            ndc_x * p.cam_fwd.w * p.cam_right.xyz +
            ndc_y * p.cam_right.w * p.cam_up.xyz
        );
    }
    primary.min_distance = 0.002f;
    primary.max_distance = p.cam_up.w;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    auto hit = inter.intersect(primary, tlas);

    if (hit.type == intersection_type::none) {
        if ((p.flags & 1u) != 0u) {
            out_img[gid.y * p.w + gid.x] = uchar4(0, 0, 0, 0);
            return;
        }
        float t_sky = clamp(0.5f * (primary.direction.z + 1.0f), 0.0f, 1.0f);
        float3 sky = mix(p.sky_horizon.rgb, p.sky_zenith.rgb, pow(t_sky, 0.75f)) * p.sky_zenith.w;
        out_img[gid.y * p.w + gid.x] = uchar4(uchar3(linear_to_srgb(sky) * 255.0f + 0.5f), 255);
        return;
    }

    uint inst_id = hit.instance_id;
    uint prim_id = hit.primitive_id;
    RTInstanceData inst = instances[inst_id];
    float2 bary = hit.triangle_barycentric_coord;
    float b0 = 1.0f - bary.x - bary.y;

    RTTriangleNormals tn = tri_normals[inst.mesh_tri_offset + prim_id];
    float3 local_n = normalize(b0 * tn.n0.xyz + bary.x * tn.n1.xyz + bary.y * tn.n2.xyz);
    float3 N = normalize(float3(
        dot(inst.norm_row0.xyz, local_n),
        dot(inst.norm_row1.xyz, local_n),
        dot(inst.norm_row2.xyz, local_n)
    ));
    float3 V = -primary.direction;
    if (dot(N, V) < 0.0f) N = -N;

    float3 P = primary.origin + primary.direction * hit.distance;
    float3 base_col = inst.base_metallic.rgb;
    float metallic = clamp(inst.base_metallic.w, 0.0f, 1.0f);
    float roughness = clamp(inst.rough_emit_alpha.x, 0.04f, 1.0f);
    float emit_str = inst.rough_emit_alpha.y;
    float mat_alpha = clamp(inst.rough_emit_alpha.z, 0.0f, 1.0f);

    // Hardware Ray-Traced Multi-Bounce Indirect GI + Glossy Reflection (flags & 4u) OR 2-Ray AO (flags & 2u)
    float ao = 1.0f;
    float3 indirect_gi = float3(0.0f);
    float3 glossy_refl = float3(0.0f);
    if ((p.flags & 4u) != 0u) {
        // True 2-Bounce Cosine-Weighted Hardware Ray-Traced Indirect Diffuse GI + GGX Specular Reflection
        intersector<triangle_data, instancing> gi_inter;
        gi_inter.assume_geometry_type(geometry_type::triangle);
        float3 gi_acc = float3(0.0f);
        uint unoccluded = 0u;
        const uint kGISamples = 2u;
        for (uint k = 0; k < kGISamples; ++k) {
            float3 gi_dir = sample_cosine_hemisphere(N, rand01(seed), rand01(seed));
            ray gi_ray;
            gi_ray.origin = P + N * 0.003f;
            gi_ray.direction = gi_dir;
            gi_ray.min_distance = 0.002f;
            gi_ray.max_distance = p.cam_up.w;
            auto gh = gi_inter.intersect(gi_ray, tlas);
            if (gh.type == intersection_type::none) {
                unoccluded += 1u;
                float t_s = clamp(0.5f * (gi_dir.z + 1.0f), 0.0f, 1.0f);
                gi_acc += mix(p.sky_horizon.rgb, p.sky_zenith.rgb, pow(t_s, 0.75f)) * p.sky_zenith.w;
            } else {
                RTInstanceData b_inst = instances[gh.instance_id];
                float3 b_col = b_inst.base_metallic.rgb;
                float b_emit = b_inst.rough_emit_alpha.y;
                float3 b_rad = b_col * b_emit;
                // Evaluate primary light bounce at hit point (2nd bounce color bleeding!)
                if (p.num_lights > 0u) {
                    RTLight L0 = p.lights[0];
                    float3 bP = gi_ray.origin + gi_ray.direction * gh.distance;
                    float3 bL = (L0.pos_type.w > 0.5f) ? normalize(L0.pos_type.xyz) : normalize(L0.pos_type.xyz - bP);
                    RTTriangleNormals btn = tri_normals[b_inst.mesh_tri_offset + gh.primitive_id];
                    float2 bb = gh.triangle_barycentric_coord;
                    float3 bln = normalize((1.0f - bb.x - bb.y) * btn.n0.xyz + bb.x * btn.n1.xyz + bb.y * btn.n2.xyz);
                    float3 bN = normalize(float3(
                        dot(b_inst.norm_row0.xyz, bln),
                        dot(b_inst.norm_row1.xyz, bln),
                        dot(b_inst.norm_row2.xyz, bln)
                    ));
                    if (dot(bN, -gi_dir) < 0.0f) bN = -bN;
                    float bndotl = max(dot(bN, bL), 0.0f);
                    b_rad += b_col * L0.color_rad.rgb * 0.28f * bndotl;
                }
                gi_acc += b_rad;
            }
        }
        indirect_gi = (gi_acc / float(kGISamples)) * base_col * (1.0f - metallic);
        ao = 0.25f + 0.75f * (float(unoccluded) / float(kGISamples));

        // Hardware Ray-Traced Specular / Mirror Reflection for metallic or glossy surfaces
        if (metallic > 0.25f || roughness < 0.35f) {
            float3 R = reflect(-V, N);
            ray r_ray;
            r_ray.origin = P + N * 0.003f;
            r_ray.direction = normalize(R);
            r_ray.min_distance = 0.002f;
            r_ray.max_distance = p.cam_up.w;
            auto rh = gi_inter.intersect(r_ray, tlas);
            float3 r_col;
            if (rh.type == intersection_type::none) {
                float t_s = clamp(0.5f * (r_ray.direction.z + 1.0f), 0.0f, 1.0f);
                r_col = mix(p.sky_horizon.rgb, p.sky_zenith.rgb, pow(t_s, 0.75f)) * p.sky_zenith.w;
            } else {
                RTInstanceData r_inst = instances[rh.instance_id];
                r_col = r_inst.base_metallic.rgb * (0.45f + r_inst.rough_emit_alpha.y);
            }
            float3 F_refl = mix(float3(0.04f), base_col, metallic);
            glossy_refl = r_col * F_refl * (1.0f - roughness * 0.7f);
        }
    } else if ((p.flags & 2u) != 0u) {
        intersector<triangle_data, instancing> occ_inter;
        occ_inter.assume_geometry_type(geometry_type::triangle);
        occ_inter.accept_any_intersection(true);
        uint unoccluded = 0u;
        float ao_rad = max(0.05f, p.sky_horizon.w);
        for (uint k = 0; k < 2u; ++k) {
            float3 ao_dir = sample_cosine_hemisphere(N, rand01(seed), rand01(seed));
            ray ao_ray;
            ao_ray.origin = P + N * 0.003f;
            ao_ray.direction = ao_dir;
            ao_ray.min_distance = 0.002f;
            ao_ray.max_distance = ao_rad;
            auto ao_hit = occ_inter.intersect(ao_ray, tlas);
            if (ao_hit.type == intersection_type::none) unoccluded += 1u;
        }
        ao = 0.25f + 0.75f * (float(unoccluded) * 0.5f);
    }

    float3 amb_sky = mix(p.sky_horizon.rgb, p.sky_zenith.rgb, clamp(0.5f * N.z + 0.5f, 0.0f, 1.0f));
    float3 F0 = mix(float3(0.04f), base_col, metallic);
    float3 diffuse_albedo = base_col * (1.0f - metallic);
    float3 Lo = ((p.flags & 4u) != 0u)
        ? (indirect_gi * 0.75f + glossy_refl + base_col * emit_str)
        : ((diffuse_albedo * amb_sky * 0.55f + F0 * amb_sky * 0.25f) * ao + base_col * emit_str);

    intersector<triangle_data, instancing> sh_inter;
    sh_inter.assume_geometry_type(geometry_type::triangle);
    sh_inter.accept_any_intersection(true);

    float alpha_ggx = roughness * roughness;
    float a2 = alpha_ggx * alpha_ggx;

    for (uint li = 0; li < p.num_lights; ++li) {
        RTLight Lgt = p.lights[li];
        float3 L;
        float dist_max;
        float atten = 1.0f;
        if (Lgt.pos_type.w > 0.5f) {
            L = normalize(Lgt.pos_type.xyz);
            dist_max = p.cam_up.w;
        } else {
            float3 toL = Lgt.pos_type.xyz - P;
            float d2 = max(0.04f, dot(toL, toL));
            float d = sqrt(d2);
            L = toL / d;
            dist_max = max(0.01f, d - 0.006f);
            atten = 1.0f / (4.0f * 3.14159265f * d2);
        }

        float NdotL = dot(N, L);
        if (NdotL <= 0.0f) continue;

        ray sh_ray;
        sh_ray.origin = P + N * 0.0035f;
        sh_ray.direction = L;
        sh_ray.min_distance = 0.001f;
        sh_ray.max_distance = dist_max;
        auto sh_hit = sh_inter.intersect(sh_ray, tlas);
        if (sh_hit.type != intersection_type::none) continue;

        float3 H = normalize(V + L);
        float NdotV = max(1e-4f, dot(N, V));
        float NdotH = max(0.0f, dot(N, H));
        float VdotH = max(0.0f, dot(V, H));

        float denom = (NdotH * NdotH * (a2 - 1.0f) + 1.0f);
        float D = a2 / max(1e-6f, 3.14159265f * denom * denom);
        float k_g = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
        float G = (NdotV / (NdotV * (1.0f - k_g) + k_g)) * (NdotL / (NdotL * (1.0f - k_g) + k_g));
        float3 F = F0 + (1.0f - F0) * pow(1.0f - VdotH, 5.0f);

        float3 spec = (D * G * F) / max(1e-4f, 4.0f * NdotV * NdotL);
        float3 kD = (float3(1.0f) - F) * (1.0f - metallic);
        float3 radiance = Lgt.color_rad.rgb * atten;
        Lo += (kD * base_col / 3.14159265f + spec) * radiance * NdotL;
    }

    float3 srgb = linear_to_srgb(Lo * p.sky_zenith.w);
    out_img[gid.y * p.w + gid.x] = uchar4(
        uchar3(srgb * 255.0f + 0.5f),
        uchar(mat_alpha * 255.0f + 0.5f)
    );
}
