// Linux image path: lossless PNG/TGA I/O and straight-alpha CUDA ROI blending.
#include <cuda_runtime.h>
#include <png.h>
#include <memory>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error;
std::mutex gpu_mutex;
constexpr unsigned max_dim = 16384;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void check(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
void dimensions(unsigned w, unsigned h) { require(w && h && w <= max_dim && h <= max_dim, "Invalid image dimensions"); }
#ifdef AR_LIBDEFLATE
} // namespace
#include "fast_png.h"
namespace {
#endif
struct Buffer {
    unsigned char* data = nullptr; size_t capacity = 0;
    void resize(size_t n) {
        if (n <= capacity) return;
        if (data) { check(cudaFree(data)); data = nullptr; capacity = 0; }
        check(cudaMalloc(reinterpret_cast<void**>(&data), n)); capacity = n;
    }
};
Buffer base_buffer, patch_buffer;
// Convert the bottom-up BGR(A) output of Blender in one scanline pass.
#if defined(__x86_64__)
// Expand 24-bit Cycles BGR output directly into opaque RGBA, including unaligned rows.
__attribute__((target("ssse3")))
static void convert_bgr(const uint8_t* src, uint8_t* dst, unsigned width) {
    const __m128i mask = _mm_setr_epi8(2,1,0,-1,5,4,3,-1,8,7,6,-1,11,10,9,-1);
    const __m128i alpha = _mm_set1_epi32(-16777216);
    unsigned x = 0;
    // Six remaining pixels ensure the 16-byte load never crosses a row.
    for (; x + 6 <= width; x += 4) {
        const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 3*x));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4*x),
                         _mm_or_si128(_mm_shuffle_epi8(v,mask),alpha));
    }
    for (; x < width; ++x) {
        dst[4*x] = src[3*x+2];
        dst[4*x+1] = src[3*x+1];
        dst[4*x+2] = src[3*x];
        dst[4*x+3] = 255;
    }
}
__attribute__((target("avx2")))
static void convert_bgra(const uint8_t* src, uint8_t* dst, unsigned width) {
    const __m256i mask=_mm256_setr_epi8(2,1,0,3,6,5,4,7,10,9,8,11,14,13,12,15,
                                        2,1,0,3,6,5,4,7,10,9,8,11,14,13,12,15);
    unsigned x=0;
    for (;x+8<=width;x+=8) {
        auto pixels=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+x*4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+x*4),_mm256_shuffle_epi8(pixels,mask));
    }
    for (;x<width;++x) {
        memcpy(dst+4*x,src+4*x,4);
        std::swap(dst[4*x],dst[4*x+2]);
    }
}
#endif
static void read_tga(FILE* f, const uint8_t* header, unsigned w, unsigned h, uint8_t* out) {
    const unsigned channels=header[16]/8;
    const size_t stride=size_t(w)*channels;
    require(fseek(f,18+header[0],SEEK_SET)==0,"Cannot seek TGA");
    thread_local std::vector<uint8_t> scratch;
    constexpr unsigned rows=16;
    scratch.resize(stride*rows);
    for(unsigned y=0;y<h;y+=rows) {
        const unsigned count=std::min(rows,h-y);
        require(fread(scratch.data(),stride,count,f)==count,"Truncated TGA");
        for(unsigned j=0;j<count;++j) {
            const uint8_t* src=scratch.data()+stride*j;
            unsigned dy=(header[17]&32)?y+j:h-1-y-j;
            auto dst=out+size_t(dy)*w*4;
#if defined(__x86_64__)
            if(channels==3 && !(header[17]&16) && __builtin_cpu_supports("ssse3")) {
                convert_bgr(src,dst,w);
                continue;
            }
            if(channels==4 && !(header[17]&16) && __builtin_cpu_supports("avx2")) {
                convert_bgra(src,dst,w);
                continue;
            }
#endif
            for(unsigned x=0;x<w;++x) {
                auto pix=src+channels*((header[17]&16)?w-1-x:x);
                dst[x*4]=pix[2];dst[x*4+1]=pix[1];dst[x*4+2]=pix[0];
                dst[x*4+3]=channels==4?pix[3]:255;
            }
        }
    }
}
std::vector<uint8_t> decode(const char* path, unsigned& w, unsigned& h) {
    require(path && *path, "Missing image path");
    FILE* f = fopen(path, "rb"); require(f, "Cannot open image");
    unsigned char header[18] = {};
    size_t n = fread(header, 1, 18, f);
    if (n == 18 && header[1] == 0 && header[2] == 2 && (header[16] == 24 || header[16] == 32)) {
        w = header[12] | (header[13] << 8); h = header[14] | (header[15] << 8);
        if (!w || !h || w > max_dim || h > max_dim) { fclose(f); throw std::runtime_error("Invalid TGA dimensions"); }
        std::unique_ptr<FILE,decltype(&fclose)> file(f,fclose);
        std::vector<uint8_t> rgba(size_t(w)*h*4);
        read_tga(f,header,w,h,rgba.data());
        return rgba;
    }
    fclose(f);
    png_image image{}; image.version=PNG_IMAGE_VERSION;
    require(png_image_begin_read_from_file(&image,path)!=0, "Cannot decode PNG/TGA");
    w=image.width; h=image.height;
    if (!w || !h || w>max_dim || h>max_dim) { png_image_free(&image); throw std::runtime_error("Invalid PNG dimensions"); }
    image.format=PNG_FORMAT_RGBA;
    std::vector<uint8_t> rgba(PNG_IMAGE_SIZE(image));
    bool ok=png_image_finish_read(&image,nullptr,rgba.data(),0,nullptr)!=0;
    png_image_free(&image); require(ok,"Corrupt PNG"); return rgba;
}
void image_size(const char* path, unsigned& w, unsigned& h) {
    require(path && *path, "Missing image path");
    FILE* f = fopen(path, "rb"); require(f, "Cannot open image");
    unsigned char header[18] = {}; size_t n = fread(header, 1, 18, f); fclose(f);
    if (n == 18 && header[1] == 0 && header[2] == 2 && (header[16] == 24 || header[16] == 32)) {
        w = header[12] | (header[13] << 8); h = header[14] | (header[15] << 8);
        dimensions(w, h); return;
    }
    // Output verification needs dimensions, not a second full-frame PNG decode.
    png_image image{}; image.version = PNG_IMAGE_VERSION;
    require(png_image_begin_read_from_file(&image, path) != 0, "Cannot read PNG header");
    w = image.width; h = image.height; png_image_free(&image); dimensions(w, h);
}

void encode(const char* path, const uint8_t* rgba, unsigned w, unsigned h) {
    dimensions(w,h); require(path && *path && rgba,"Invalid PNG output");
    const char* setting = std::getenv("AR_CUDA_PNG_COMPRESSION");
    require(!setting || (setting[0] >= '0' && setting[0] <= '9' && setting[1] == '\0'),
            "AR_CUDA_PNG_COMPRESSION must be an integer from 0 to 9");
    const int compression = setting ? setting[0] - '0' : 1;
#ifdef AR_LIBDEFLATE
    if(compression==0){stored_png(path,rgba,w,h);return;}
    if(compression==1 && parallel_png(path,rgba,w,h)) return;
#endif
    std::vector<png_bytep> rows(h);
    for (unsigned y=0;y<h;++y) rows[y]=const_cast<png_bytep>(rgba+size_t(y)*w*4);
    FILE* f=fopen(path,"wb"); require(f,"Cannot create PNG");
    png_structp png=png_create_write_struct(PNG_LIBPNG_VER_STRING,nullptr,nullptr,nullptr);
    if (!png) { fclose(f); throw std::runtime_error("Cannot initialize PNG writer"); }
    png_infop info=png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png,nullptr); fclose(f); throw std::runtime_error("Cannot initialize PNG metadata"); }
    if (setjmp(png_jmpbuf(png))) { png_destroy_write_struct(&png,&info); fclose(f); throw std::runtime_error("PNG write failed"); }
    png_init_io(png,f);
    png_set_IHDR(png,info,w,h,8,PNG_COLOR_TYPE_RGBA,PNG_INTERLACE_NONE,PNG_COMPRESSION_TYPE_DEFAULT,PNG_FILTER_TYPE_DEFAULT);
    png_set_compression_level(png,compression);
    png_set_filter(png,PNG_FILTER_TYPE_BASE,PNG_FILTER_SUB);
    png_write_info(png,info); png_write_image(png,rows.data()); png_write_end(png,info);
    png_destroy_write_struct(&png,&info); require(fclose(f)==0,"Cannot finish PNG");
}
struct Params { unsigned bw,bh,pw,ph,x0,y0,ix0,iy0,ix1,iy1,feather; };
__global__ void blend(uint8_t* base, const uint8_t* patch, Params p) {
    unsigned x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    unsigned sw=p.ix1-p.ix0, sh=p.iy1-p.iy0;
    if (x>=sw || y>=sh) return;
    unsigned px=p.ix0+x, py=p.iy0+y;
    float weight=1.f, f=float(p.feather)+1.f;
    if(p.x0>0 && x<p.feather) weight=fminf(weight,.5f-.5f*cosf(3.14159265f*(x+1)/f));
    if(p.x0+p.pw<p.bw && sw-1-x<p.feather) weight=fminf(weight,.5f-.5f*cosf(3.14159265f*(sw-x)/f));
    if(p.y0>0 && y<p.feather) weight=fminf(weight,.5f-.5f*cosf(3.14159265f*(y+1)/f));
    if(p.y0+p.ph<p.bh && sh-1-y<p.feather) weight=fminf(weight,.5f-.5f*cosf(3.14159265f*(sh-y)/f));
    size_t bi=(size_t(p.y0+py)*p.bw+p.x0+px)*4, pi=(size_t(py)*p.pw+px)*4;
    float da=base[bi+3]/255.f, sa=patch[pi+3]/255.f, alpha=da*(1-weight)+sa*weight;
    for(int c=0;c<3;++c) {
        float dst=base[bi+c]/255.f, src=patch[pi+c]/255.f;
        float value=alpha>1e-5f ? (dst*da*(1-weight)+src*sa*weight)/alpha : dst*(1-weight)+src*weight;
        base[bi+c]=uint8_t(fminf(1.f,fmaxf(0.f,value))*255.f+.5f);
    }
    base[bi+3]=uint8_t(fminf(1.f,fmaxf(0.f,alpha))*255.f+.5f);
}
// Lanczos-3 filters premultiplied color so transparent texels cannot create halos.
__device__ float lanczos(float x) {
    x=fabsf(x); if(x<1e-6f) return 1.f; if(x>=3.f) return 0.f;
    float t=3.141592653589793f*x; return sinf(t)*sinf(t/3.f)/(t*t/3.f);
}
__global__ void resize_rgba(const uint8_t* src, uint8_t* dst, unsigned sw, unsigned sh, unsigned dw, unsigned dh) {
    unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=dw||y>=dh) return;
    float sx=(x+.5f)*sw/dw-.5f, sy=(y+.5f)*sh/dh-.5f;
    int ix=int(floorf(sx)),iy=int(floorf(sy)); float sum=0, alpha=0, rgb[3]={0,0,0};
    for(int j=iy-2;j<=iy+3;++j) for(int i=ix-2;i<=ix+3;++i) {
        float weight=lanczos(sx-i)*lanczos(sy-j);
        int cx=max(0,min(int(sw)-1,i)),cy=max(0,min(int(sh)-1,j));
        size_t k=(size_t(cy)*sw+cx)*4; float a=src[k+3]/255.f;
        sum+=weight; alpha+=weight*a;
        for(int c=0;c<3;++c) rgb[c]+=weight*a*src[k+c];
    }
    size_t k=(size_t(y)*dw+x)*4;
    for(int c=0;c<3;++c) dst[k+c]=uint8_t(fminf(255.f,fmaxf(0.f,alpha>1e-6f?rgb[c]/alpha:0.f))+.5f);
    dst[k+3]=uint8_t(fminf(255.f,fmaxf(0.f,255.f*alpha/sum))+.5f);
}
template<class F> int boundary(F fn) { try { fn(); error.clear(); return 0; } catch(const std::exception& e) { error=e.what(); return -1; } catch(...) { error="Unknown native failure"; return -1; } }
}
extern "C" {
const char* ar_cuda_error() { return error.c_str(); }
int ar_cuda_init() { return boundary([]{ int n=0; check(cudaGetDeviceCount(&n)); require(n>0,"No CUDA device"); check(cudaSetDevice(0)); }); }
int ar_cuda_size(const char* path, unsigned* w, unsigned* h) { return boundary([&]{ require(w&&h,"Missing size buffers"); image_size(path,*w,*h); }); }
int ar_cuda_tga_into(const char* path,uint8_t* dst,unsigned w,unsigned h) {
    return boundary([&]{
        dimensions(w,h);
        require(path && *path && dst,"Missing TGA path or output");
        std::unique_ptr<FILE,decltype(&fclose)> file(fopen(path,"rb"),fclose);
        unsigned char hdr[18];
        require(file && fread(hdr,1,18,file.get())==18 && !hdr[1] && hdr[2]==2 &&
                (hdr[16]==24 || hdr[16]==32) && unsigned(hdr[12]+256*hdr[13])==w &&
                unsigned(hdr[14]+256*hdr[15])==h,"Unexpected TGA shape or format");
        read_tga(file.get(),hdr,w,h,dst);
    });
}
int ar_cuda_load(const char* path, uint8_t* out, size_t size) { return boundary([&]{ unsigned w,h; auto a=decode(path,w,h); require(out && size>=a.size(),"Image buffer too small"); memcpy(out,a.data(),a.size()); }); }
int ar_cuda_save(const char* path, const uint8_t* a, unsigned w,unsigned h) { return boundary([&]{ encode(path,a,w,h); }); }
int ar_cuda_upsample(const uint8_t* src,unsigned sw,unsigned sh,uint8_t* dst,unsigned dw,unsigned dh) {
 return boundary([&]{
    dimensions(sw,sh); dimensions(dw,dh); require(src&&dst,"Missing resize buffers");
    require(dw>=sw&&dh>=sh,"Upsampling requires nondecreasing dimensions");
    if(sw==dw&&sh==dh) { memcpy(dst,src,size_t(sw)*sh*4); return; }
    std::lock_guard<std::mutex> guard(gpu_mutex); check(cudaSetDevice(0));
    size_t input=size_t(sw)*sh*4,output=size_t(dw)*dh*4;
    patch_buffer.resize(input); base_buffer.resize(output);
    check(cudaMemcpy(patch_buffer.data,src,input,cudaMemcpyHostToDevice));
    dim3 block(16,16),grid((dw+15)/16,(dh+15)/16);
    resize_rgba<<<grid,block>>>(patch_buffer.data,base_buffer.data,sw,sh,dw,dh);
    check(cudaGetLastError()); check(cudaMemcpy(dst,base_buffer.data,output,cudaMemcpyDeviceToHost));
 });
}
int ar_cuda_composite(uint8_t* base,unsigned bw,unsigned bh,const char* path,const char* out,float u0,float v0,float u1,float v1,unsigned inset,unsigned feather) {
 return boundary([&]{
    dimensions(bw,bh); require(base,"Missing base frame");
    require(std::isfinite(u0)&&std::isfinite(v0)&&std::isfinite(u1)&&std::isfinite(v1)&&u0>=0&&v0>=0&&u1<=1&&v1<=1&&u1>u0&&v1>v0,"Invalid ROI");
    unsigned pw,ph; auto patch=decode(path,pw,ph); int x0,y0;
    if (pw==bw && ph==bh) {
        x0=int(floor(u0*bw)); int x1=std::min(int(bw),int(ceil(u1*bw)));
        y0=std::max(0,int(bh)-int(ceil(v1*bh))); int y1=int(bh)-int(floor(v0*bh));
        unsigned cw=x1-x0,ch=y1-y0; require(cw&&ch,"Empty ROI"); std::vector<uint8_t> crop(size_t(cw)*ch*4);
        for(unsigned y=0;y<ch;++y) memcpy(crop.data()+size_t(y)*cw*4,patch.data()+(size_t(y0+y)*bw+x0)*4,size_t(cw)*4);
        patch.swap(crop); pw=cw;ph=ch;
    } else { x0=int(lround(u0*bw)); y0=int(bh)-int(lround(v0*bh))-int(ph); }
    x0=std::max(0,std::min(int(bw)-int(pw),x0)); y0=std::max(0,std::min(int(bh)-int(ph),y0));
    require(pw<=bw && ph<=bh,"Patch exceeds base frame");
    Params p{bw,bh,pw,ph,unsigned(x0),unsigned(y0),x0>0?inset:0,y0>0?inset:0,x0+pw<bw?(pw>inset?pw-inset:0):pw,y0+ph<bh?(ph>inset?ph-inset:0):ph,feather};
    if(p.ix1>p.ix0 && p.iy1>p.iy0) {
        std::lock_guard<std::mutex> guard(gpu_mutex); check(cudaSetDevice(0));
        size_t pitch=size_t(bw)*4, span=size_t(pw)*4;
        size_t offset=size_t(y0)*pitch+size_t(x0)*4;
        base_buffer.resize(pitch*bh); patch_buffer.resize(patch.size());
        check(cudaMemcpy2D(base_buffer.data+offset,pitch,base+offset,pitch,span,ph,cudaMemcpyHostToDevice)); check(cudaMemcpy(patch_buffer.data,patch.data(),patch.size(),cudaMemcpyHostToDevice));
        dim3 block(16,16),grid((p.ix1-p.ix0+15)/16,(p.iy1-p.iy0+15)/16);
        blend<<<grid,block>>>(base_buffer.data,patch_buffer.data,p); check(cudaGetLastError());
        check(cudaMemcpy2D(base+offset,pitch,base_buffer.data+offset,pitch,span,ph,cudaMemcpyDeviceToHost));
    }
    if(out && *out) encode(out,base,bw,bh);
 });
}
}
