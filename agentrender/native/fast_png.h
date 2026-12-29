#pragma once
// Optional raw DEFLATE blocks in a single reusable PNG allocation.
// No extra full-frame copy between filtering and compression.
extern "C" {
uint32_t libdeflate_crc32(uint32_t, const void*, size_t);
uint32_t libdeflate_adler32(uint32_t, const void*, size_t);
}

namespace {
static void big32(uint8_t* p, uint32_t n) {
    p[0]=n>>24; p[1]=n>>16; p[2]=n>>8; p[3]=n;
}
static void stored_png(const char* path,const uint8_t* rgba,unsigned w,unsigned h) {
    const size_t pitch=size_t(w)*4;
    const size_t raw=(pitch+1)*h, blocks=(raw+65534)/65535;
    const size_t zbytes=2+5*blocks+raw+4;
    thread_local std::vector<uint8_t> png;
    png.resize(57+zbytes);
    auto p=png.data();
    memcpy(p,"\x89PNG\r\n\x1a\n",8);
    auto chunk=[](uint8_t* ptr,const char* type,size_t n) {
        big32(ptr,uint32_t(n)); memcpy(ptr+4,type,4);
        big32(ptr+8+n,libdeflate_crc32(0,ptr+4,n+4));
    };
    big32(p+16,w); big32(p+20,h);
    const uint8_t info[5]={8,6,0,0,0};
    memcpy(p+24,info,5);
    chunk(p+8,"IHDR",13);
    auto q=p+41;
    *q++=0x78; *q++=0x01;
    uint32_t adler=1;
    size_t offset=0;
    while (offset<raw) {
        const size_t n=std::min<size_t>(65535,raw-offset);
        *q++=(offset+n==raw);
        *q++=uint8_t(n); *q++=uint8_t(n>>8);
        *q++=uint8_t(~n); *q++=uint8_t((~n)>>8);
        auto start=q;
        const size_t end=offset+n;
        while (offset<end) {
            const size_t col=offset%(pitch+1);
            if (!col) { *q++=0; ++offset; continue; }
            size_t len=std::min(end-offset,pitch+1-col);
            memcpy(q,rgba,len);
            q+=len; rgba+=len; offset+=len;
        }
        adler=libdeflate_adler32(adler,start,n);
    }
    big32(q,adler);
    chunk(p+33,"IDAT",zbytes);
    chunk(p+45+zbytes,"IEND",0);
    FILE* f=fopen(path,"wb"); require(f,"Cannot create PNG");
    const size_t written=fwrite(p,1,png.size(),f);
    require(fclose(f)==0 && written==png.size(),"PNG write failed");
}
} // namespace

// PNG Sub is independent across rows. Join byte-aligned raw deflate streams
// in scanline order inside a single zlib wrapper. Only the last sets BFINAL.
#include <future>
#include <thread>
#include <zlib.h>
namespace {
struct DeflatedRows {
    std::vector<uint8_t> data;
    uint32_t checksum;
    size_t count;
};
static DeflatedRows compress_rows(const uint8_t* pixels, size_t pitch, unsigned rows, bool last) {
    const size_t count = (pitch+1)*rows;
    std::vector<uint8_t> filtered(count);
    for (unsigned y=0; y<rows; ++y, pixels+=pitch) {
        auto dst = filtered.data() + y*(pitch+1);
        *dst++ = 1;
        memcpy(dst, pixels, 4);
        for (size_t i=4; i<pitch; ++i) dst[i] = pixels[i]-pixels[i-4];
    }
    DeflatedRows result{{},libdeflate_adler32(1,filtered.data(),count),count};
    result.data.resize(compressBound(count)+32);
    z_stream z{};
    z.next_in = filtered.data();
    z.avail_in = uInt(count);
    z.next_out = result.data.data();
    z.avail_out = uInt(result.data.size());
    require(deflateInit2(&z,1,Z_DEFLATED,-15,8,Z_DEFAULT_STRATEGY)==Z_OK,"deflate init failed");
    const int rc=deflate(&z,last ? Z_FINISH : Z_SYNC_FLUSH);
    const bool ok=rc==(last ? Z_STREAM_END : Z_OK) && !z.avail_in && z.avail_out;
    const auto size=z.total_out;
    deflateEnd(&z);  // non-final streams deliberately end after Z_SYNC_FLUSH
    require(ok,"deflate failed");
    result.data.resize(size);
    return result;
}
static bool parallel_png(const char* path,const uint8_t* rgba,unsigned w,unsigned h) {
    const size_t pitch = size_t(w)*4;
    const unsigned workers=std::min({8u,h,std::thread::hardware_concurrency(),unsigned(pitch*h/(384*1024))});
    if (workers<2) return false;
    std::vector<std::future<DeflatedRows>> jobs;
    const uint8_t header[]={137,80,78,71,13,10,26,10,0,0,0,13,'I','H','D','R',
        0,0,0,0,0,0,0,0,8,6,0,0,0,0,0,0,0,0,0,0,0,'I','D','A','T',0x78,1};
    std::vector<uint8_t> png(header,header+sizeof(header));
    png.reserve(compressBound((pitch+1)*h)+512);
    big32(png.data()+16,w); big32(png.data()+20,h);
    big32(png.data()+29,libdeflate_crc32(0,png.data()+12,17));
    uLong checksum=1;
    try {
        for (unsigned i=0;i<workers;++i) {
            const unsigned y=i*h/workers, next=(i+1)*h/workers;
            jobs.emplace_back(std::async(i+1==workers ? std::launch::deferred : std::launch::async,
                compress_rows,rgba+y*pitch,pitch,next-y,i+1==workers));
        }
        jobs.back().wait();
        for (auto& job:jobs) {
            auto part=job.get();
            checksum=adler32_combine(checksum,part.checksum,part.count);
            png.insert(png.end(),part.data.begin(),part.data.end());
        }
    } catch (const std::system_error&) { return false; }
    const size_t end=png.size();
    png.resize(end+20);
    auto p=png.data();
    big32(p+end,checksum);
    big32(p+33,end+4-41);
    big32(p+end+4,libdeflate_crc32(0,p+37,end+4-37));
    memcpy(p+end+12,"IEND",4);
    big32(p+end+16,libdeflate_crc32(0,p+end+12,4));
    FILE* f=fopen(path,"wb"); require(f,"Cannot create PNG");
    const size_t written=fwrite(p,1,png.size(),f);
    require(fclose(f)==0 && written==png.size(),"PNG write failed");
    return true;
}
} // namespace
