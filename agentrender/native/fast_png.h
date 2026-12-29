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
