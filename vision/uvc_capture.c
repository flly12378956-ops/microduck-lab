/* Linux single-plane MMAP capture. Preserve kernel metadata before requeueing the buffer. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { BUFFERS = 4, MAX_BYTES = 32 * 1024 * 1024 };
struct cam {
    int fd, started;
    struct v4l2_pix_format format;
    void *area[BUFFERS];
    size_t size[BUFFERS];
};
struct capture_meta {
    uint32_t width,height,fourcc,stride,sequence,flags,used;
    int64_t seconds,microseconds;
};

static int xioctl(int fd,unsigned long op,void *arg) {
    int r;
    do {r=ioctl(fd,op,arg);} while(r<0 && errno==EINTR);
    return r;
}

void cam_close(struct cam *c) {
    if (!c) return;
    int saved=errno;
    if(c->started) {
        enum v4l2_buf_type type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
        (void)xioctl(c->fd,VIDIOC_STREAMOFF,&type);
    }
    for(unsigned i=0;i<BUFFERS;i++) {
        if(c->area[i] && c->area[i]!=MAP_FAILED) (void)munmap(c->area[i],c->size[i]);
    }
    if(c->fd>=0) close(c->fd);
    free(c);errno=saved;
}

struct cam *cam_open(const char *path,unsigned width,unsigned height,uint32_t *capacity) {
    struct cam *c=calloc(1,sizeof(*c));
    if(!c)return NULL;
    c->fd=open(path,O_RDWR|O_NONBLOCK|O_CLOEXEC);
    if(c->fd<0)goto fail;
    struct v4l2_capability cap={0};
    if(xioctl(c->fd,VIDIOC_QUERYCAP,&cap)<0)goto fail;
    uint32_t features=(cap.capabilities&V4L2_CAP_DEVICE_CAPS)?cap.device_caps:cap.capabilities;
    if(!(features&V4L2_CAP_VIDEO_CAPTURE) || !(features&V4L2_CAP_STREAMING)) {
        errno=ENOTSUP;goto fail;
    }
    uint32_t types[]={V4L2_PIX_FMT_MJPEG,V4L2_PIX_FMT_YUYV};
    for(unsigned i=0;i<2;i++) {
        struct v4l2_format fmt={0};
        fmt.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width=width;fmt.fmt.pix.height=height;fmt.fmt.pix.pixelformat=types[i];
        fmt.fmt.pix.field=V4L2_FIELD_NONE;
        if(xioctl(c->fd,VIDIOC_S_FMT,&fmt)<0)continue;
        if(fmt.fmt.pix.pixelformat!=V4L2_PIX_FMT_MJPEG && fmt.fmt.pix.pixelformat!=V4L2_PIX_FMT_YUYV)continue;
        if(!fmt.fmt.pix.width || !fmt.fmt.pix.height || fmt.fmt.pix.width>4096 || fmt.fmt.pix.height>3072)continue;
        c->format=fmt.fmt.pix;break;
    }
    if(!c->format.pixelformat){errno=ENOTSUP;goto fail;}
    struct v4l2_streamparm parm={0};
    parm.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if(xioctl(c->fd,VIDIOC_G_PARM,&parm)==0 && (parm.parm.capture.capability&V4L2_CAP_TIMEPERFRAME)){
        parm.parm.capture.timeperframe.numerator=1;parm.parm.capture.timeperframe.denominator=30;
        (void)xioctl(c->fd,VIDIOC_S_PARM,&parm);
    }
    struct v4l2_requestbuffers req={0};
    req.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;req.memory=V4L2_MEMORY_MMAP;req.count=BUFFERS;
    if(xioctl(c->fd,VIDIOC_REQBUFS,&req)<0)goto fail;
    if(req.count<2 || req.count>BUFFERS){errno=ENOBUFS;goto fail;}
    *capacity=0;
    for(unsigned i=0;i<req.count;i++) {
        struct v4l2_buffer buf={0};buf.type=req.type;buf.memory=req.memory;buf.index=i;
        if(xioctl(c->fd,VIDIOC_QUERYBUF,&buf)<0)goto fail;
        if(!buf.length || buf.length>MAX_BYTES){errno=EOVERFLOW;goto fail;}
        c->size[i]=buf.length;
        c->area[i]=mmap(NULL,buf.length,PROT_READ|PROT_WRITE,MAP_SHARED,c->fd,buf.m.offset);
        if(c->area[i]==MAP_FAILED)goto fail;
        if(buf.length>*capacity)*capacity=buf.length;
        if(xioctl(c->fd,VIDIOC_QBUF,&buf)<0)goto fail;
    }
    enum v4l2_buf_type type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if(xioctl(c->fd,VIDIOC_STREAMON,&type)<0)goto fail;
    c->started=1;return c;
fail:
    cam_close(c);return NULL;
}

int cam_next(struct cam *c,unsigned char *out,uint32_t len,struct capture_meta *meta) {
    if(!c || !c->started){errno=EINVAL;return -1;}
    struct pollfd wait={.fd=c->fd,.events=POLLIN};
    int ret=poll(&wait,1,500);
    if(ret<0)return -1;
    if(ret==0){errno=ETIMEDOUT;return -1;}
    if((wait.revents&(POLLERR|POLLNVAL|POLLHUP)) || !(wait.revents&POLLIN)){errno=EIO;return -1;}
    struct v4l2_buffer b={0};
    b.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;b.memory=V4L2_MEMORY_MMAP;
    if(xioctl(c->fd,VIDIOC_DQBUF,&b)<0)return -1;
    if(b.index>=BUFFERS || !c->area[b.index] || b.bytesused>len || !b.bytesused ||
       b.bytesused>c->size[b.index] || (b.flags&V4L2_BUF_FLAG_ERROR)) {
        errno=EIO;return -1;
    }
    meta->width=c->format.width;meta->height=c->format.height;
    meta->fourcc=c->format.pixelformat;meta->stride=c->format.bytesperline;
    meta->sequence=b.sequence;meta->flags=b.flags;meta->used=b.bytesused;
    meta->seconds=b.timestamp.tv_sec;meta->microseconds=b.timestamp.tv_usec;
    memcpy(out,c->area[b.index],b.bytesused);
    return xioctl(c->fd,VIDIOC_QBUF,&b);
}
