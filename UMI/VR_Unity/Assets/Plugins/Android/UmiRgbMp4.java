package com.samples.umi;

import android.graphics.ImageFormat;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.os.SystemClock;
import java.io.IOException;
import java.nio.ByteBuffer;

public final class UmiRgbMp4 {
    private final int width;
    private final int height;
    private final MediaCodec codec;
    private final MediaMuxer muxer;
    private final byte[] yLine;
    private final byte[] uLine;
    private final byte[] vLine;
    private final MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
    private int track = -1;
    private boolean muxerStarted;
    private boolean closed;
    private long lastPts = -1;
    private int encodedFrames;

    public UmiRgbMp4(String path, int width, int height) throws IOException {
        if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0)
            throw new IllegalArgumentException("H264 requires positive even dimensions");
        this.width = width;
        this.height = height;
        yLine = new byte[width];
        uLine = new byte[width / 2];
        vLine = new byte[width / 2];
        MediaFormat format = MediaFormat.createVideoFormat("video/avc", width, height);
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        format.setInteger(MediaFormat.KEY_BIT_RATE, 8000000);
        format.setInteger(MediaFormat.KEY_FRAME_RATE, 30);
        format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        format.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0);
        codec = MediaCodec.createEncoderByType("video/avc");
        MediaMuxer created = null;
        try {
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            codec.start();
            created = new MediaMuxer(path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        } catch (IOException | RuntimeException error) {
            codec.release();
            if (created != null) created.release();
            throw error;
        }
        muxer = created;
    }

    public void write(byte[] rgba, long ptsUs) {
        if (closed || rgba.length != width * height * 4 || ptsUs <= lastPts)
            throw new IllegalArgumentException("Invalid RGBA frame or non-increasing timestamp");
        int index = awaitInput();
        Image image = codec.getInputImage(index);
        if (image == null || image.getFormat() != ImageFormat.YUV_420_888)
            throw new IllegalStateException("Encoder does not expose YUV420 input images");
        try {
            fillImage(image, rgba);
        } finally {
            image.close();
        }
        codec.queueInputBuffer(index, 0, width * height * 3 / 2, ptsUs, 0);
        lastPts = ptsUs;
        drain(false);
    }

    private int awaitInput() {
        long deadline = SystemClock.uptimeMillis() + 3000;
        while (SystemClock.uptimeMillis() < deadline) {
            int index = codec.dequeueInputBuffer(10000);
            if (index >= 0) return index;
            drain(false);
        }
        throw new IllegalStateException("H264 encoder input timed out");
    }

    private void fillImage(Image image, byte[] rgba) {
        Image.Plane[] planes = image.getPlanes();
        ByteBuffer yPlane = planes[0].getBuffer();
        ByteBuffer uPlane = planes[1].getBuffer();
        ByteBuffer vPlane = planes[2].getBuffer();
        int yRow = planes[0].getRowStride(), yPixel = planes[0].getPixelStride();
        int uRow = planes[1].getRowStride(), uPixel = planes[1].getPixelStride();
        int vRow = planes[2].getRowStride(), vPixel = planes[2].getPixelStride();
        for (int y = 0; y < height; y++) {
            int source = (height - 1 - y) * width * 4;
            for (int x = 0; x < width; x++) {
                int offset = source + x * 4;
                int r = rgba[offset] & 255, g = rgba[offset + 1] & 255, b = rgba[offset + 2] & 255;
                yLine[x] = (byte)(((66*r + 129*g + 25*b + 128) >> 8) + 16);
                if ((x & 1) == 0 && (y & 1) == 0) {
                    int next = offset - width * 4;
                    r = (r + (rgba[offset+4]&255) + (rgba[next]&255) + (rgba[next+4]&255)) / 4;
                    g = (g + (rgba[offset+5]&255) + (rgba[next+1]&255) + (rgba[next+5]&255)) / 4;
                    b = (b + (rgba[offset+6]&255) + (rgba[next+2]&255) + (rgba[next+6]&255)) / 4;
                    uLine[x/2] = (byte)(((-38*r - 74*g + 112*b + 128) >> 8) + 128);
                    vLine[x/2] = (byte)(((112*r - 94*g - 18*b + 128) >> 8) + 128);
                }
            }
            putRow(yPlane, y * yRow, yPixel, yLine);
            if ((y & 1) == 0) {
                putRow(uPlane, (y/2) * uRow, uPixel, uLine);
                putRow(vPlane, (y/2) * vRow, vPixel, vLine);
            }
        }
    }

    // Pixel-strided U/V planes may share backing memory; never overwrite their gaps.
    private static void putRow(ByteBuffer plane, int offset, int pixelStride, byte[] row) {
        if (pixelStride == 1) {
            plane.position(offset);
            plane.put(row);
        } else {
            for (int x = 0; x < row.length; x++) plane.put(offset + x * pixelStride, row[x]);
        }
    }

    private void drain(boolean eos) {
        long deadline = SystemClock.uptimeMillis() + 5000;
        do {
            int index = codec.dequeueOutputBuffer(info, eos ? 10000 : 0);
            if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                if (muxerStarted) throw new IllegalStateException("Encoder format changed twice");
                track = muxer.addTrack(codec.getOutputFormat());
                muxer.start();
                muxerStarted = true;
            } else if (index >= 0) {
                try {
                    if (info.size > 0 && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                        if (!muxerStarted) throw new IllegalStateException("Missing encoder format");
                        ByteBuffer data = codec.getOutputBuffer(index);
                        data.position(info.offset);
                        data.limit(info.offset + info.size);
                        muxer.writeSampleData(track, data, info);
                        encodedFrames++;
                    }
                } finally {
                    codec.releaseOutputBuffer(index, false);
                }
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) return;
            } else if (!eos) {
                return;
            }
        } while (SystemClock.uptimeMillis() < deadline);
        throw new IllegalStateException("H264 encoder output timed out");
    }

    public int finish() {
        if (closed) return encodedFrames;
        try {
            int index = awaitInput();
            codec.queueInputBuffer(index, 0, 0, Math.max(0, lastPts + 1), MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            drain(true);
        } finally {
            closed = true;
            try {
                codec.stop();
            } finally {
                codec.release();
                try {
                    if (muxerStarted) muxer.stop();
                } finally {
                    muxer.release();
                }
            }
        }
        return encodedFrames;
    }
}
