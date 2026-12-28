package com.codepawl.marrow;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/** One reusable workspace per model instance. Buffers contain row-major F32 values. */
public final class MarrowEdge {
    static {
        System.loadLibrary("marrow_edge");
    }

    public static native int inputCount();
    public static native int outputCount();
    private static native int scratchCount();
    private static native int run(FloatBuffer x, FloatBuffer y, FloatBuffer scratch);

    private static FloatBuffer buffer(int count) {
        return ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    private final FloatBuffer input = buffer(inputCount());
    private final FloatBuffer output = buffer(outputCount());
    private final FloatBuffer scratch = buffer(scratchCount());

    public synchronized void predict(float[] x, float[] y) {
        if (x.length != input.capacity() || y.length != output.capacity()) {
            throw new IllegalArgumentException("Match inputCount() and outputCount() for this model.");
        }
        input.clear();
        input.put(x);
        input.rewind();
        output.clear();
        if (run(input, output, scratch) != 0) {
            throw new IllegalStateException("Marrow requires direct F32 buffers of the exported sizes.");
        }
        output.get(y);
    }
}
