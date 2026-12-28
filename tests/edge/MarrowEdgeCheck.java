import com.codepawl.marrow.MarrowEdge;
import java.io.DataInputStream;
import java.io.DataOutputStream;

public final class MarrowEdgeCheck {
    public static void main(String[] args) throws Exception {
        MarrowEdge model = new MarrowEdge();
        float[] x = new float[MarrowEdge.inputCount()];
        float[] y = new float[MarrowEdge.outputCount()];
        try {
            model.predict(new float[0], y);
            throw new AssertionError("Accepted an empty input");
        } catch (IllegalArgumentException expected) {
            // The same instance must still accept valid samples.
        }
        try {
            model.predict(x, new float[y.length + 1]);
            throw new AssertionError("Accepted an oversized output");
        } catch (IllegalArgumentException expected) {
            // A mismatched output size must fail before JNI.
        }
        DataInputStream in = new DataInputStream(System.in);
        DataOutputStream out = new DataOutputStream(System.out);
        int rows = in.readInt();
        for (int row = 0; row < rows; row++) {
            for (int i = 0; i < x.length; i++) {
                x[i] = in.readFloat();
            }
            model.predict(x, y);
            for (float value : y) {
                out.writeFloat(value);
            }
        }
        out.flush();
    }
}
