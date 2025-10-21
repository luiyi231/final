package com.google.codelab.mlkit.data;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.support.common.FileUtil;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public class FaceNetModel {

    private static final String TAG = "FaceNetModel";
    private static final int INPUT_SIZE = 160;  // tamaño típico para FaceNet
    private static final int EMBEDDING_SIZE = 128;
    private static final int FLOAT_SIZE = 4;

    private Interpreter interpreter;

    public FaceNetModel(Context context) {
        try {
            interpreter = new Interpreter(FileUtil.loadMappedFile(context, "facenet.tflite"));
        } catch (IOException e) {
            Log.e(TAG, "Error cargando modelo FaceNet", e);
        }
    }

    // --- Genera embedding de 128 floats ---
    public float[] getEmbedding(Bitmap faceBitmap) {
        Bitmap scaled = resizeBitmap(faceBitmap, INPUT_SIZE, INPUT_SIZE);
        ByteBuffer inputBuffer = convertBitmapToBuffer(scaled);

        float[][] embeddings = new float[1][EMBEDDING_SIZE];
        interpreter.run(inputBuffer, embeddings);

        return embeddings[0];
    }

    private Bitmap resizeBitmap(Bitmap src, int width, int height) {
        return Bitmap.createScaledBitmap(src, width, height, true);
    }

    private ByteBuffer convertBitmapToBuffer(Bitmap bitmap) {
        ByteBuffer buffer = ByteBuffer.allocateDirect(FLOAT_SIZE * INPUT_SIZE * INPUT_SIZE * 3);
        buffer.order(ByteOrder.nativeOrder());

        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        bitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);

        // Normalizar píxeles: (R,G,B) -> [-1, 1]
        for (int pixel : pixels) {
            float r = ((pixel >> 16) & 0xFF) / 255.0f;
            float g = ((pixel >> 8) & 0xFF) / 255.0f;
            float b = (pixel & 0xFF) / 255.0f;

            buffer.putFloat((r - 0.5f) / 0.5f);
            buffer.putFloat((g - 0.5f) / 0.5f);
            buffer.putFloat((b - 0.5f) / 0.5f);
        }

        buffer.rewind();
        return buffer;
    }
    public void close() {
        interpreter.close();
    }
}
