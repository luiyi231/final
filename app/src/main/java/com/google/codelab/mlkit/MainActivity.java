package com.google.codelab.mlkit;

import android.Manifest;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.graphics.Rect;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraCharacteristics;
import android.os.Bundle;
import android.util.Log;
import android.widget.Button;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.codelab.mlkit.data.FaceNetModel;
import com.google.codelab.mlkit.data.OwnerProfile;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;

import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity implements SensorEventListener {

    private static final String TAG = "FaceCameraX";
    private static final int CAMERA_PERMISSION_REQUEST = 1001;
    private PreviewView previewView;
    private GraphicOverlay graphicOverlay;
    private FaceDetector faceDetector;
    private ExecutorService cameraExecutor;
    private FaceNetModel faceNetModel;
    private boolean detectionActive = false;

    // Sensor
    private SensorManager sensorManager;
    private Sensor accelerometer;
    private static final float SHAKE_THRESHOLD = 15.0f;
    private long lastShakeTime = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.preview_view);
        graphicOverlay = findViewById(R.id.graphic_overlay);
        faceNetModel = new FaceNetModel(this);

        // Configurar detector
        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .enableTracking()
                .build();
        faceDetector = FaceDetection.getClient(options);
        cameraExecutor = Executors.newSingleThreadExecutor();

        // Permiso de cámara
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.CAMERA},
                    CAMERA_PERMISSION_REQUEST);
        }

        // Botón manual (opcional)
        Button openRegisterButton = findViewById(R.id.button_open_register);
        openRegisterButton.setOnClickListener(v -> {
            Intent intent = new Intent(MainActivity.this, RegisterFaceActivity.class);
            startActivity(intent);
        });

        // Inicializar sensores
        sensorManager = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
        if (sensorManager != null) {
            accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        }
    }

    // Inicia cámara
    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture =
                ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();
                bindPreviewAndAnalyzer(cameraProvider);
            } catch (ExecutionException | InterruptedException e) {
                e.printStackTrace();
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void bindPreviewAndAnalyzer(@NonNull ProcessCameraProvider cameraProvider) {
        Preview preview = new Preview.Builder().build();
        CameraSelector cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA;
        ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build();

        imageAnalysis.setAnalyzer(cameraExecutor, imageProxy -> {
            if (detectionActive) {
                processImageProxy(imageProxy);
            } else {
                imageProxy.close();
            }
        });

        preview.setSurfaceProvider(previewView.getSurfaceProvider());
        cameraProvider.unbindAll();
        cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);
    }

    private void processImageProxy(ImageProxy imageProxy) {
        try {
            if (graphicOverlay != null) {
                graphicOverlay.setCameraInfo(
                        imageProxy.getWidth(),
                        imageProxy.getHeight(),
                        CameraCharacteristics.LENS_FACING_FRONT
                );
            }
            @SuppressWarnings("UnsafeOptInUsageError")
            InputImage image = InputImage.fromMediaImage(
                    imageProxy.getImage(),
                    imageProxy.getImageInfo().getRotationDegrees()
            );

            faceDetector.process(image)
                    .addOnSuccessListener(this::drawFaces)
                    .addOnFailureListener(e -> Log.e(TAG, "Detection failed: ", e))
                    .addOnCompleteListener(task -> imageProxy.close());
        } catch (Exception e) {
            imageProxy.close();
        }
    }

    private void drawFaces(List<Face> faces) {
        graphicOverlay.clear();
        if (faces.isEmpty()) return;

        for (Face face : faces) {
            FaceContourGraphic graphic = new FaceContourGraphic(graphicOverlay);
            graphicOverlay.add(graphic);
            graphic.updateFace(face);

            OwnerProfile profile = OwnerProfile.getInstance();
            if (!profile.isRegistered()) {
                continue;
            }

            try {
                Bitmap bitmapFrame = previewView.getBitmap();
                if (bitmapFrame == null) return;

                Matrix matrix = new Matrix();
                matrix.preScale(-1f, 1f);
                bitmapFrame = Bitmap.createBitmap(bitmapFrame, 0, 0,
                        bitmapFrame.getWidth(), bitmapFrame.getHeight(), matrix, true);

                Rect box = face.getBoundingBox();
                int cx = box.centerX();
                int cy = box.centerY();
                int size = Math.max(box.width(), box.height());
                int left = Math.max(cx - size / 2, 0);
                int top = Math.max(cy - size / 2, 0);
                int width = Math.min(size, bitmapFrame.getWidth() - left);
                int height = Math.min(size, bitmapFrame.getHeight() - top);

                Bitmap croppedFace = Bitmap.createBitmap(bitmapFrame, left, top, width, height);
                croppedFace = Bitmap.createScaledBitmap(croppedFace, 160, 160, true);

                float[] currentEmbedding = faceNetModel.getEmbedding(croppedFace);
                normalize(currentEmbedding);

                float distance = euclideanDistance(currentEmbedding, profile.getOwnerEmbedding());

                if (distance < 1.2f) {
                    Toast.makeText(this, "✅ Propietario detectado", Toast.LENGTH_SHORT).show();
                } else {
                    Toast.makeText(this, "🚨 Rostro desconocido", Toast.LENGTH_SHORT).show();
                }
            } catch (Exception e) {
                Log.e("FaceCompare", "Error al comparar rostro", e);
            }
        }
    }

    // Sensores: activar detección con agitar
    @Override
    public void onSensorChanged(SensorEvent event) {
        float x = event.values[0];
        float y = event.values[1];
        float z = event.values[2];

        double acceleration = Math.sqrt(x * x + y * y + z * z) - SensorManager.GRAVITY_EARTH;
        if (acceleration > SHAKE_THRESHOLD) {
            long currentTime = System.currentTimeMillis();
            if (currentTime - lastShakeTime > 2000) {
                lastShakeTime = currentTime;
                detectionActive = !detectionActive;
                Toast.makeText(this,
                        detectionActive ? "🟢 Detección facial activada" : "🔴 Detección facial desactivada",
                        Toast.LENGTH_SHORT).show();
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) { }

    @Override
    protected void onResume() {
        super.onResume();
        if (accelerometer != null)
            sensorManager.registerListener(this, accelerometer, SensorManager.SENSOR_DELAY_UI);
    }

    @Override
    protected void onPause() {
        super.onPause();
        sensorManager.unregisterListener(this);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        faceDetector.close();
        faceNetModel.close();
        cameraExecutor.shutdown();
    }

    private void normalize(float[] emb) {
        float norm = 0f;
        for (float v : emb) norm += v * v;
        norm = (float) Math.sqrt(norm);
        if (norm > 0) {
            for (int i = 0; i < emb.length; i++) emb[i] /= norm;
        }
    }

    private float euclideanDistance(float[] a, float[] b) {
        float sum = 0f;
        for (int i = 0; i < a.length; i++) {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return (float) Math.sqrt(sum);
    }
}
