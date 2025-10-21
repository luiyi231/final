package com.google.codelab.mlkit;

import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.ImageDecoder;
import android.graphics.Rect;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.Toast;

import androidx.activity.EdgeToEdge;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import com.google.codelab.mlkit.data.FaceNetModel;
import com.google.codelab.mlkit.data.OwnerProfile;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.List;

public class RegisterFaceActivity extends AppCompatActivity {

    private static final int PICK_IMAGE_REQUEST = 100;
    private static final String TAG = "RegisterFaceActivity";
    private ImageView selectedImageView;
    private Button selectImageButton;
    private Bitmap selectedBitmap;
    private FaceDetector faceDetector;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_register_face);

        selectedImageView = findViewById(R.id.selected_image);
        selectImageButton = findViewById(R.id.button_select_image);

        FaceDetectorOptions options = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .build();

        faceDetector = FaceDetection.getClient(options);

        selectImageButton.setOnClickListener(v -> openGallery());
    }

    // Abrir la galería para seleccionar imagen ---------------
    private void openGallery() {
        Intent intent = new Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
        intent.setType("image/*");
        startActivityForResult(intent, PICK_IMAGE_REQUEST);
    }

    // Recibir la imagen seleccionada -------------------------
    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);

        if (requestCode == PICK_IMAGE_REQUEST && resultCode == RESULT_OK && data != null) {
            Uri imageUri = data.getData();
            try {
                if (Build.VERSION.SDK_INT >= 29) {
                    ImageDecoder.Source source = ImageDecoder.createSource(this.getContentResolver(), imageUri);
                    selectedBitmap = ImageDecoder.decodeBitmap(source, (decoder, info, source1) -> {
                        decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE); // fuerza CPU
                        decoder.setMutableRequired(true);
                    });
                } else {
                    selectedBitmap = MediaStore.Images.Media.getBitmap(this.getContentResolver(), imageUri);
                    selectedBitmap = selectedBitmap.copy(Bitmap.Config.ARGB_8888, true);
                }


                selectedImageView.setImageBitmap(selectedBitmap);
                detectFace(selectedBitmap);

            } catch (IOException e) {
                e.printStackTrace();
                Toast.makeText(this, "Error al cargar la imagen", Toast.LENGTH_SHORT).show();
            }
        }
    }

    private void detectFace(Bitmap bitmap) {
        InputImage image = InputImage.fromBitmap(bitmap, 0);
        faceDetector.process(image)
                .addOnSuccessListener(faces -> handleDetectedFaces(faces, bitmap))
                .addOnFailureListener(e -> {
                    Toast.makeText(this, "Error al procesar imagen", Toast.LENGTH_SHORT).show();
                    Log.e(TAG, "Detection failed", e);
                });
    }
    private void handleDetectedFaces(List<Face> faces, Bitmap originalBitmap) {
        if (faces.isEmpty()) {
            Toast.makeText(this, "No se detectó ningún rostro", Toast.LENGTH_SHORT).show();
            return;
        }

        Face face = faces.get(0);

        // --- Recorte centrado y seguro ---
        Rect box = face.getBoundingBox();
        int cx = box.centerX();
        int cy = box.centerY();
        int size = Math.max(box.width(), box.height());
        int left = Math.max(cx - size / 2, 0);
        int top = Math.max(cy - size / 2, 0);
        int width = Math.min(size, originalBitmap.getWidth() - left);
        int height = Math.min(size, originalBitmap.getHeight() - top);

        Bitmap croppedFace = Bitmap.createBitmap(originalBitmap, left, top, width, height);
        croppedFace = Bitmap.createScaledBitmap(croppedFace, 160, 160, true);
        croppedFace = croppedFace.copy(Bitmap.Config.ARGB_8888, true);

        FaceNetModel model = new FaceNetModel(this);
        float[] embedding = model.getEmbedding(croppedFace);
        model.close();

        normalize(embedding); // <<< añade esta línea
        showNameDialog(croppedFace, embedding);
    }
    private void showNameDialog(Bitmap croppedFace, float[] embedding) {
        AlertDialog.Builder builder = new AlertDialog.Builder(this);
        builder.setTitle("Registrar propietario");
        builder.setMessage("¿Deseas guardar este rostro como propietario?");
        builder.setPositiveButton("Sí", (dialog, which) -> {
            OwnerProfile profile = OwnerProfile.getInstance();
            profile.clear();
            profile.setOwnerFaceBitmap(croppedFace);
            profile.setOwnerEmbedding(embedding);

            Toast.makeText(this, "Rostro del propietario guardado", Toast.LENGTH_LONG).show();
            finish();
        });
        builder.setNegativeButton("Cancelar", (dialog, which) -> dialog.dismiss());
        builder.show();
    }
    @Override
    protected void onDestroy() {
        super.onDestroy();
        faceDetector.close();
    }
    private void normalize(float[] emb) {
        float norm = 0f;
        for (float v : emb) norm += v * v;
        norm = (float) Math.sqrt(norm);
        if (norm > 0) {
            for (int i = 0; i < emb.length; i++) emb[i] /= norm;
        }
    }
}