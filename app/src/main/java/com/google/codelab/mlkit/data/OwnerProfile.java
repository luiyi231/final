package com.google.codelab.mlkit.data;

import android.graphics.Bitmap;

public class OwnerProfile {

    private static OwnerProfile instance;

    private Bitmap ownerFaceBitmap;    // Foto del propietario
    private float[] ownerEmbedding;    // Vector del rostro

    private OwnerProfile() {

    }

    public static synchronized OwnerProfile getInstance() {
        if (instance == null) {
            instance = new OwnerProfile();
        }
        return instance;
    }

    // --- Getters y Setters ---
    public Bitmap getOwnerFaceBitmap() {
        return ownerFaceBitmap;
    }

    public void setOwnerFaceBitmap(Bitmap ownerFaceBitmap) {
        this.ownerFaceBitmap = ownerFaceBitmap;
    }

    public float[] getOwnerEmbedding() {
        return ownerEmbedding;
    }

    public void setOwnerEmbedding(float[] ownerEmbedding) {
        this.ownerEmbedding = ownerEmbedding;
    }

    // --- Utilidad para limpiar o reemplazar ---
    public void clear() {
        ownerFaceBitmap = null;
        ownerEmbedding = null;
    }
    public boolean isRegistered() {
        return ownerFaceBitmap != null && ownerEmbedding != null;
    }
}
