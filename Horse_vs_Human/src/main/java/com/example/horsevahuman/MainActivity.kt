package com.example.horsevahuman

import android.Manifest
import android.content.res.AssetFileDescriptor
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.util.Log
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private val TAG = "MainActivityDebug"

    private lateinit var imageView: ImageView
    private lateinit var btnCamera: Button
    private lateinit var btnGallery: Button
    private lateinit var btnPredict: Button
    private lateinit var txtResult: TextView

    private lateinit var interpreter: Interpreter

    private var selectedBitmap: Bitmap? = null
    private var photoUri: Uri? = null

    // ==========================
    // Camera Launcher
    // ==========================

    private val cameraLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { success ->

            if (success) {
                photoUri?.let { uri ->
                    try {
                        val inputStream = contentResolver.openInputStream(uri)
                        val bitmap = BitmapFactory.decodeStream(inputStream)
                        inputStream?.close()
                        
                        if (bitmap != null) {
                            selectedBitmap = bitmap
                            imageView.setImageBitmap(bitmap)
                            txtResult.text = "Photo Captured"
                        }
                    } catch (e: Exception) {
                        e.printStackTrace()
                        Toast.makeText(this, "Failed to load captured photo", Toast.LENGTH_SHORT).show()
                    }
                }
            }

        }

    // ==========================
    // Gallery Launcher
    // ==========================

    private val galleryLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->

            uri?.let {
                try {
                    val inputStream: InputStream? = contentResolver.openInputStream(it)
                    val bitmap = BitmapFactory.decodeStream(inputStream)
                    inputStream?.close()

                    if (bitmap != null) {
                        selectedBitmap = bitmap
                        imageView.setImageBitmap(bitmap)
                        txtResult.text = "Image Loaded"
                    }
                } catch (e: Exception) {
                    e.printStackTrace()
                    Toast.makeText(this, "Failed to load image", Toast.LENGTH_SHORT).show()
                }
            }

        }

    // ==========================
    // Camera Permission
    // ==========================

    private val permissionLauncher =
        registerForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { granted ->

            if (granted) {

                launchCamera()

            } else {
                Toast.makeText(this, "Camera permission denied", Toast.LENGTH_SHORT).show()
            }

        }

    private fun launchCamera() {
        try {
            val photoFile = createImageFile()
            val uri = FileProvider.getUriForFile(
                this,
                "com.example.horsevahuman.fileprovider",
                photoFile
            )
            photoUri = uri
            cameraLauncher.launch(uri)
        } catch (e: Exception) {
            e.printStackTrace()
            Log.e(TAG, "launchCamera: Error creating file or URI", e)
            Toast.makeText(this, "Camera Error: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun createImageFile(): File {
        val timeStamp: String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())
        val storageDir: File? = getExternalFilesDir(Environment.DIRECTORY_PICTURES) ?: filesDir
        if (storageDir?.exists() == false) {
            storageDir.mkdirs()
        }
        return File.createTempFile(
            "JPEG_${timeStamp}_",
            ".jpg",
            storageDir
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Log.d(TAG, "onCreate: Starting")

        setContentView(R.layout.activity_main)
        Log.d(TAG, "onCreate: Layout set")

        imageView = findViewById(R.id.imageView)
        btnCamera = findViewById(R.id.btnCamera)
        btnGallery = findViewById(R.id.btnGallery)
        btnPredict = findViewById(R.id.btnPredict)
        txtResult = findViewById(R.id.txtResult)

        // Load TensorFlow Lite Model
        try {
            Log.d(TAG, "onCreate: Loading model")
            interpreter = Interpreter(loadModelFile())
            Log.d(TAG, "onCreate: Model loaded successfully")
        } catch (e: Exception) {
            Log.e(TAG, "onCreate: Model loading failed", e)
            e.printStackTrace()
            Toast.makeText(this, "Failed to load model: ${e.message}", Toast.LENGTH_LONG).show()
        }

        // ==========================
        // Camera Button
        // ==========================

        btnCamera.setOnClickListener {

            if (ContextCompat.checkSelfPermission(
                    this,
                    Manifest.permission.CAMERA
                ) == android.content.pm.PackageManager.PERMISSION_GRANTED
            ) {

                launchCamera()

            } else {

                permissionLauncher.launch(Manifest.permission.CAMERA)

            }

        }

        // ==========================
        // Gallery Button
        // ==========================

        btnGallery.setOnClickListener {

            galleryLauncher.launch("image/*")

        }

        // ==========================
        // Predict Button
        // ==========================

        btnPredict.setOnClickListener {

            selectedBitmap?.let {

                predictImage(it)

            }

        }

    }

    // ==========================
    // Load Model
    // ==========================

    private fun loadModelFile(): MappedByteBuffer {

        val fileDescriptor: AssetFileDescriptor =
            assets.openFd("horse_human_model.tflite")

        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)

        val fileChannel = inputStream.channel

        val startOffset = fileDescriptor.startOffset

        val declaredLength = fileDescriptor.declaredLength

        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            startOffset,
            declaredLength
        )
    }
    // ==========================
    // Prediction Function
    // ==========================

    private fun predictImage(bitmap: Bitmap) {
        Log.d(TAG, "predictImage: Starting prediction")
        if (!::interpreter.isInitialized) {
            Log.w(TAG, "predictImage: Interpreter not initialized")
            Toast.makeText(this, "Model not loaded", Toast.LENGTH_SHORT).show()
            return
        }

        try {
            // Resize image to model input size (150x150)
            Log.d(TAG, "predictImage: Resizing bitmap")
            val resizedBitmap = Bitmap.createScaledBitmap(bitmap, 150, 150, true)

            // Input tensor: 1 * 150 * 150 * 3 * 4 (float size) bytes
            val inputBuffer = ByteBuffer.allocateDirect(1 * 150 * 150 * 3 * 4)
            inputBuffer.order(ByteOrder.nativeOrder())

            val intValues = IntArray(150 * 150)
            resizedBitmap.getPixels(intValues, 0, 150, 0, 0, 150, 150)

            for (pixelValue in intValues) {
                inputBuffer.putFloat(((pixelValue shr 16) and 0xFF) / 255f) // Red
                inputBuffer.putFloat(((pixelValue shr 8) and 0xFF) / 255f)  // Green
                inputBuffer.putFloat((pixelValue and 0xFF) / 255f)         // Blue
            }

            inputBuffer.rewind()

            // Output tensor: [1, 1]
            val output = Array(1) { FloatArray(1) }

            // Run inference
            Log.d(TAG, "predictImage: Running inference")
            interpreter.run(inputBuffer, output)

            val confidence = output[0][0]
            Log.d(TAG, "predictImage: Inference finished. Confidence: $confidence")

            if (confidence > 0.5f) {
                txtResult.text = "Prediction : Human\nConfidence : %.2f%%"
                    .format(confidence * 100)
            } else {
                txtResult.text = "Prediction : Horse\nConfidence : %.2f%%"
                    .format((1 - confidence) * 100)
            }
        } catch (e: Exception) {
            Log.e(TAG, "predictImage: Prediction failed", e)
            e.printStackTrace()
            txtResult.text = "Error during prediction"
            Toast.makeText(this, "Prediction Error: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()

        if (::interpreter.isInitialized) {
            interpreter.close()
        }
    }

}