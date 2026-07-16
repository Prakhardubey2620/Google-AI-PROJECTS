package com.example.fruitfreshness

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.example.fruitfreshness.databinding.ActivityMainBinding
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var interpreter: Interpreter
    private lateinit var labels: List<String>

    private val imgSize = 224
    private val modelFileName = "fruit_freshness_quantized.tflite"
    private val labelsFileName = "labels.txt"

    private var latestImageUri: Uri? = null

    private val pickImageLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            uri?.let { classifyImage(it) }
        }

    private val takePictureLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { success: Boolean ->
            if (success) {
                latestImageUri?.let { classifyImage(it) }
            }
        }

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted: Boolean ->
            if (isGranted) {
                openCamera()
            } else {
                Toast.makeText(this, "Camera permission is required to take photos", Toast.LENGTH_SHORT).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupToolbar()
        
        try {
            interpreter = Interpreter(loadModelFile())
            labels = loadLabels()
        } catch (e: Exception) {
            Toast.makeText(this, "Error loading model: ${e.message}", Toast.LENGTH_LONG).show()
        }

        binding.btnPickImage.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        binding.btnCamera.setOnClickListener {
            openCamera()
        }
    }

    private fun setupToolbar() {
        setSupportActionBar(binding.toolbar)
    }

    private fun openCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            try {
                val photoFile = createImageFile()
                latestImageUri = FileProvider.getUriForFile(
                    this,
                    "${packageName}.fileprovider",
                    photoFile
                )
                takePictureLauncher.launch(latestImageUri)
            } catch (e: Exception) {
                Toast.makeText(this, "Failed to create image file: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun createImageFile(): File {
        val timeStamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())
        val storageDir = getExternalFilesDir(Environment.DIRECTORY_PICTURES)
        return File.createTempFile("JPEG_${timeStamp}_", ".jpg", storageDir)
    }

    private fun loadModelFile(): MappedByteBuffer {
        val fd = assets.openFd(modelFileName)
        val inputStream = FileInputStream(fd.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fd.startOffset,
            fd.declaredLength
        )
    }

    private fun loadLabels(): List<String> {
        val reader = BufferedReader(InputStreamReader(assets.open(labelsFileName)))
        return reader.readLines().filter { it.isNotBlank() }
    }

    private fun classifyImage(uri: Uri) {
        try {
            val inputStream = contentResolver.openInputStream(uri)
            val original = BitmapFactory.decodeStream(inputStream)
            binding.imageView.setImageBitmap(original)
            
            // UI state reset
            binding.resultCard.visibility = View.GONE
            binding.heatmapOverlay.visibility = View.GONE
            
            // Start scanning animation
            runScanningAnimation {
                processInference(original)
            }

        } catch (e: Exception) {
            Toast.makeText(this, "Failed to load image", Toast.LENGTH_SHORT).show()
        }
    }

    private fun runScanningAnimation(onComplete: () -> Unit) {
        binding.scanLine.visibility = View.VISIBLE
        binding.scanLine.translationY = 0f
        
        binding.scanLine.animate()
            .translationY(binding.imageView.height.toFloat())
            .setDuration(1500)
            .withEndAction {
                binding.scanLine.visibility = View.GONE
                onComplete()
            }
            .start()
    }

    private fun processInference(bitmap: Bitmap) {
        if (!::interpreter.isInitialized || !::labels.isInitialized) {
            Toast.makeText(this, "Model not ready. Check error message on start.", Toast.LENGTH_LONG).show()
            return
        }
        val resized = Bitmap.createScaledBitmap(bitmap, imgSize, imgSize, true)
        val inputBuffer = bitmapToByteBuffer(resized)

        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(inputBuffer, output)

        val probs = output[0]
        var maxIdx = 0
        for (i in probs.indices) {
            if (probs[i] > probs[maxIdx]) maxIdx = i
        }

        displayResult(labels[maxIdx], probs[maxIdx])
    }

    private fun displayResult(label: String, confidence: Float) {
        binding.resultCard.visibility = View.VISIBLE
        binding.tvResult.text = label
        binding.tvConfidence.text = "Confidence: %.1f%%".format(confidence * 100)
        binding.confidenceProgress.setProgress((confidence * 100).toInt(), true)

        val isRotten = label.contains("rot", ignoreCase = true)
        val color = if (isRotten) {
            android.R.color.holo_red_dark
        } else {
            android.R.color.holo_green_dark
        }
        
        binding.tvResult.setTextColor(getColor(color))
        binding.statusIndicator.setBackgroundColor(getColor(color))
        binding.confidenceProgress.setIndicatorColor(getColor(color))
    }

    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * imgSize * imgSize * 3)
        buffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(imgSize * imgSize)
        bitmap.getPixels(pixels, 0, imgSize, 0, 0, imgSize, imgSize)

        for (pixel in pixels) {
            val r = (pixel shr 16 and 0xFF).toFloat()
            val g = (pixel shr 8 and 0xFF).toFloat()
            val b = (pixel and 0xFF).toFloat()
            buffer.putFloat(r)
            buffer.putFloat(g)
            buffer.putFloat(b)
        }
        return buffer
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::interpreter.isInitialized) {
            interpreter.close()
        }
    }
}