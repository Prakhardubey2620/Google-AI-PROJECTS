package com.example.catvsdogmodel

import android.Manifest
import android.content.pm.PackageManager
import android.content.res.AssetFileDescriptor
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.example.catvsdogmodel.databinding.ActivityMainBinding
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.nio.MappedByteBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.*

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var interpreter: Interpreter? = null
    private var bitmap: Bitmap? = null
    private var photoUri: Uri? = null

    companion object {
        private const val IMAGE_SIZE = 150
        private const val TAG = "MainActivity"
    }

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted: Boolean ->
            if (isGranted) {
                launchCamera()
            } else {
                Toast.makeText(this, "Camera Permission Denied", Toast.LENGTH_SHORT).show()
            }
        }

    private val cameraLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { success: Boolean ->
            if (success && photoUri != null) {
                try {
                    bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        val source = ImageDecoder.createSource(contentResolver, photoUri!!)
                        ImageDecoder.decodeBitmap(source)
                    } else {
                        @Suppress("DEPRECATION")
                        MediaStore.Images.Media.getBitmap(contentResolver, photoUri!!)
                    }
                    // Handle hardware bitmap if necessary (though rare for simple decodes)
                    bitmap = bitmap?.copy(Bitmap.Config.ARGB_8888, true)
                    binding.imageView.setImageBitmap(bitmap)
                } catch (e: Exception) {
                    Log.e(TAG, "Error loading captured image", e)
                    Toast.makeText(this, "Failed to load captured image", Toast.LENGTH_SHORT).show()
                }
            }
        }

    private val galleryLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            uri?.let {
                try {
                    bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        val source = ImageDecoder.createSource(contentResolver, uri)
                        ImageDecoder.decodeBitmap(source)
                    } else {
                        @Suppress("DEPRECATION")
                        MediaStore.Images.Media.getBitmap(contentResolver, uri)
                    }
                    bitmap = bitmap?.copy(Bitmap.Config.ARGB_8888, true)
                    binding.imageView.setImageBitmap(bitmap)
                } catch (e: Exception) {
                    Log.e(TAG, "Error loading gallery image", e)
                    Toast.makeText(this, "Failed to load gallery image", Toast.LENGTH_SHORT).show()
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        initializeInterpreter()

        binding.btnGallery.setOnClickListener {
            galleryLauncher.launch("image/*")
        }

        binding.btnCamera.setOnClickListener {
            checkCameraPermission()
        }

        binding.btnPredict.setOnClickListener {
            if (bitmap == null) {
                Toast.makeText(this, "Please Select Image", Toast.LENGTH_SHORT).show()
            } else if (interpreter == null) {
                // Try reloading if it failed initially
                initializeInterpreter()
                if (interpreter == null) {
                    Toast.makeText(this, "Model still not loaded. Ensure cat_dog_model.tflite is in assets.", Toast.LENGTH_LONG).show()
                } else {
                    predictImage(bitmap!!)
                }
            } else {
                predictImage(bitmap!!)
            }
        }
    }

    private fun initializeInterpreter() {
        try {
            interpreter = Interpreter(loadModel())
            Log.d(TAG, "Interpreter initialized successfully")
        } catch (e: Exception) {
            Log.e(TAG, "Model Loading Failed", e)
            Toast.makeText(this, "Model Loading Failed. Check logcat for details.", Toast.LENGTH_SHORT).show()
        }
    }

    @Throws(IOException::class)
    private fun loadModel(): MappedByteBuffer {
        val fileDescriptor: AssetFileDescriptor = assets.openFd("cat_dog_model.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    private fun checkCameraPermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            launchCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun launchCamera() {
        val photoFile: File? = try {
            createImageFile()
        } catch (ignored: IOException) {
            null
        }
        
        photoFile?.also {
            val uri = FileProvider.getUriForFile(
                this,
                "${packageName}.fileprovider",
                it
            )
            photoUri = uri
            cameraLauncher.launch(uri)
        }
    }

    @Throws(IOException::class)
    private fun createImageFile(): File {
        val timeStamp: String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val storageDir: File? = getExternalFilesDir(Environment.DIRECTORY_PICTURES)
        return File.createTempFile("JPEG_${timeStamp}_", ".jpg", storageDir)
    }

    private fun predictImage(bitmap: Bitmap) {
        val modelInterpreter = interpreter ?: return
        
        // Ensure bitmap is in correct format
        val argbBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val resizedBitmap = Bitmap.createScaledBitmap(argbBitmap, IMAGE_SIZE, IMAGE_SIZE, true)
        
        val inputBuffer = ByteBuffer.allocateDirect(4 * IMAGE_SIZE * IMAGE_SIZE * 3)
        inputBuffer.order(ByteOrder.nativeOrder())

        val intValues = IntArray(IMAGE_SIZE * IMAGE_SIZE)
        resizedBitmap.getPixels(intValues, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)

        var pixel = 0
        for (row in 0 until IMAGE_SIZE) {
            for (col in 0 until IMAGE_SIZE) {
                val value = intValues[pixel++]
                inputBuffer.putFloat(((value shr 16) and 0xFF) / 255.0f)
                inputBuffer.putFloat(((value shr 8) and 0xFF) / 255.0f)
                inputBuffer.putFloat((value and 0xFF) / 255.0f)
            }
        }

        val output = Array(1) { FloatArray(1) }
        modelInterpreter.run(inputBuffer, output)

        val score = output[0][0]
        if (score >= 0.5f) {
            binding.txtResult.text = getString(R.string.prediction_result, "Dog 🐶")
            binding.txtConfidence.text = getString(R.string.confidence_score, "%.2f %%".format(score * 100))
        } else {
            binding.txtResult.text = getString(R.string.prediction_result, "Cat 🐱")
            binding.txtConfidence.text = getString(R.string.confidence_score, "%.2f %%".format((1 - score) * 100))
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        interpreter?.close()
    }
}
