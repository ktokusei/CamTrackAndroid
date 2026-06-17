package com.example.camtrack

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Paint
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.withContext
import java.nio.FloatBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

enum class TrackingMode { HUMAN, DOG }
data class Keypoint(val x: Float, val y: Float, val confidence: Float)

// MediaPipe PoseLandmarker returns 33 BlazePose landmarks (NOT 17-point COCO).
val HUMAN_BONES = listOf(
    11 to 12,                 // shoulders
    11 to 13, 13 to 15,       // left arm
    12 to 14, 14 to 16,       // right arm
    11 to 23, 12 to 24, 23 to 24, // torso
    23 to 25, 25 to 27,       // left leg
    24 to 26, 26 to 28        // right leg
)

// Curated to the biomechanical joints (legs + tail), matching the web app.
// Drawing fewer points is purely cosmetic — it does NOT affect detection
// precision/recall (that's governed by the box-confidence threshold).
// Indices 14-23 (face/ears/withers) are dropped; 20-23 barely register anyway.
val DOG_BONES = listOf(
    2 to 1, 1 to 0,     // front-left leg
    8 to 7, 7 to 6,     // front-right leg
    5 to 4, 4 to 3,     // rear-left leg
    11 to 10, 10 to 9,  // rear-right leg
    2 to 8,             // shoulders (withers)
    5 to 11,            // hips (pelvis)
    2 to 5, 8 to 11,    // flanks (spine)
    11 to 12, 12 to 13  // tail
)

val HUMAN_LABELS = mapOf(
    11 to "Shoulder (L)", 12 to "Shoulder (R)",
    13 to "Elbow (L)",    14 to "Elbow (R)",
    15 to "Wrist (L)",    16 to "Wrist (R)",
    23 to "Hip (L)",      24 to "Hip (R)",
    25 to "Knee (L)",     26 to "Knee (R)",
    27 to "Ankle (L)",    28 to "Ankle (R)"
)

// Same joint-type color convention as the dog (front-limb chain cyan->pink->
// orange, leg chain green->yellow->magenta).
val HUMAN_COLORS = mapOf(
    11 to 0xFF00E5FF, 12 to 0xFF00E5FF,   // shoulders - cyan
    13 to 0xFFFF2D8E, 14 to 0xFFFF2D8E,   // elbows    - hot pink
    15 to 0xFFFF9800, 16 to 0xFFFF9800,   // wrists     - orange
    23 to 0xFF22DD22, 24 to 0xFF22DD22,   // hips      - green
    25 to 0xFFFACC15, 26 to 0xFFFACC15,   // knees     - yellow
    27 to 0xFFD633FF, 28 to 0xFFD633FF    // ankles    - magenta
).mapValues { Color(it.value) }

val DOG_LABELS = mapOf(
    0 to "Paw (L)",   1 to "Elbow (L)",  2 to "Shoulder (L)",
    6 to "Paw (R)",   7 to "Elbow (R)",  8 to "Shoulder (R)",
    3 to "Ankle (L)", 4 to "Knee (L)",   5 to "Hip (L)",
    9 to "Ankle (R)", 10 to "Knee (R)", 11 to "Hip (R)",
    12 to "Tail"
)

// Per-joint dot colors mirroring the web app (color = joint type, not side).
val DOG_COLORS = mapOf(
    2 to 0xFF00E5FF, 8 to 0xFF00E5FF,    // shoulders - cyan
    1 to 0xFFFF2D8E, 7 to 0xFFFF2D8E,    // elbows    - hot pink
    0 to 0xFFFF9800, 6 to 0xFFFF9800,    // paws      - orange
    5 to 0xFF22DD22, 11 to 0xFF22DD22,   // hips      - green
    4 to 0xFFFACC15, 10 to 0xFFFACC15,   // knees     - yellow
    3 to 0xFFD633FF, 9 to 0xFFD633FF,    // ankles    - magenta
    12 to 0xFFB388FF, 13 to 0xFFB388FF   // tail      - violet
).mapValues { Color(it.value) }

class MainActivity : ComponentActivity() {
    private lateinit var cameraExecutor: ExecutorService

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        cameraExecutor = Executors.newSingleThreadExecutor()
        setContent {
            MaterialTheme {
                CamTrackApp(cameraExecutor, this@MainActivity)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }
}

@Composable
fun CamTrackApp(cameraExecutor: ExecutorService, lifecycleOwner: LifecycleOwner) {
    val context = LocalContext.current

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { hasCameraPermission = it }

    LaunchedEffect(Unit) {
        if (!hasCameraPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    if (!hasCameraPermission) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text("Camera permission required")
        }
        return
    }

    var mode by remember { mutableStateOf(TrackingMode.HUMAN) }
    var useFrontCamera by remember { mutableStateOf(false) }
    val keypointsFlow = remember { MutableStateFlow<List<Keypoint>>(emptyList()) }
    val keypoints by keypointsFlow.collectAsState()
    val bitmapSizeFlow = remember { MutableStateFlow(480 to 640) }
    val bitmapSize by bitmapSizeFlow.collectAsState()
    val perfFlow = remember { MutableStateFlow("") }
    val perf by perfFlow.collectAsState()

    val poseLandmarker = remember {
        fun build(delegate: Delegate) = PoseLandmarker.createFromOptions(context,
            PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder()
                    .setModelAssetPath("pose_landmarker_lite.task")
                    .setDelegate(delegate)        // run on the phone GPU
                    .build())
                .setRunningMode(RunningMode.IMAGE)
                .setNumPoses(1)
                .build()
        )
        // Prefer GPU; fall back to CPU if GPU delegate init fails on this device.
        runCatching { build(Delegate.GPU) }
            .onFailure { Log.w("CamTrack", "MediaPipe GPU delegate failed, using CPU: ${it.message}") }
            .recoverCatching { build(Delegate.CPU) }
            .onFailure { Log.e("CamTrack", "MediaPipe init: ${it.message}") }
            .getOrNull()
    }

    val ortSession = remember {
        runCatching {
            val bytes = context.assets.open("dog-pose-best.onnx").readBytes()
            OrtEnvironment.getEnvironment().createSession(bytes,
                OrtSession.SessionOptions().apply {
                    // NNAPI can't run the whole YOLOv8 graph, so it partitions and
                    // bounces tensors CPU<->NNAPI every frame -> ~200ms. Optimized
                    // CPU (MLAS, multi-threaded) is much faster for this model.
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(4)
                }
            )
        }.onFailure { Log.e("CamTrack", "ONNX init: ${it.message}") }.getOrNull()
    }

    val previewView = remember { PreviewView(context) }

    LaunchedEffect(useFrontCamera) {
        val cameraProvider = withContext(Dispatchers.IO) {
            ProcessCameraProvider.getInstance(context).get()
        }
        val preview = Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .build()
            .also { it.setSurfaceProvider(previewView.surfaceProvider) }
        val analysis = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        // Temporal smoothing: hold the last good detection for a few frames so the
        // overlay doesn't flicker when confidence wobbles near the threshold
        // (notably for hard poses like a lying dog ~0.23 vs the 0.15 gate).
        var lastKeypoints: List<Keypoint> = emptyList()
        var staleFrames = 0
        var lastMode = mode
        val maxStaleFrames = 5

        // Perf instrumentation: inference latency + smoothed end-to-end fps.
        var lastFrameNs = 0L
        var fpsEma = 0f

        analysis.setAnalyzer(cameraExecutor) { proxy ->
            val rotation = proxy.imageInfo.rotationDegrees
            var bmp = proxy.toBitmap()
            if (rotation != 0) {
                val matrix = android.graphics.Matrix()
                matrix.postRotate(rotation.toFloat())
                bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
            }
            bitmapSizeFlow.value = bmp.width to bmp.height

            // Drop any held detection when the mode changes (index schemes differ).
            if (mode != lastMode) {
                lastKeypoints = emptyList(); staleFrames = 0; lastMode = mode
            }

            val t0 = System.nanoTime()
            val fresh = when (mode) {
                TrackingMode.HUMAN -> runHumanInference(poseLandmarker, bmp)
                TrackingMode.DOG   -> ortSession?.let { runDogInference(it, bmp) } ?: emptyList()
            }
            val inferMs = (System.nanoTime() - t0) / 1_000_000.0

            keypointsFlow.value = if (fresh.isNotEmpty()) {
                lastKeypoints = fresh; staleFrames = 0; fresh
            } else if (staleFrames < maxStaleFrames) {
                staleFrames++; lastKeypoints
            } else {
                lastKeypoints = emptyList(); emptyList()
            }

            val nowNs = System.nanoTime()
            if (lastFrameNs != 0L) {
                val inst = 1e9f / (nowNs - lastFrameNs)
                fpsEma = if (fpsEma == 0f) inst else fpsEma * 0.9f + inst * 0.1f
            }
            lastFrameNs = nowNs
            perfFlow.value = "%d×%d · %.0f ms · %.1f fps"
                .format(bmp.width, bmp.height, inferMs, fpsEma)

            proxy.close()
        }

        val selector = if (useFrontCamera) CameraSelector.DEFAULT_FRONT_CAMERA
                       else CameraSelector.DEFAULT_BACK_CAMERA
        cameraProvider.unbindAll()
        cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
    }

    Box(Modifier.fillMaxSize()) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())

        // Perf readout (inference ms + fps), top-left like the web app's ?debug.
        Text(
            text = perf,
            color = Color(0xFF00FF66),
            fontSize = 13.sp,
            fontFamily = FontFamily.Monospace,
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(top = 48.dp, start = 12.dp)
                .background(Color(0x88000000))
                .padding(horizontal = 8.dp, vertical = 4.dp)
        )

        Canvas(modifier = Modifier.fillMaxSize()) {
            val (bmpW, bmpH) = bitmapSize
            val scale = maxOf(size.width / bmpW, size.height / bmpH)
            val offsetX = (size.width - bmpW * scale) / 2f
            val offsetY = (size.height - bmpH * scale) / 2f
            val kpPos = { kp: Keypoint ->
                // PreviewView mirrors the front camera (selfie view), so mirror x too.
                val nx = if (useFrontCamera) 1f - kp.x else kp.x
                Offset(
                    nx * bmpW * scale + offsetX,
                    kp.y * bmpH * scale + offsetY
                )
            }

            val isDog = mode == TrackingMode.DOG
            val bones = if (isDog) DOG_BONES else HUMAN_BONES
            val usedIndices = bones.flatMap { (a, b) -> listOf(a, b) }.toSet()
            val labels = if (isDog) DOG_LABELS else HUMAN_LABELS
            val colors = if (isDog) DOG_COLORS else HUMAN_COLORS
            // Both modes: white bones + per-joint colored dots with a white outline.
            val boneColor = Color.White.copy(alpha = 0.85f)
            val dotColorOf = { idx: Int -> colors[idx] ?: Color.White }

            for ((a, b) in bones) {
                if (a >= keypoints.size || b >= keypoints.size) continue
                val ka = keypoints[a]; val kb = keypoints[b]
                if (ka.confidence < 0.3f || kb.confidence < 0.3f) continue
                drawLine(boneColor, kpPos(ka), kpPos(kb), strokeWidth = 4f)
            }

            val textPaint = Paint().apply {
                color = android.graphics.Color.WHITE
                textSize = 28f
                isAntiAlias = true
                setShadowLayer(3f, 1f, 1f, android.graphics.Color.BLACK)
            }
            for ((idx, kp) in keypoints.withIndex()) {
                if (idx !in usedIndices) continue
                if (kp.confidence < 0.3f) continue
                val pos = kpPos(kp)
                // colored dot with white outline ring
                drawCircle(Color.White, 13f, pos)
                drawCircle(dotColorOf(idx), 9f, pos)
                val label = labels[idx]
                if (label != null) {
                    drawContext.canvas.nativeCanvas.drawText(label, pos.x + 16f, pos.y + 8f, textPaint)
                }
            }
        }

        Row(
            modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 40.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Button(
                onClick = { mode = TrackingMode.HUMAN },
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (mode == TrackingMode.HUMAN)
                        Color(0xFF00E5FF) else Color(0x55FFFFFF)
                )
            ) { Text("Human", color = Color.Black) }
            Button(
                onClick = { mode = TrackingMode.DOG },
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (mode == TrackingMode.DOG)
                        Color(0xFFFF9800) else Color(0x55FFFFFF)
                )
            ) { Text("Dog", color = Color.Black) }
        }

        // Camera flip toggle, lower-right like typical camera apps.
        FloatingActionButton(
            onClick = { useFrontCamera = !useFrontCamera },
            containerColor = Color(0xCC222222),
            contentColor = Color.White,
            modifier = Modifier
                .align(Alignment.BottomEnd)
                .padding(end = 24.dp, bottom = 40.dp)
        ) {
            Text("🔄", fontSize = 24.sp)
        }
    }
}

fun runHumanInference(landmarker: PoseLandmarker?, bitmap: Bitmap): List<Keypoint> {
    landmarker ?: return emptyList()
    return runCatching {
        val result = landmarker.detect(BitmapImageBuilder(bitmap).build())
        result.landmarks().firstOrNull()?.map { lm ->
            Keypoint(lm.x(), lm.y(), lm.visibility().orElse(0f))
        } ?: emptyList()
    }.getOrElse { emptyList() }
}

fun runDogInference(session: OrtSession, bitmap: Bitmap): List<Keypoint> {
    val sz = 320
    val bw = bitmap.width
    val bh = bitmap.height

    // Letterbox to sz x sz preserving aspect ratio (gray pad), like Ultralytics.
    // A naive squish-resize distorts non-square frames and tanks detection
    // confidence on harder poses (e.g. lying down: 0.01 squished vs 0.23 letterboxed).
    val scale = minOf(sz.toFloat() / bw, sz.toFloat() / bh)
    val nw = Math.round(bw * scale)
    val nh = Math.round(bh * scale)
    val padX = (sz - nw) / 2f
    val padY = (sz - nh) / 2f

    val letterboxed = Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888)
    android.graphics.Canvas(letterboxed).apply {
        drawColor(android.graphics.Color.rgb(114, 114, 114))
        drawBitmap(Bitmap.createScaledBitmap(bitmap, nw, nh, true), padX, padY, null)
    }

    val pixels = IntArray(sz * sz).also { letterboxed.getPixels(it, 0, sz, 0, 0, sz, sz) }
    val buf = FloatBuffer.allocate(3 * sz * sz)
    val stride = sz * sz
    pixels.forEachIndexed { i, px ->
        buf.put(i,            ((px shr 16) and 0xFF) / 255f)
        buf.put(stride + i,   ((px shr 8)  and 0xFF) / 255f)
        buf.put(2 * stride + i, (px        and 0xFF) / 255f)
    }

    val env = OrtEnvironment.getEnvironment()
    val tensor = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, sz.toLong(), sz.toLong()))
    val out = session.run(mapOf(session.inputNames.first() to tensor))
    val raw = ((out[0].value as Array<*>)[0] as Array<FloatArray>) // (77, 2100)
    tensor.close(); out.close()

    var bestIdx = -1; var bestConf = 0.15f
    for (i in raw[4].indices) {
        if (raw[4][i] > bestConf) { bestConf = raw[4][i]; bestIdx = i }
    }
    if (bestIdx < 0) return emptyList()

    // Model outputs keypoint x/y normalized to [0,1] within the letterboxed
    // canvas. Undo the letterbox so coords are normalized to the original frame.
    return (0 until 24).map { k ->
        val b = 5 + k * 3
        val fx = (raw[b][bestIdx] * sz - padX) / nw
        val fy = (raw[b + 1][bestIdx] * sz - padY) / nh
        Keypoint(fx, fy, raw[b + 2][bestIdx])
    }
}
