package com.mobileclaw.llm

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** JNI bridge to the bundled llama.cpp + mtmd (vision) runtime. */
object LlamaBridge {
    private const val TAG = "LlamaBridge"

    fun interface TokenListener {
        fun onText(text: String)
    }

    val available: Boolean

    /** Marker mtmd replaces with the model's image tokens (mtmd_default_marker()). */
    const val MEDIA_MARKER = "<__media__>"

    init {
        var ok = false
        try {
            System.loadLibrary("aimllama")
            ok = true
        } catch (t: Throwable) {
            Log.e(TAG, "无法加载 llama.cpp 原生库", t)
        }
        available = ok
    }

    external fun nativeLoad(modelPath: String, mmprojPath: String, nCtx: Int, threads: Int): Long

    external fun nativeGenerate(
        handle: Long,
        prompt: String,
        images: Array<ByteArray>,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        seed: Int,
        listener: TokenListener?,
    ): String

    external fun nativeCancel(handle: Long)

    external fun nativeFree(handle: Long)
}

/** Serialized, cached llama.cpp session for one model + projector pair. */
object LocalLlamaRuntime {
    private const val TAG = "LocalLlama"
    private val mutex = Mutex()
    private var cachedPath = ""
    private var cachedMmproj = ""
    private var handle = 0L

    suspend fun generate(
        modelPath: String,
        mmprojPath: String,
        prompt: String,
        images: List<ByteArray>,
        maxTokens: Int = 512,
        temperature: Float = 0.6f,
        topP: Float = 0.9f,
        topK: Int = 40,
        onToken: ((String) -> Unit)? = null,
    ): String = mutex.withLock {
        if (!LlamaBridge.available) {
            throw IllegalStateException("llama.cpp 原生库不可用")
        }
        withContext(Dispatchers.Default) {
            if (handle == 0L || cachedPath != modelPath || cachedMmproj != mmprojPath) {
                if (handle != 0L) LlamaBridge.nativeFree(handle).also { handle = 0L }
                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                val loaded = LlamaBridge.nativeLoad(modelPath, mmprojPath, 4096, threads)
                if (loaded == 0L) throw IllegalStateException("加载 Qwen VL 模型失败：$modelPath")
                handle = loaded
                cachedPath = modelPath
                cachedMmproj = mmprojPath
            }
            var emitted = 0
            val result = LlamaBridge.nativeGenerate(
                handle,
                prompt,
                images.toTypedArray(),
                maxTokens,
                temperature,
                topP,
                topK,
                (System.currentTimeMillis() and 0x7FFFFFFF).toInt(),
            ) { full ->
                if (onToken != null && full.length > emitted) {
                    val delta = full.substring(emitted)
                    emitted = full.length
                    onToken(delta)
                } else if (full.length > emitted) {
                    emitted = full.length
                }
            }
            result
        }
    }

    suspend fun close() = mutex.withLock {
        if (handle != 0L) {
            LlamaBridge.nativeFree(handle)
            handle = 0L
            cachedPath = ""
            cachedMmproj = ""
        }
    }
}
