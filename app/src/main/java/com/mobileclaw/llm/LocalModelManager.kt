package com.mobileclaw.llm

import android.content.Context
import android.net.Uri
import android.os.Environment
import com.mobileclaw.vpn.AppHttpProxy
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

data class LocalModelSource(
    val id: String,
    val name: String,
    val url: String,
)

data class LocalModelInfo(
    val id: String,
    val name: String,
    val family: String,
    val fileName: String,
    val url: String,
    val sources: List<LocalModelSource> = emptyList(),
    val sizeBytes: Long,
    val minRamGb: Int,
    val recommendedRamGb: Int,
    val supportsText: Boolean = true,
    val supportsVision: Boolean = false,
    val supportsAudio: Boolean = false,
    val supportsChatRuntime: Boolean = true,
    val runtimeNote: String = "",
    val installed: Boolean = false,
    val path: String = "",
    val downloadProgress: Float = 0f,
    val downloading: Boolean = false,
    val error: String = "",
    /** Optional second file (e.g. a vision projector for a GGUF VLM). */
    val fileNameMmproj: String = "",
    val urlMmproj: String = "",
    val sourcesMmproj: List<LocalModelSource> = emptyList(),
    val sizeMmprojBytes: Long = 0L,
    /** True when a complete copy of this model also sits in Download/model. */
    val backedUp: Boolean = false,
) {
    val modelId: String get() = "local:$id"
    val totalSizeBytes: Long get() = sizeBytes + sizeMmprojBytes
    val downloadSourcesMmproj: List<LocalModelSource>
        get() = sourcesMmproj.ifEmpty {
            if (urlMmproj.isBlank()) emptyList() else listOf(LocalModelSource("modelscope", "ModelScope", urlMmproj))
        }
    val isVisionResource: Boolean get() = !supportsChatRuntime && supportsVision && fileName.endsWith(".task")
    val downloadSources: List<LocalModelSource>
        get() = sources.ifEmpty { listOf(LocalModelSource("huggingface", "Hugging Face", url)) }
}

class LocalModelManager(private val context: Context) {
    private val client = OkHttpClient.Builder()
        .proxySelector(AppHttpProxy.proxySelector())
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .build()

    private val rootDir: File
        get() = File(context.filesDir, "models").also { it.mkdirs() }

    private val builtins = listOf(
        LocalModelInfo(
            id = "gemma4-e2b-litert",
            name = "Gemma 4 E2B LiteRT-LM",
            family = "Gemma 4 E2B",
            fileName = "gemma-4-E2B-it.litertlm",
            url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm?download=true",
            sources = gemmaSources(
                hfUrl = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm?download=true",
                modelscopeUrl = "https://modelscope.cn/models/litert-community/gemma-4-E2B-it-litert-lm/resolve/master/gemma-4-E2B-it.litertlm",
            ),
            sizeBytes = 2_580_000_000L,
            minRamGb = 6,
            recommendedRamGb = 8,
            supportsText = true,
            supportsVision = true,
            supportsAudio = true,
            supportsChatRuntime = true,
            runtimeNote = "litertlm",
        ),
        LocalModelInfo(
            id = "gemma4-e4b-litert",
            name = "Gemma 4 E4B LiteRT-LM",
            family = "Gemma 4 E4B",
            fileName = "gemma-4-E4B-it.litertlm",
            url = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it.litertlm?download=true",
            sources = gemmaSources(
                hfUrl = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it.litertlm?download=true",
                modelscopeUrl = "https://modelscope.cn/models/litert-community/gemma-4-E4B-it-litert-lm/resolve/master/gemma-4-E4B-it.litertlm",
            ),
            sizeBytes = 3_660_000_000L,
            minRamGb = 8,
            recommendedRamGb = 10,
            supportsText = true,
            supportsVision = true,
            supportsAudio = true,
            supportsChatRuntime = true,
            runtimeNote = "litertlm",
        ),
        LocalModelInfo(
            id = "gemma4-e2b-web-task",
            name = "Gemma 4 E2B Web Task",
            family = "Gemma 4 E2B",
            fileName = "gemma-4-E2B-it-web.task",
            url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.task?download=true",
            sources = gemmaSources(
                hfUrl = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.task?download=true",
                modelscopeUrl = "https://modelscope.cn/models/litert-community/gemma-4-E2B-it-litert-lm/resolve/master/gemma-4-E2B-it-web.task",
            ),
            sizeBytes = 2_003_697_664L,
            minRamGb = 6,
            recommendedRamGb = 8,
            supportsText = true,
            supportsVision = true,
            supportsAudio = true,
            supportsChatRuntime = false,
            runtimeNote = "web.task",
        ),
        LocalModelInfo(
            id = "gemma4-e4b-web-task",
            name = "Gemma 4 E4B Web Task",
            family = "Gemma 4 E4B",
            fileName = "gemma-4-E4B-it-web.task",
            url = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it-web.task?download=true",
            sources = gemmaSources(
                hfUrl = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it-web.task?download=true",
                modelscopeUrl = "https://modelscope.cn/models/litert-community/gemma-4-E4B-it-litert-lm/resolve/master/gemma-4-E4B-it-web.task",
            ),
            sizeBytes = 2_960_000_000L,
            minRamGb = 8,
            recommendedRamGb = 10,
            supportsText = true,
            supportsVision = true,
            supportsAudio = true,
            supportsChatRuntime = false,
            runtimeNote = "web.task",
        ),
        LocalModelInfo(
            id = "qwen25vl-3b-abliterated",
            name = "Qwen2.5-VL 3B Abliterated (GGUF)",
            family = "Qwen2.5-VL 3B",
            fileName = "ggml-model-Q4_K_M.gguf",
            url = "https://modelscope.cn/models/huihui-ai/Qwen2.5-VL-3B-Instruct-abliterated/resolve/master/GGUF/ggml-model-Q4_K_M.gguf",
            sources = listOf(
                LocalModelSource("modelscope", "ModelScope", "https://modelscope.cn/models/huihui-ai/Qwen2.5-VL-3B-Instruct-abliterated/resolve/master/GGUF/ggml-model-Q4_K_M.gguf"),
                LocalModelSource("huggingface", "Hugging Face", "https://huggingface.co/mradermacher/Qwen2.5-VL-3B-Instruct-abliterated-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-abliterated.Q4_K_M.gguf"),
            ),
            sizeBytes = 1_929_902_464L,
            minRamGb = 8,
            recommendedRamGb = 12,
            supportsText = true,
            supportsVision = true,
            supportsChatRuntime = true,
            runtimeNote = "llama_vl",
            fileNameMmproj = "mmproj-ggml-model-f16.gguf",
            urlMmproj = "https://modelscope.cn/models/huihui-ai/Qwen2.5-VL-3B-Instruct-abliterated/resolve/master/GGUF/mmproj-ggml-model-f16.gguf",
            sourcesMmproj = listOf(
                LocalModelSource("modelscope", "ModelScope", "https://modelscope.cn/models/huihui-ai/Qwen2.5-VL-3B-Instruct-abliterated/resolve/master/GGUF/mmproj-ggml-model-f16.gguf"),
            ),
            sizeMmprojBytes = 1_338_428_128L,
        )
    )

    private val _models = MutableStateFlow(scan())
    val models: StateFlow<List<LocalModelInfo>> = _models.asStateFlow()

    fun modelPath(id: String): String? {
        val normalized = id.removePrefix("local:")
        return models.value.firstOrNull { it.id == normalized && it.installed && it.supportsChatRuntime }?.path
    }

    fun runnableModelIdFor(id: String): String? {
        val normalized = id.removePrefix("local:")
        val selected = modelInfo(normalized) ?: return null
        if (selected.supportsChatRuntime) return selected.id
        if (selected.isVisionResource) {
            return models.value.firstOrNull { it.family == selected.family && it.supportsChatRuntime }?.id
        }
        return null
    }

    fun mmprojPath(id: String): String? {
        val normalized = id.removePrefix("local:")
        val model = models.value.firstOrNull { it.id == normalized && it.installed } ?: return null
        if (model.fileNameMmproj.isBlank()) return null
        return File(File(rootDir, model.id), model.fileNameMmproj).takeIf { it.exists() }?.absolutePath
    }

    fun visionModelPathFor(id: String): String? {
        val selected = modelInfo(id.removePrefix("local:")) ?: return null
        if (!selected.supportsVision) return null
        if (selected.runtimeNote == "llama_vl") return mmprojPath(selected.id)
        if (selected.isVisionResource) {
            return selected.path.takeIf { selected.installed && it.isNotBlank() }
        }
        val pairedVisionResource = models.value.firstOrNull {
            it.family == selected.family && it.isVisionResource && it.installed
        }
        return pairedVisionResource?.path
    }

    fun visionResourceFor(id: String): LocalModelInfo? {
        val base = modelInfo(id.removePrefix("local:")) ?: return null
        if (base.isVisionResource) return base
        return models.value.firstOrNull { it.family == base.family && it.isVisionResource }
    }

    fun modelInfo(id: String): LocalModelInfo? {
        val normalized = id.removePrefix("local:")
        return models.value.firstOrNull { it.id == normalized }
    }

    fun refresh() {
        _models.value = scan()
    }

    suspend fun download(id: String, token: String = "", sourceUrl: String = "") = withContext(Dispatchers.IO) {
        val model = builtins.firstOrNull { it.id == id } ?: return@withContext
        val dir = File(rootDir, model.id).also { it.mkdirs() }
        val totalBytes = model.totalSizeBytes
        update(model.id) { it.copy(downloading = true, error = "", downloadProgress = 0f) }
        val primary = File(dir, model.fileName)
        if ((!primary.exists() || primary.length() < minimumUsableBytes(model)) && hasBackup(model) && restoreFromBackup(model)) {
            refresh()
            return@withContext
        }
        runCatching {
            var baseDone = 0L
            downloadOne(
                model = model,
                dir = dir,
                fileName = model.fileName,
                url = sourceUrl.ifBlank { model.downloadSources.firstOrNull()?.url ?: model.url },
                expectedBytes = model.sizeBytes,
                token = token,
                baseDone = baseDone,
                totalBytes = totalBytes,
            )
            baseDone += model.sizeBytes
            if (model.fileNameMmproj.isNotBlank()) {
                downloadOne(
                    model = model,
                    dir = dir,
                    fileName = model.fileNameMmproj,
                    url = model.downloadSourcesMmproj.firstOrNull()?.url ?: model.urlMmproj,
                    expectedBytes = model.sizeMmprojBytes,
                    token = token,
                    baseDone = baseDone,
                    totalBytes = totalBytes,
                )
            }
            writeManifest(dir, File(dir, model.fileName))
            backupModel(model)
            refresh()
        }.onFailure { e ->
            update(model.id) { it.copy(downloading = false, error = e.message ?: "Download failed") }
        }
    }

    private suspend fun downloadOne(
        model: LocalModelInfo,
        dir: File,
        fileName: String,
        url: String,
        expectedBytes: Long,
        token: String,
        baseDone: Long,
        totalBytes: Long,
    ) {
        val target = File(dir, fileName)
        if (target.exists() && target.length() >= minimumUsableBytesFor(expectedBytes)) return
        val tmp = File(dir, "$fileName.download")
        val existing = tmp.takeIf { it.exists() }?.length() ?: 0L
        val reqBuilder = Request.Builder().url(url)
        if (existing > 0) reqBuilder.header("Range", "bytes=$existing-")
        if (token.isNotBlank() && url.contains("huggingface.co")) {
            reqBuilder.header("Authorization", "Bearer $token")
        }
        client.newCall(reqBuilder.build()).execute().use { response ->
            if (!response.isSuccessful && response.code != 206) {
                throw IllegalStateException("Download failed: HTTP ${response.code}")
            }
            val body = response.body ?: throw IllegalStateException("Empty response body")
            java.io.FileOutputStream(tmp, existing > 0 && response.code == 206).use { out ->
                val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                var downloaded = if (existing > 0 && response.code == 206) existing else 0L
                body.byteStream().use { input ->
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        out.write(buffer, 0, read)
                        downloaded += read
                        update(model.id) {
                            it.copy(downloadProgress = progressOf(baseDone + downloaded, totalBytes), downloading = true)
                        }
                    }
                }
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) throw IllegalStateException("Cannot move downloaded file into place")
    }

    suspend fun importModel(id: String, uri: Uri) = withContext(Dispatchers.IO) {
        val model = builtins.firstOrNull { it.id == id } ?: return@withContext
        val dir = File(rootDir, model.id).also { it.mkdirs() }
        val target = File(dir, model.fileName)
        update(model.id) { it.copy(downloading = true, error = "", downloadProgress = 0f) }
        runCatching {
            context.contentResolver.openInputStream(uri)?.use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            } ?: throw IllegalStateException("Cannot open selected model file")
            writeManifest(dir, target)
            refresh()
        }.onFailure { e ->
            update(model.id) { it.copy(downloading = false, error = e.message ?: "Import failed") }
        }
    }

    suspend fun delete(id: String) = withContext(Dispatchers.IO) {
        File(rootDir, id.removePrefix("local:")).deleteRecursively()
        refresh()
    }

    /** Where copies live so a reinstall (or another phone) does not download them again. */
    private val backupRoot: File
        get() = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "model")

    private fun backupFiles(model: LocalModelInfo): List<Pair<File, File>> {
        val appDir = File(rootDir, model.id)
        val out = File(backupRoot, model.id)
        return buildList {
            add(File(appDir, model.fileName) to File(out, model.fileName))
            if (model.fileNameMmproj.isNotBlank()) {
                add(File(appDir, model.fileNameMmproj) to File(out, model.fileNameMmproj))
            }
        }
    }

    fun hasBackup(model: LocalModelInfo): Boolean = runCatching {
        backupFiles(model).all { (_, copy) ->
            copy.exists() && copy.length() >= minimumUsableBytesFor(
                if (copy.name == model.fileName) model.sizeBytes else model.sizeMmprojBytes
            )
        }
    }.getOrDefault(false)

    private fun restoreFromBackup(model: LocalModelInfo): Boolean = runCatching {
        val appDir = File(rootDir, model.id).also { it.mkdirs() }
        backupFiles(model).forEach { (target, copy) ->
            val enough = when (target.name) {
                model.fileName -> minimumUsableBytes(model)
                else -> minimumUsableBytesFor(model.sizeMmprojBytes)
            }
            if (!target.exists() || target.length() < enough) {
                val tmp = File(appDir, target.name + ".restore")
                copy.inputStream().use { input -> tmp.outputStream().use { input.copyTo(it) } }
                if (target.exists()) target.delete()
                if (!tmp.renameTo(target)) throw IllegalStateException("Cannot restore " + target.name)
            }
        }
        true
    }.getOrDefault(false)

    private fun backupModel(model: LocalModelInfo) = runCatching {
        val outDir = File(backupRoot, model.id).also { it.mkdirs() }
        backupFiles(model).forEach { (source, copy) ->
            if (!source.exists() || source.length() < minimumUsableBytesFor(
                    if (source.name == model.fileName) model.sizeBytes else model.sizeMmprojBytes
                )
            ) {
                return@forEach
            }
            if (copy.exists() && copy.length() == source.length()) return@forEach
            val tmp = File(outDir, copy.name + ".tmp")
            source.inputStream().use { input -> tmp.outputStream().use { input.copyTo(it) } }
            if (copy.exists()) copy.delete()
            if (!tmp.renameTo(copy)) throw IllegalStateException("Cannot write backup " + copy.name)
        }
    }

    private fun scan(): List<LocalModelInfo> = builtins.map { model ->
        val dir = File(rootDir, model.id)
        val file = File(dir, model.fileName)
        val primaryOk = file.exists() && file.length() >= minimumUsableBytes(model)
        val mmproj = if (model.fileNameMmproj.isBlank()) null else File(dir, model.fileNameMmproj)
        val mmprojOk = mmproj == null || (mmproj.exists() && mmproj.length() >= minimumUsableBytesFor(model.sizeMmprojBytes))
        val installed = primaryOk && mmprojOk
        val done = file.length() + (mmproj?.length() ?: 0L)
        model.copy(
            installed = installed,
            path = file.takeIf { it.exists() }?.absolutePath.orEmpty(),
            downloadProgress = progressOf(done, model.totalSizeBytes),
            downloading = false,
            error = if (!installed && (file.exists() || (mmproj?.exists() == true))) "Downloaded files are incomplete or invalid." else "",
            backedUp = hasBackup(model),
        )
    }

    private fun minimumUsableBytesFor(expectedBytes: Long): Long =
        maxOf(1_000_000L, (expectedBytes * 0.75).toLong())

    private fun minimumUsableBytes(model: LocalModelInfo): Long =
        maxOf(10_000_000L, (model.sizeBytes * 0.75).toLong())

    private fun update(id: String, transform: (LocalModelInfo) -> LocalModelInfo) {
        _models.value = _models.value.map { if (it.id == id) transform(it) else it }
    }

    private fun writeManifest(dir: File, file: File) {
        val sha = runCatching { sha256(file).take(16) }.getOrDefault("")
        File(dir, "manifest.json").writeText(
            """{"fileName":"${file.name}","sizeBytes":${file.length()},"sha256Prefix":"$sha"}"""
        )
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun progressOf(done: Long, total: Long): Float =
        if (total <= 0L) 0f else (done.toFloat() / total.toFloat()).coerceIn(0f, 1f)

    private fun gemmaSources(hfUrl: String, modelscopeUrl: String): List<LocalModelSource> = listOf(
        LocalModelSource("huggingface", "Hugging Face", hfUrl),
        LocalModelSource("modelscope", "ModelScope", modelscopeUrl),
    )
}
