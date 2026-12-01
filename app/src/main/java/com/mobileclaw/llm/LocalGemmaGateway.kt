package com.mobileclaw.llm

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import android.util.Log
import com.google.gson.Gson
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import kotlinx.coroutines.withContext
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.mobileclaw.agent.TaskClassifier
import com.mobileclaw.agent.TaskType
import com.mobileclaw.config.normalizedResponseLanguage
import com.mobileclaw.config.responseLanguageShortInstruction
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

@OptIn(ExperimentalApi::class)
class LocalGemmaGateway(
    private val context: Context,
    private val manager: LocalModelManager,
    private val modelIdProvider: () -> String,
) : LlmGateway {
    private val gson = Gson()

    override suspend fun chat(request: ChatRequest): ChatResponse = withContext(Dispatchers.IO) {
        val startedAt = System.currentTimeMillis()
        val requestedModelId = request.callOptions.localModelId
            ?.takeIf { it.isNotBlank() }
            ?.removePrefix("local:")
            ?: modelIdProvider().removePrefix("local:")
        val modelId = if (request.imageBase64Present()) {
            requestedModelId
        } else {
            manager.runnableModelIdFor(requestedModelId) ?: requestedModelId
        }
        val model = manager.modelInfo(modelId)
            ?: throw IllegalStateException("Local model is not registered: $modelId")
        if (!request.imageBase64Present() && !model.supportsChatRuntime) {
            throw IllegalStateException("Selected local resource is not a chat model: ${model.name}")
        }
        if (request.imageBase64Present() && !model.supportsVision) {
            throw IllegalStateException("Selected local model does not support vision input: ${model.name}")
        }
        if (model.runtimeNote == "llama_vl") {
            return@withContext chatWithLlama(request, model, startedAt)
        }
        val visionPath = if (request.imageBase64Present()) manager.visionModelPathFor(modelId) else null
        if (request.imageBase64Present() && visionPath == null) {
            val resource = manager.visionResourceFor(modelId)
            val target = resource?.name ?: "${model.family} Web Task"
            val language = request.preferredLocalLanguage()
            throw IllegalStateException(
                if (language == "en") {
                    "Local image understanding requires the vision resource pack first: $target. Download or import the matching .task file in Settings > Local Models."
                } else {
                    "本地图片理解需要先安装视觉资源包：$target。请在设置 > 本地模型中下载或导入对应的 .task 文件。"
                }
            )
        }
        val rawContent = if (request.imageBase64Present()) {
            val prompt = if (request.tools.isEmpty()) request.toLocalVisionPrompt()
            else request.toLocalVisionToolPrompt()
            val contents = request.toLocalVisionContents(prompt)
            val imageCount = contents.contents.count { it is Content.ImageBytes }.coerceAtLeast(1)
            val engine = LocalGemmaRuntime.engine(context, visionPath ?: error("Vision resource is missing"), maxNumImages = imageCount)
            Log.i("LocalGemma", "vision request model=$modelId promptChars=${prompt.length} images=$imageCount tools=${request.tools.size}")
            engine.createConversation().use { conversation ->
                val message = conversation.sendMessage(contents)
                conversation.renderMessageIntoString(message)
            }
        } else {
            val prompt = request.toLocalPrompt(includeInlineImageNotes = true)
            val path = manager.modelPath(modelId)
                ?: throw IllegalStateException("Local model is not installed: $modelId")
            val engine = LocalGemmaRuntime.engine(context, path)
            val output = LocalRenderedTextAccumulator()
            val streamCleaner = if (request.tools.isEmpty() && request.stream && request.onToken != null) {
                LocalStreamingTextCleaner()
            } else {
                null
            }
            Log.i("LocalGemma", "text request model=$modelId promptChars=${prompt.length} messages=${request.messages.size} tools=${request.tools.size} stream=${streamCleaner != null}")
            engine.createConversation().use { conversation ->
                conversation.sendMessageAsync(prompt).collect { piece ->
                    val text = piece.rawTextContent().takeIf { it.isNotEmpty() } ?: run {
                        runCatching { conversation.renderMessageIntoString(piece) }
                            .getOrElse { piece.toString() }
                            .decodeLocalTokenizerSpacing()
                    }
                    val delta = output.appendRenderedSnapshotOrDelta(text)
                    streamCleaner?.append(delta)
                        ?.takeIf { it.isNotBlank() }
                        ?.let { request.onToken?.invoke(it) }
                }
            }
            streamCleaner?.finalText() ?: output.text()
        }
        val content = rawContent.cleanLocalGeneratedText()
        Log.i("LocalGemma", "request done model=$modelId rawChars=${rawContent.length} cleanChars=${content.length} cost=${System.currentTimeMillis() - startedAt}ms")
        content.toLocalToolResponse(request.tools)
            ?: content.toLocalToolParseFallback(request.tools, request.preferredLocalLanguage())
            ?: ChatResponse(content = content.ifBlank { null })
    }

    /**
     * “搜新闻 + 发通知”改成确定性流程：先 web_search，拿到结果后直接 send_notification，
     * 不再让小模型反复选择工具。只对同时包含新闻/资讯和通知的目标生效。
     */
    private suspend fun deterministicResearch(
        request: ChatRequest,
        modelPath: String,
        mmprojPath: String,
    ): ChatResponse? {
        val goal = request.messages.firstOrNull { it.role == "user" && !it.content.isNullOrBlank() }
            ?.content ?: return null
        if (!looksLikeResearch(goal)) return null
        val wantsNotify = goal.contains("通知") || goal.contains("提醒")

        val toolObservation = request.messages.lastOrNull { message ->
            message.role == "tool" && (message.content?.length ?: 0) > 60
        }?.content

        if (!toolObservation.isNullOrBlank()) {
            val digest = summarizeResearch(goal, toolObservation, modelPath, mmprojPath)
                .ifBlank { cleanNewsBody(toolObservation) }
                .replace(Regex("\\n{2,}"), "\n")
                .trim()
            if (digest.length < 20) return null
            if (wantsNotify) {
                val topic = researchTopic(goal)
                val posted = NewsNotificationDedup.shouldPost(goal)
                if (posted) postSystemNotification(topic + "汇总", digest)
                return if (posted) ChatResponse(content = digest) else ChatResponse(content = null)
            }
            return ChatResponse(content = digest)
        }

        val search = request.tools.firstOrNull { it.name == "web_search" } ?: return null
        return ChatResponse(
            content = "正在查找资料",
            toolCall = ToolCall(
                id = "local-research-search",
                skillId = search.name,
                params = mapOf("query" to researchQuery(goal), "max_results" to 8, "engine" to "auto"),
            ),
        )
    }

    private suspend fun summarizeResearch(
        goal: String,
        raw: String,
        modelPath: String,
        mmprojPath: String,
    ): String = runCatching {
        val instruction = buildString {
            appendLine("你是研究助理。用户目标：$goal")
            appendLine("下面是网页搜索结果。")
            appendLine("请完成：")
            appendLine("1. 只保留与用户目标直接相关、真实可靠的内容；")
            appendLine("2. 删除广告、登录提示、Cookie、站点介绍、导航、评论、无关链接；")
            appendLine("3. 合并重复内容，保留最新、最具体的事实；")
            appendLine("4. 直接给出整理后的结果，3-5 条，每行以“• ”开头，每条不超过 60 字，不要编造；")
            appendLine("5. 如果没有任何可靠内容，只输出“未找到相关新闻”。")
            appendLine()
            appendLine("搜索结果：")
            appendLine(raw.take(4000))
        }
        val prompt = buildChatMlPrompt(instruction, 0)
        val output = LocalLlamaRuntime.generate(
            modelPath = modelPath,
            mmprojPath = mmprojPath,
            prompt = prompt,
            images = emptyList(),
            maxTokens = 320,
            temperature = 0.3f,
            topP = 0.9f,
            topK = 40,
        )
        output.cleanLocalGeneratedText().lines()
            .map { it.trim() }
            .filter { it.startsWith("•") || it.startsWith("-") || it.startsWith("*") }
            .take(6)
            .joinToString("\n")
    }.getOrDefault("")

    /**
     * 打开/启动某个 App 这类明确指令不必绕模型：直接解析已安装应用并调用 navigate 工具，
     * 避免小模型工具调用不稳导致任务卡住。仅在没有历史工具结果时触发。
     */

    private suspend fun continueCreative(
        tail: String,
        modelPath: String,
        mmprojPath: String,
    ): String = runCatching {
        val instruction = "你是小说作者。下面是你正在写的故事的最后部分。请直接接着写，不要重复已有内容，用完整句子写完结尾，只输出续写的正文。\n\n故事最后部分：\n" + tail + "\n\n请继续："
        val prompt = buildChatMlPrompt(instruction, 0)
        LocalLlamaRuntime.generate(
            modelPath = modelPath,
            mmprojPath = mmprojPath,
            prompt = prompt,
            images = emptyList(),
            maxTokens = 512,
            temperature = 0.7f,
            topP = 0.9f,
            topK = 40,
        ).cleanLocalGeneratedText()
    }.getOrDefault("")

    private fun cleanNewsBody(raw: String): String {
        val bad = listOf(
            "未登录", "登录后", "请登录", "广告", "个性化", "duckduckgo", "www.", "http",
            "cookie", "隐私", "当前您处于", "查看更多", "阅读全文",
        )
        val lines = raw
            .replace(Regex("(?s)<[^>]+>"), "\n")
            .replace("。", "\n")
            .split('\n')
            .map { it.replace(Regex("\\s+"), " ").trim() }
            .filter { it.length in 8..180 }
            .filterNot { line -> bad.any { line.contains(it, ignoreCase = true) } }
            .distinct()
        return lines.take(8).joinToString("\n").ifBlank { raw.take(400) }
    }

    private fun postSystemNotification(title: String, body: String): Boolean = runCatching {
        val nm = context.getSystemService(android.app.NotificationManager::class.java)
        if (!nm.areNotificationsEnabled()) return false
        val channelId = "mobileclaw_news_v2"
        val sound = android.media.RingtoneManager.getDefaultUri(android.media.RingtoneManager.TYPE_NOTIFICATION)
        val attrs = android.media.AudioAttributes.Builder()
            .setUsage(android.media.AudioAttributes.USAGE_NOTIFICATION)
            .setContentType(android.media.AudioAttributes.CONTENT_TYPE_SONIFICATION)
            .build()
        val channel = android.app.NotificationChannel(channelId, "MobileClaw 新闻通知", android.app.NotificationManager.IMPORTANCE_HIGH).apply {
            description = "新闻汇总与任务完成通知"
            enableVibration(true)
            vibrationPattern = longArrayOf(0, 300, 150, 300)
            setSound(sound, attrs)
        }
        nm.createNotificationChannel(channel)
        val intent = android.content.Intent(context, com.mobileclaw.ui.MainActivity::class.java).apply {
            action = android.content.Intent.ACTION_MAIN
            addCategory(android.content.Intent.CATEGORY_LAUNCHER)
            flags = android.content.Intent.FLAG_ACTIVITY_NEW_TASK or android.content.Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val pi = android.app.PendingIntent.getActivity(
            context, 10086, intent,
            android.app.PendingIntent.FLAG_UPDATE_CURRENT or android.app.PendingIntent.FLAG_IMMUTABLE,
        )
        val n = androidx.core.app.NotificationCompat.Builder(context, channelId)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle(title.take(60))
            .setContentText(body.take(200))
            .setStyle(androidx.core.app.NotificationCompat.BigTextStyle().bigText(body.take(1200)))
            .setDefaults(androidx.core.app.NotificationCompat.DEFAULT_ALL)
            .setVibrate(longArrayOf(0, 300, 150, 300))
            .setAutoCancel(true)
            .setContentIntent(pi)
            .build()
        nm.notify(NEWS_NOTIFICATION_ID, n)
        true
    }.getOrDefault(false)

    private fun quickLaunchToolCall(request: ChatRequest): ChatResponse? {
        if (request.messages.any { it.role == "tool" || it.toolCalls != null }) return null
        val userText = request.messages.lastOrNull { it.role == "user" && !it.content.isNullOrBlank() }
            ?.content?.trim() ?: return null
        val match = Regex("""(?:帮我|请|麻烦)?\s*(打开|启动|open|launch)\s*(.+)""", RegexOption.IGNORE_CASE)
            .find(userText) ?: return null
        val target = match.groupValues[2]
            .trim()
            .trim('“', '”', '"', '。', '！', '!', '.', ' ')
            .substringBefore('，')
            .substringBefore(',')
            .trim()
        if (target.isBlank() || target.length > 30) return null
        val navigate = request.tools.firstOrNull { it.name == "navigate" || it.name.contains("navigate", ignoreCase = true) }
            ?: return null
        if (navigate.parameters.properties["package_name"] == null) return null
        val pm = context.packageManager
        val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val apps = runCatching { pm.queryIntentActivities(launcher, 0) }.getOrDefault(emptyList())
        val candidates = apps.mapNotNull { info ->
            val label = runCatching { info.loadLabel(pm).toString() }.getOrDefault("")
            val pkg = info.activityInfo.packageName
            if (pkg == context.packageName) null else Triple(label, pkg, info)
        }
        val hit = candidates.firstOrNull { it.first.equals(target, ignoreCase = true) }
            ?: candidates.firstOrNull { it.first.contains(target, ignoreCase = true) }
            ?: candidates.firstOrNull { it.second.contains(target, ignoreCase = true) }
            ?: return null
        return ChatResponse(
            content = "正在打开 ${hit.first}（${hit.second}）。",
            toolCall = ToolCall(
                id = "local-quick-launch",
                skillId = navigate.name,
                params = mapOf("action" to "launch", "package_name" to hit.second, "foreground" to true),
            ),
        )
    }

    /**
     * Qwen2.5-VL via llama.cpp + mtmd: text and image input, streaming as tokens arrive.
     */
    private suspend fun chatWithLlama(
        request: ChatRequest,
        model: LocalModelInfo,
        startedAt: Long,
    ): ChatResponse {
        if (!LlamaBridge.available) {
            throw IllegalStateException("llama.cpp 原生库不可用（当前 APK 只支持 arm64-v8a）")
        }
        val modelPath = manager.modelPath(model.id)
            ?: throw IllegalStateException("本地 Qwen VL 模型未安装完整（缺少模型文件）：${model.name}")
        val mmprojPath = manager.mmprojPath(model.id)
            ?: throw IllegalStateException("本地 Qwen VL 视觉投影文件缺失：${model.name}")
        val images = request.collectLlamaImages()
        // 只有在任务确实需要动手（打开 App、点击、文件、代码、搜索等）时才把工具交给模型；
        // 写故事/聊天这类 GENERAL 任务不带工具，避免 Qwen 乱造工具指令。
        val userText = request.messages.filter { it.role == "user" }.joinToString("\n") { it.content.orEmpty() }
        val taskType = runCatching {
            TaskClassifier.classify(userText, request.imageBase64Present(), hasFile = false)
        }.getOrDefault(TaskType.GENERAL)
        val currentGoalForResearch = request.messages.firstOrNull { it.role == "user" && !it.content.isNullOrBlank() }?.content.orEmpty()
        val needsTools = taskType != TaskType.CHAT && taskType != TaskType.GENERAL || looksLikeResearch(currentGoalForResearch)
        // 只按“本轮用户目标”判断，不扫描历史会话；没明确要通知就不把通知工具给模型。
        val currentGoal = request.messages.firstOrNull { it.role == "user" && !it.content.isNullOrBlank() }
            ?.content.orEmpty()
        val notifyAsked = currentGoal.contains("通知") || currentGoal.contains("提醒")
        val modelTools = request.tools.filterNot { tool ->
            tool.name == "send_notification" && !notifyAsked
        }
        val effective = if (needsTools) request.copy(tools = modelTools) else request.copy(tools = emptyList())
        val creative = !needsTools && looksCreative(currentGoal)
        if (creative && !CreativeDedup.shouldGenerate(currentGoal)) {
            return ChatResponse(content = null)
        }
        if (needsTools) {
            deterministicResearch(effective, modelPath, mmprojPath)?.let { response ->
                Log.i("LocalGemma", "news-flow step=" + (response.toolCall?.skillId ?: "done"))
                return response
            }
            quickLaunchToolCall(effective)?.let { response ->
                Log.i("LocalGemma", "quick-launch pkg=" + (response.toolCall?.params?.get("package_name") ?: ""))
                return response
            }
        }
        val instruction = when {
            effective.imageBase64Present() && effective.tools.isEmpty() -> effective.toLocalVisionPrompt()
            effective.imageBase64Present() -> effective.toLocalVisionToolPrompt()
            effective.tools.isEmpty() -> effective.toLocalPrompt(includeInlineImageNotes = true)
            else -> effective.toLocalToolPrompt(includeInlineImageNotes = true)
        }
        val finalInstruction = if (creative) {
            instruction + "\n\n请直接写出完整作品，结尾必须落在完整句子上，篇幅控制在 800 字以内。"
        } else instruction
        val prompt = buildChatMlPrompt(finalInstruction, images.size)
        val debugFile = java.io.File(context.filesDir, "qwen_chat.log")
        val started = System.currentTimeMillis()
        fun debug(line: String) {
            runCatching { debugFile.appendText("[${java.text.SimpleDateFormat("HH:mm:ss", java.util.Locale.US).format(java.util.Date())}] $line\n") }
        }
        debug("start model=${model.id} promptChars=${prompt.length} images=${images.size} tools=${effective.tools.size} task=$taskType names=${effective.tools.take(10).joinToString(",") { it.name }}")
        Log.i("LocalGemma", "llama vl request model=${model.id} promptChars=${prompt.length} images=${images.size} tools=${effective.tools.size} task=$taskType")
        var previewFirstToken = true
        val rawContent = LocalLlamaRuntime.generate(
            modelPath = modelPath,
            mmprojPath = mmprojPath,
            prompt = prompt,
            images = images,
            maxTokens = when {
                needsTools -> 1024
                creative -> 1024
                else -> 256
            },
            temperature = 0.6f,
            topP = 0.9f,
            topK = 40,
            onToken = { delta ->
                if (previewFirstToken) {
                    previewFirstToken = false
                    debug("first token +${System.currentTimeMillis() - started}ms")
                }
                if (request.stream) request.onToken?.invoke(delta)
            },
        )
        var finalRaw = rawContent
        if (creative && finalRaw.isNotBlank() && !finalRaw.endsComplete()) {
            var guard = 0
            while (guard < 2 && !finalRaw.endsComplete()) {
                guard++
                val tail = finalRaw.takeLast(700)
                val cont = continueCreative(tail, modelPath, mmprojPath)
                if (cont.isBlank()) break
                val cleaned = stripOverlap(finalRaw, cont)
                if (cleaned.isBlank()) break
                finalRaw = finalRaw.trimEnd() + cleaned
            }
        }
        if (creative && finalRaw.isNotBlank()) CreativeDedup.mark(currentGoal)
        debug("done chars=${rawContent.length} finalChars=${finalRaw.length} cost=${System.currentTimeMillis() - started}ms")
        if (effective.tools.isNotEmpty()) debug("raw=" + finalRaw.take(300).replace("\n", " "))
        val content = finalRaw.cleanLocalGeneratedText()
        debug("clean chars=${content.length}")
        // 1) 严格格式（Gemma 原有的 JSON 解析）
        content.toLocalToolResponse(effective.tools)?.withValidToolCall(effective.tools)?.let { response ->
            if (response.toolCall != null) {
                debug("tool-strict name=${response.toolCall.skillId}")
                return response
            }
        }
        // 2) Qwen 常见格式：<tool_call>{...}</tool_call> 或裸 {"name":...,"arguments":...}
        if (effective.tools.isNotEmpty()) {
            content.toQwenToolResponse(effective.tools)?.withValidToolCall(effective.tools)?.let { response ->
                debug("tool-qwen name=${response.toolCall?.skillId}")
                return response
            }
        }
        Log.i("LocalGemma", "llama vl done model=${model.id} rawChars=${finalRaw.length} cleanChars=${content.length} cost=${System.currentTimeMillis() - startedAt}ms")
        // 3) 看起来是工具指令但解析失败：不要把一大段原始 JSON 当回答显示，给一句可继续的提示。
        if (content.looksLikeLocalToolDirective()) {
            debug("tool-parse-failed")
            return ChatResponse(
                content = "这次生成的工具参数不完整，已跳过。请再说一次，或把任务拆成一步。",
                finishReason = "tool_parse_failed",
            )
        }
        return ChatResponse(content = content.ifBlank { null })
    }

    override suspend fun embed(text: String): FloatArray {
        throw UnsupportedOperationException("Local model embeddings are not available.")
    }

}

private fun com.google.ai.edge.litertlm.Message.rawTextContent(): String =
    buildString {
        contents.contents
            .filterIsInstance<Content.Text>()
            .forEach { appendLocalStreamPiece(it.text) }
    }

private class LocalRenderedTextAccumulator {
    private val rendered = StringBuilder()
    private val visible = StringBuilder()

    fun appendRenderedSnapshotOrDelta(text: String): String {
        if (text.isEmpty()) return ""
        val normalized = text.decodeLocalTokenizerSpacing()
        val delta = rendered.appendRenderedSnapshotOrDelta(normalized)
        if (delta.isEmpty()) return ""
        val before = visible.length
        visible.appendLocalStreamPiece(delta)
        return visible.substring(before)
    }

    fun text(): String = visible.toString()

    private fun StringBuilder.appendRenderedSnapshotOrDelta(text: String): String {
        if (text.isEmpty()) return ""
        val current = toString()
        if (text == current) return ""
        if (text.startsWith(current)) {
            val delta = text.substring(current.length)
            clear()
            append(text)
            return delta
        }
        val overlap = longestSuffixPrefixOverlap(current, text)
        if (overlap > 0) {
            val delta = text.substring(overlap)
            append(delta)
            return delta
        }
        append(text)
        return text
    }

    private fun longestSuffixPrefixOverlap(left: String, right: String): Int {
        val max = minOf(left.length, right.length)
        for (size in max downTo 1) {
            if (left.regionMatches(left.length - size, right, 0, size)) return size
        }
        return 0
    }
}

private fun ChatRequest.toLocalVisionPrompt(): String {
    val language = preferredLocalLanguage()
    val lastTextUser = messages.lastOrNull { it.role == "user" && !it.content.isNullOrBlank() }
    val question = lastTextUser?.content?.takeIf { it.isNotBlank() }?.middleEllipsize(600)
        ?: if (language == "en") "Understand this image and answer concisely based on what the user may want to know." else "请理解这张图片，并用简体中文简洁回答用户可能想知道的内容。"
    return if (language == "en") """
You are MobileClaw's local vision model. Answer only from the provided image and question.
Do not output template markers such as <turn>, <|turn|>, model, or user.
If the image is unclear, say that you cannot confirm it; do not invent details.
${responseLanguageShortInstruction(language)}

User question:
$question

Answer:
    """.trimIndent() else """
你是 MobileClaw 的本地视觉模型。请只根据用户提供的图片和问题回答。
不要输出 <turn>、<|turn|>、model、user 等模板标记。
如果图片内容不清楚，请说明无法确认，不要编造。
${responseLanguageShortInstruction(language)}

用户问题:
$question

回答:
    """.trimIndent()
}

private fun ChatRequest.toLocalVisionToolPrompt(): String {
    val language = preferredLocalLanguage()
    val lastTextUser = messages.lastOrNull { it.role == "user" && !it.content.isNullOrBlank() }
    val question = lastTextUser?.content?.takeIf { it.isNotBlank() }?.middleEllipsize(700)
        ?: "Analyze the latest screenshot/image and choose the next action."
    val recentText = messages
        .filter { it.role != "system" && it.toolCalls == null }
        .takeLast(8)
        .mapNotNull { msg ->
            val content = msg.content?.takeIf { it.isNotBlank() }?.middleEllipsize(420) ?: return@mapNotNull null
            val role = if (msg.toolCallId != null) "tool(${msg.toolCallId})" else msg.role
            "$role: $content"
        }
        .joinToString("\n")
    return buildString {
        appendLine("You are MobileClaw's local VLM phone-control model.")
        appendLine("Use the provided image/screenshot plus recent context to decide the next concrete action.")
        appendLine(responseLanguageShortInstruction(language))
        appendLine("Operate in an observe -> act -> verify loop.")
        appendLine("If the latest image shows a phone UI and the goal requires interaction, choose one concrete tool action such as tap, scroll, input_text, long_click, navigate, or phone_status.")
        appendLine("Coordinates from screenshots are image pixels. Use visible target centers from the image for x/y; the app tools map them to device coordinates.")
        appendLine("Do not call see_screen/screenshot twice in a row unless the previous observation failed or an action changed the UI.")
        appendLine("If a tool is needed, return ONLY strict JSON in this exact shape:")
        appendLine("""{"tool_call":{"name":"tool_name","arguments":{}},"content":"short reason"}""")
        appendLine("name 必须严格是上面列出的工具名之一；不要把工具名放进 id。")
        appendLine("搜索/新闻一律用 web_search(query=...)，不要用 web_browse 自己拼 API 地址；web_browse 只在用户给出具体网址时用，并且必须带 url。工具参数要简短，不要输出超长 URL。同一工具失败或没有新参数时不要重复调用。")
        appendLine("If the goal is already complete, answer normally with a concise final summary and do not call tools.")
        appendLine("Do not output markdown fences, <turn>, model, user, or assistant markers.")
        appendLine()
        appendLine("Available tools:")
        tools.take(10).forEach { tool ->
            appendLine("- ${tool.name}: ${tool.description}")
            if (tool.parameters.properties.isNotEmpty()) {
                appendLine("  parameters: ${tool.parameters.properties.keys.take(10).joinToString(", ")}")
            }
        }
        if (tools.size > 10) appendLine("- ... ${tools.size - 10} more tools omitted")
        appendLine()
        if (recentText.isNotBlank()) {
            appendLine("Recent context:")
            appendLine(recentText)
            appendLine()
        }
        appendLine("Current user goal/question:")
        appendLine(question)
        appendLine()
        appendLine("Your next output:")
    }
}

class HybridLlmGateway(
    private val local: LocalGemmaGateway,
    private val cloud: OpenAiGateway,
    private val useLocal: () -> Boolean,
    private val canUseCloud: () -> Boolean,
    private val nativeOnly: () -> Boolean,
    private val localToolCallingEnabled: () -> Boolean,
    private val language: () -> String,
) : LlmGateway {
    override suspend fun chat(request: ChatRequest): ChatResponse {
        val localizedRequest = request.withResponseLanguage(language())
        if (localizedRequest.callOptions.hasLocalOverride) {
            return runCatching { local.chat(localizedRequest) }.getOrElse { e ->
                ChatResponse(content = if (normalizedResponseLanguage(language()) == "en") {
                    "The role-selected local model call failed: ${e.message}\nPlease confirm that the selected local model is installed and runnable."
                } else {
                    "角色指定的本地模型调用失败：${e.message}\n请确认该本地模型已经安装并可运行。"
                })
            }
        }
        if (localizedRequest.callOptions.hasCloudOverride) {
            return cloud.chat(localizedRequest)
        }
        if (nativeOnly()) {
            return runCatching { local.chat(localizedRequest) }.getOrElse { e ->
                ChatResponse(content = if (normalizedResponseLanguage(language()) == "en") {
                    "Only native mode is enabled, so cloud fallback is disabled.\nLocal model call failed: ${e.message}\nPlease confirm that a runnable local model is installed and selected. For image/VLM tasks, make sure the main .litertlm model is usable and its matching vision resource is installed."
                } else {
                    "当前处于 Only native 本地模式，已禁止云端回退。\n本地模型调用失败：${e.message}\n请确认已安装并选择可运行的本地模型；如果是图片/VLM，请优先确认主 .litertlm 模型完整可用。"
                })
            }
        }
        val canAttemptLocal = localizedRequest.tools.isEmpty() ||
            localizedRequest.imageBase64Present() ||
            localToolCallingEnabled()
        if (useLocal() && canAttemptLocal) {
            var localTokenEmitted = false
            val localRequest = localizedRequest.copy(
                onToken = localizedRequest.onToken?.let { downstream ->
                    { token: String ->
                        localTokenEmitted = true
                        downstream(token)
                    }
                }
            )
            return runCatching {
                val localResponse = local.chat(localRequest)
                if (
                    localizedRequest.tools.isNotEmpty() &&
                    !localizedRequest.imageBase64Present() &&
                    localToolCallingEnabled() &&
                    localResponse.toolCall == null &&
                    canUseCloud()
                ) {
                    cloud.chat(localizedRequest)
                } else {
                    localResponse
                }
            }.getOrElse { e ->
                if (canUseCloud() && !localTokenEmitted) {
                    cloud.chat(localizedRequest)
                } else {
                    ChatResponse(content = if (normalizedResponseLanguage(language()) == "en") {
                        "Local model call failed: ${e.message}\nPlease confirm the local model files are complete, or switch back to a cloud model."
                    } else {
                        "本地模型调用失败：${e.message}\n请确认本地模型文件完整，或切回云端模型。"
                    })
                }
            }
        }
        return cloud.chat(localizedRequest)
    }

    override suspend fun embed(text: String): FloatArray =
        if (nativeOnly()) FloatArray(384) else cloud.embed(text)
}

private object LocalGemmaRuntime {
    private const val TAG = "LocalGemma"
    private val mutex = Mutex()
    private var cachedPath: String = ""
    private var cachedMaxNumImages: Int? = null
    private var cachedBackendName: String = ""
    private var cachedEngine: Engine? = null

    suspend fun engine(context: Context, modelPath: String, maxNumImages: Int? = null): Engine = mutex.withLock {
        val candidates = preferredBackends()
        cachedEngine?.takeIf {
            cachedPath == modelPath &&
                cachedMaxNumImages == maxNumImages &&
                candidates.any { candidate -> candidate.name == cachedBackendName }
        } ?: run {
            cachedEngine?.close()

            var lastError: Throwable? = null
            for (backend in candidates) {
                val start = System.currentTimeMillis()
                val config = EngineConfig(
                    modelPath = modelPath,
                    backend = backend,
                    visionBackend = backend,
                    audioBackend = backend,
                    maxNumImages = maxNumImages,
                    cacheDir = context.cacheDir.absolutePath,
                )
                val engine = Engine(config)
                runCatching {
                    engine.initialize()
                    Log.i(TAG, "LiteRT-LM initialized backend=${backend.name}, maxNumImages=$maxNumImages, cost=${System.currentTimeMillis() - start}ms")
                    cachedPath = modelPath
                    cachedMaxNumImages = maxNumImages
                    cachedBackendName = backend.name
                    cachedEngine = engine
                    return@run engine
                }.onFailure { e ->
                    lastError = e
                    runCatching { engine.close() }
                    Log.w(TAG, "LiteRT-LM backend=${backend.name} unavailable, fallback next: ${e.message}")
                }
            }
            throw IllegalStateException("LiteRT-LM engine initialization failed: ${lastError?.message}", lastError)
        }
    }

    private fun preferredBackends(): List<Backend> {
        val cpuThreads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
        return listOf(
            Backend.GPU(),
            Backend.CPU(cpuThreads),
        )
    }
}

private fun ChatRequest.imageBase64Present(): Boolean = messages.any { !it.imageBase64.isNullOrBlank() }

private fun ChatRequest.toLocalPrompt(includeInlineImageNotes: Boolean = true): String =
    if (tools.isEmpty()) toLocalDirectChatPrompt(includeInlineImageNotes) else toLocalToolPrompt(includeInlineImageNotes)

private fun ChatRequest.toLocalDirectChatPrompt(includeInlineImageNotes: Boolean = true): String = buildString {
    val language = preferredLocalLanguage()
    if (language == "zh") {
        appendLine("你是 MobileClaw 的本地助手。")
        appendLine("请直接、自然、简洁地回答用户。")
        appendLine("不要输出 <turn>、<|turn|>、model、user、assistant 等模板标记。")
        appendLine("不要生成 JSON、HTML、代码块或 UI 组件，除非用户明确要求。")
    } else {
        appendLine("You are MobileClaw's local assistant.")
        appendLine("Answer directly, naturally, and concisely.")
        appendLine("Do not output template markers such as <turn>, <|turn|>, model, user, or assistant.")
        appendLine("Do not generate JSON, HTML, code blocks, or UI components unless explicitly requested.")
    }
    appendLine()
    messages
        .filter { it.role != "system" && it.toolCallId == null && it.toolCalls == null }
        .takeLast(6)
        .forEach { msg ->
            val content = msg.content?.takeIf { it.isNotBlank() }?.middleEllipsize(500).orEmpty()
            if (content.isBlank() && msg.imageBase64.isNullOrBlank()) return@forEach
            val withImageNote = if (includeInlineImageNotes && !msg.imageBase64.isNullOrBlank()) {
                "$content\n[Image attached]"
            } else content
            val role = if (msg.role == "assistant") {
                if (language == "zh") "助手" else "Assistant"
            } else {
                if (language == "zh") "用户" else "User"
            }
            appendLine("$role: $withImageNote")
        }
    append(if (language == "zh") "助手:" else "Assistant:")
}

private fun ChatRequest.toLocalToolPrompt(includeInlineImageNotes: Boolean = true): String = buildString {
    if (tools.isNotEmpty()) {
        appendLine("You are MobileClaw's local task model. Use tools only when necessary.")
        appendLine("If a tool is needed, return only strict JSON:")
        appendLine("""{"tool_call":{"name":"tool_name","arguments":{}},"content":"short reason"}""")
        appendLine("name 必须严格是上面列出的工具名之一；不要把工具名放进 id，也不要省略 name。")
        appendLine("If no tool is needed, answer normally. Available tools:")
        tools.take(8).forEach { tool ->
            appendLine("- ${tool.name}: ${tool.description}")
            if (tool.parameters.properties.isNotEmpty()) {
                appendLine("  parameters: ${tool.parameters.properties.keys.take(8).joinToString(", ")}")
            }
        }
        if (tools.size > 8) appendLine("- ... ${tools.size - 8} more tools omitted")
        appendLine()
    }
    val compactMessages = messages.compactForLocalModel()
    compactMessages.forEach { raw ->
        val msg: com.mobileclaw.llm.Message = raw
        if (msg.toolCallId != null || msg.toolCalls != null) return@forEach
        val maxChars = when (msg.role) {
            "system" -> 420
            "tool" -> 300
            else -> 520
        }
        val content = msg.content?.takeIf { it.isNotBlank() }?.middleEllipsize(maxChars).orEmpty()
        if (content.isBlank() && msg.imageBase64.isNullOrBlank()) return@forEach
        val withImageNote = if (includeInlineImageNotes && !msg.imageBase64.isNullOrBlank()) {
            "$content\n[Image attached]"
        } else content
        when (msg.role) {
            "system" -> appendLine("System: $withImageNote")
            "assistant" -> appendLine("Assistant: $withImageNote")
            "user" -> appendLine("User: $withImageNote")
            else -> appendLine("${msg.role}: $withImageNote")
        }
    }
    append("Assistant:")
}

private fun List<com.mobileclaw.llm.Message>.compactForLocalModel(): List<com.mobileclaw.llm.Message> {
    val system = firstOrNull { it.role == "system" }
    val nonSystem = filterNot { it.role == "system" }
    val recent = nonSystem.takeLast(6)
    return listOfNotNull(system) + recent
}

private fun ChatRequest.preferredLocalLanguage(): String {
    val systemText = messages.filter { it.role == "system" }.joinToString("\n") { it.content.orEmpty() }
    if (systemText.contains("app language is English", ignoreCase = true) ||
        systemText.contains("MUST write all user-visible assistant text in English", ignoreCase = true) ||
        systemText.contains("MUST respond in English", ignoreCase = true)
    ) return "en"
    if (systemText.contains("应用语言是中文") ||
        systemText.contains("简体中文") ||
        systemText.contains("Simplified Chinese", ignoreCase = true)
    ) return "zh"
    val recent = messages.takeLast(4).joinToString("\n") { it.content.orEmpty() }
    return if (recent.any { it in '\u4e00'..'\u9fff' }) "zh" else "en"
}

private fun ChatRequest.toLocalVisionContents(prompt: String): Contents {
    val parts = mutableListOf<Content>(Content.Text(prompt))
    messages.mapNotNull { it.imageBase64?.decodeDataUriBytesOrNull() }
        .takeLast(4)
        .forEach { bytes -> parts.add(Content.ImageBytes(bytes)) }
    return Contents.Companion.of(parts)
}

private fun String.decodeDataUriBytesOrNull(): ByteArray? = runCatching {
    val raw = substringAfter(',', this)
    Base64.decode(raw, Base64.DEFAULT)
}.getOrNull()

private fun String.middleEllipsize(maxChars: Int): String {
    if (length <= maxChars) return this
    val head = (maxChars * 0.65f).toInt().coerceAtLeast(1)
    val tail = (maxChars - head - 24).coerceAtLeast(1)
    return take(head) + "\n...[local context trimmed]...\n" + takeLast(tail)
}

internal fun String.toLocalToolResponse(tools: List<ToolDefinition>): ChatResponse? {
    if (tools.isEmpty()) return null
    val jsonText = extractJsonObject() ?: return null
    return runCatching {
        val root = JsonParser.parseString(jsonText).asJsonObject
        val call = root.localToolCallObject() ?: return null
        val name = call.localToolName()?.takeIf { raw -> tools.any { it.name == raw } } ?: return null
        val id = call["id"]?.asString?.takeIf { it.isNotBlank() } ?: "local-call"
        val argsJson = call.localToolArguments()
        @Suppress("UNCHECKED_CAST")
        val args = if (argsJson != null) Gson().fromJson(argsJson, Map::class.java) as Map<String, Any> else emptyMap()
        val content = root["content"]?.takeIf { !it.isJsonNull }?.asString
        ChatResponse(content = content, toolCall = ToolCall(id = id, skillId = name, params = args))
    }.getOrNull()
}

private fun String.toLocalToolParseFallback(tools: List<ToolDefinition>, language: String): ChatResponse? {
    if (tools.isEmpty() || !looksLikeLocalToolDirective()) return null
    val message = if (language == "en") {
        "The local model produced an internal tool instruction, but MobileClaw could not match it to an executable tool. Please try rephrasing the task."
    } else {
        "本地模型生成了内部工具指令，但 MobileClaw 没能匹配到可执行工具。请换个说法再试一次。"
    }
    return ChatResponse(content = message, finishReason = "tool_parse_failed")
}

private fun JsonObject.localToolCallObject(): JsonObject? {
    val toolCalls = get("tool_calls")?.takeIf { it.isJsonArray }?.asJsonArray
    val firstToolCall = toolCalls
        ?.firstOrNull()
        ?.takeIf { it.isJsonObject }
        ?.asJsonObject
    if (firstToolCall != null) return firstToolCall.localToolCallObject()

    val wrapped = get("tool_call")?.takeIf { it.isJsonObject }?.asJsonObject
    if (wrapped != null) return wrapped
    val function = get("function")?.takeIf { it.isJsonObject }?.asJsonObject
    if (function != null) return function
    if (localToolName() != null) return this
    val functionCall = get("function_call")?.takeIf { it.isJsonObject }?.asJsonObject
    if (functionCall != null) return functionCall
    return null
}

private fun JsonObject.localToolName(): String? =
    listOf("name", "tool", "tool_name", "function", "id")
        .firstNotNullOfOrNull { key ->
            get(key)
                ?.takeIf { !it.isJsonNull && it.isJsonPrimitive }
                ?.asString
                ?.trim()
                ?.takeIf { it.isNotBlank() }
        }

private fun JsonObject.localToolArguments(): JsonObject? =
    listOf("arguments", "args", "parameters", "params")
        .firstNotNullOfOrNull { key ->
            val value = get(key) ?: return@firstNotNullOfOrNull null
            when {
                value.isJsonObject -> value.asJsonObject
                value.isJsonPrimitive && value.asJsonPrimitive.isString -> runCatching {
                    JsonParser.parseString(value.asString).takeIf { it.isJsonObject }?.asJsonObject
                }.getOrNull()
                else -> null
            }
        }

private fun String.extractJsonObject(): String? {
    val fenceStart = indexOf("```")
    if (fenceStart >= 0) {
        val bodyStartLine = indexOf('\n', startIndex = fenceStart + 3)
        val bodyStart = if (bodyStartLine >= 0) bodyStartLine + 1 else fenceStart + 3
        val fenceEnd = indexOf("```", startIndex = bodyStart)
        if (fenceEnd > bodyStart) {
            val fenced = substring(bodyStart, fenceEnd).trim()
                .removePrefix("json")
                .trim()
            if (fenced.startsWith("{") && fenced.endsWith("}")) return fenced
        }
    }
    val start = indexOf('{')
    val end = lastIndexOf('}')
    return if (start >= 0 && end > start) substring(start, end + 1) else null
}

private fun String.looksLikeLocalToolDirective(): Boolean {
    val text = trim()
    if (!text.contains("{") || !text.contains("}")) return false
    return listOf(
        "\"tool_call\"",
        "\"tool_calls\"",
        "\"function_call\"",
        "\"arguments\"",
        "\"tool_name\"",
        "\"tool\"",
    ).any { text.contains(it, ignoreCase = true) }
}

/** Qwen 常见的工具调用格式，兼容 <tool_call>、tool_call/tool_calls、function 与裸 name/arguments。 */
private fun String.toQwenToolResponse(tools: List<ToolDefinition>): ChatResponse? {
    if (tools.isEmpty()) return null
    val looksLike = contains("<tool_call>") || looksLikeLocalToolDirective()
    if (!looksLike) return null
    val raw = substringAfter("<tool_call>", "").substringBefore("</tool_call>").trim()
        .ifBlank { extractJsonObject() ?: return null }
    val root = runCatching { JsonParser.parseString(raw).asJsonObject }.getOrNull() ?: return null
    val call = root.getAsJsonObject("tool_call")
        ?: root.getAsJsonObject("function")
        ?: root.getAsJsonArray("tool_calls")?.firstOrNull()?.takeIf { it.isJsonObject }?.asJsonObject
        ?: root
    val name = listOf("name", "tool", "tool_name")
        .firstNotNullOfOrNull { key ->
            call.get(key)?.takeIf { !it.isJsonNull && it.isJsonPrimitive }?.asString?.trim()?.takeIf { it.isNotBlank() }
        }
        // Qwen 经常把工具名写进 id 而漏掉 name
        ?: call.get("id")?.takeIf { !it.isJsonNull && it.isJsonPrimitive }?.asString?.trim()
            ?.takeIf { id -> id.isNotBlank() && tools.any { it.name.equals(id, true) } }
        ?: return null
    val argsElement = call.get("arguments") ?: call.get("args") ?: call.get("parameters") ?: call.get("params")
    val args: JsonObject = when {
        argsElement == null || argsElement.isJsonNull -> JsonObject()
        argsElement.isJsonObject -> argsElement.asJsonObject
        argsElement.isJsonPrimitive && argsElement.asJsonPrimitive.isString ->
            runCatching { JsonParser.parseString(argsElement.asString).asJsonObject }.getOrNull() ?: JsonObject()
        else -> JsonObject()
    }
    val normalized = name.lowercase().replace('-', '_').replace(' ', '_')
    val direct = tools.firstOrNull { it.name.equals(name, true) }
        ?: tools.firstOrNull { it.name.lowercase() == normalized }
    // 名字对不上时，按参数形态猜工具（打开 App / 点击坐标 / 输入文本），再交给原工具执行。
    val byShape = direct ?: tools.firstOrNull { tool ->
        val keys = tool.parameters.properties.keys
        (args.has("package_name") || args.has("package") || args.has("app")) && keys.contains("package_name") ||
            (args.has("x") && args.has("y")) && keys.contains("x") && keys.contains("y") ||
            (args.has("text")) && keys.contains("text")
    }
    val fuzzy = tools.map { tool ->
        val keys = tool.parameters.properties.keys
        tool to args.keySet().count { key -> keys.any { it.equals(key, ignoreCase = true) } }
    }.filter { it.second > 0 }.maxByOrNull { it.second }?.first
    val resolved = byShape ?: fuzzy ?: return null
    @Suppress("UNCHECKED_CAST")
    val params = (Gson().fromJson(args, Map::class.java) as? Map<String, Any>)?.toMutableMap() ?: mutableMapOf()
    if (resolved.name == "navigate") {
        params["action"] = params["action"] ?: "launch"
        params["package_name"] = params["package_name"] ?: params["package"] ?: params["app"] ?: ""
        params["foreground"] = params["foreground"] ?: true
        params.remove("package")
        params.remove("app")
    }
    val content = root.get("content")?.takeIf { !it.isJsonNull }?.asString
    return ChatResponse(content = content, toolCall = ToolCall("local-call", resolved.name, params))
}

/** Images attached to the request, as raw bytes (max 4, 8 MB each). */
private fun ChatRequest.collectLlamaImages(): List<ByteArray> {
    val out = ArrayList<ByteArray>()
    for (message in messages) {
        val raw = message.imageBase64?.takeIf { it.isNotBlank() } ?: continue
        val payload = raw.substringAfter(',', raw)
        val bytes = runCatching { Base64.decode(payload, Base64.DEFAULT) }.getOrNull() ?: continue
        if (bytes.size > 8 * 1024 * 1024) continue
        out.add(downscaleLlamaImage(bytes))
        if (out.size >= 4) break
    }
    return out
}

/** Keeps vision tokens (and memory) bounded: longest side 1280 px, JPEG. */
private fun downscaleLlamaImage(bytes: ByteArray, maxSide: Int = 768): ByteArray {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return bytes
    if (bounds.outWidth <= maxSide && bounds.outHeight <= maxSide) return bytes
    val scale = minOf(maxSide.toFloat() / bounds.outWidth, maxSide.toFloat() / bounds.outHeight)
    val sample = Integer.highestOneBit((1f / scale).toInt().coerceAtLeast(1))
    val options = BitmapFactory.Options().apply { inSampleSize = sample }
    val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options) ?: return bytes
    val out = java.io.ByteArrayOutputStream()
    bitmap.compress(Bitmap.CompressFormat.JPEG, 85, out)
    bitmap.recycle()
    return out.toByteArray()
}

/** Qwen2.5-VL ChatML prompt; one media marker per image, replaced by mtmd with vision tokens. */
private fun buildChatMlPrompt(instruction: String, imageCount: Int): String = buildString {
    append("<|im_start|>system\n")
    append("You are MobileClaw's local Qwen2.5-VL assistant. Follow the instructions in the user message. ")
    append("Answer in the requested language; use tools only when they are needed and follow the output format the instructions ask for.\n")
    append("<|im_end|>\n<|im_start|>user\n")
    repeat(imageCount) {
        append(LlamaBridge.MEDIA_MARKER).append('\n')
    }
    append(instruction.trim())
    append("\n<|im_end|>\n<|im_start|>assistant\n")
}

private fun newsQuery(goal: String): String {
    var q = goal.substringBefore("，").substringBefore(",").substringBefore("。")
    listOf("帮我", "请", "获取", "汇总", "下", "今日", "今天", "的", "然后", "并", "发送", "手机", "通知", "给我", "提醒", "新闻")
        .forEach { q = q.replace(it, "") }
    val base = q.trim().ifBlank { "腾讯科技" }
    val date = java.text.SimpleDateFormat("M月d日", java.util.Locale.CHINA).format(java.util.Date())
    return "$base 今日新闻 $date".take(60)
}

/** 调用要有必需参数才算有效，避免空参数工具（如 web_browse 没 url）反复失败。 */
private fun ChatResponse.withValidToolCall(tools: List<ToolDefinition>): ChatResponse? {
    val call = toolCall ?: return this
    val def = tools.firstOrNull { it.name == call.skillId } ?: return null
    val missing = def.parameters.required.filter { key ->
        val value = call.params[key]
        value == null || (value is String && value.isBlank())
    }
    return if (missing.isEmpty()) this else null
}

private const val NEWS_NOTIFICATION_ID = 10086

private object NewsNotificationDedup {
    @Volatile private var lastHash = 0
    @Volatile private var lastAt = 0L

    /** 同一份搜索结果只发一次通知；后续阶段不再重复提醒。 */
    fun shouldPost(goal: String): Boolean {
        val hash = goal.hashCode()
        val now = System.currentTimeMillis()
        if (hash == lastHash && now - lastAt < 3 * 60_000L) return false
        lastHash = hash
        lastAt = now
        return true
    }
}

private fun newsTopic(goal: String): String {
    var q = goal.substringBefore("，").substringBefore(",").substringBefore("。")
    listOf("帮我", "请", "获取", "汇总", "下", "今日", "今天", "的", "然后", "并", "发送", "手机", "通知", "给我", "提醒", "新闻", "资讯", "一下", "看看", "看")
        .forEach { q = q.replace(it, "") }
    return q.trim().ifBlank { "今日" }
}

private fun looksLikeResearch(goal: String): Boolean {
    val keys = listOf("新闻", "资讯", "热点", "报道", "搜索", "搜一下", "查一下", "查查", "最新", "汇总", "整理", "资料", "帮我看看", "帮我查")
    if (!keys.any { goal.contains(it) }) return false
    if (goal.length < 6) return false
    return true
}

private fun researchTopic(goal: String): String {
    var q = goal.substringBefore("，").substringBefore(",").substringBefore("。")
    listOf("帮我", "请", "查看", "看一下", "看看", "获取", "汇总", "整理", "一下", "下", "今日", "今天", "的", "然后", "并", "发送", "手机", "通知", "给我", "提醒", "新闻", "资讯", "热点", "报道", "搜索", "查一下", "最新")
        .forEach { q = q.replace(it, "") }
    return q.trim().ifBlank { "今日" }
}

private fun researchQuery(goal: String): String {
    val topic = researchTopic(goal)
    val date = java.text.SimpleDateFormat("M月d日", java.util.Locale.CHINA).format(java.util.Date())
    return if (goal.contains("新闻") || goal.contains("资讯") || goal.contains("热点")) {
        "$topic 今日新闻 $date"
    } else {
        (topic + " 最新信息").take(60)
    }
}

private fun looksCreative(goal: String): Boolean = listOf("写一篇", "写个", "写一段", "小说", "故事", "文章", "作文", "文案", "剧本", "续写", "短篇").any { goal.contains(it, true) }

private fun String.endsComplete(): Boolean {
    val c = trimEnd().lastOrNull() ?: return false
    return "。！？…”」』.!?\"'".contains(c)
}

private fun stripOverlap(existing: String, next: String): String {
    val tail = existing.takeLast(80)
    for (n in minOf(80, tail.length) downTo 8) {
        if (next.startsWith(tail.takeLast(n))) return next.drop(n)
    }
    return next
}

private object CreativeDedup {
    @Volatile private var lastGoal = 0
    @Volatile private var lastAt = 0L

    fun shouldGenerate(goal: String): Boolean {
        val now = System.currentTimeMillis()
        if (goal.hashCode() == lastGoal && now - lastAt < 5 * 60_000L) return false
        return true
    }

    fun mark(goal: String) {
        lastGoal = goal.hashCode()
        lastAt = System.currentTimeMillis()
    }
}
