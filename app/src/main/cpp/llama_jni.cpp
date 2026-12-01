// JNI bridge for llama.cpp + mtmd (Qwen2.5-VL GGUF + mmproj).
#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define TAG "LlamaVlJni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

struct Session {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;
    std::atomic<bool> cancel{false};
    std::mutex mu;
};

std::once_flag g_backend;

std::string to_std(JNIEnv * env, jstring value) {
    if (value == nullptr) return {};
    const char * chars = env->GetStringUTFChars(value, nullptr);
    std::string out(chars == nullptr ? "" : chars);
    if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
    return out;
}

jstring bytes_to_jstring(JNIEnv * env, const std::string & bytes) {
    jclass string_class = env->FindClass("java/lang/String");
    if (string_class == nullptr) return nullptr;
    jmethodID ctor = env->GetMethodID(string_class, "<init>", "([BLjava/lang/String;)V");
    if (ctor == nullptr) {
        env->DeleteLocalRef(string_class);
        return nullptr;
    }
    jbyteArray array = env->NewByteArray(static_cast<jsize>(bytes.size()));
    if (array != nullptr && !bytes.empty()) {
        env->SetByteArrayRegion(array, 0, static_cast<jsize>(bytes.size()),
                                reinterpret_cast<const jbyte *>(bytes.data()));
    }
    jstring charset = env->NewStringUTF("UTF-8");
    jobject result = env->NewObject(string_class, ctor, array, charset);
    if (array != nullptr) env->DeleteLocalRef(array);
    if (charset != nullptr) env->DeleteLocalRef(charset);
    env->DeleteLocalRef(string_class);
    return static_cast<jstring>(result);
}

struct Callback {
    JNIEnv * env = nullptr;
    jobject object = nullptr;
    jmethodID method = nullptr;
};

void notify(const Callback & callback, const std::string & text) {
    if (callback.object == nullptr || callback.method == nullptr) return;
    jstring value = bytes_to_jstring(callback.env, text);
    if (value == nullptr) return;
    callback.env->CallVoidMethod(callback.object, callback.method, value);
    callback.env->DeleteLocalRef(value);
    if (callback.env->ExceptionCheck()) callback.env->ExceptionClear();
}

void free_session(Session * session) {
    if (session == nullptr) return;
    if (session->mctx != nullptr) mtmd_free(session->mctx);
    if (session->ctx != nullptr) llama_free(session->ctx);
    if (session->model != nullptr) llama_model_free(session->model);
    session->mctx = nullptr;
    session->ctx = nullptr;
    session->model = nullptr;
    delete session;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_mobileclaw_llm_LlamaBridge_nativeLoad(
        JNIEnv * env, jobject, jstring modelPath, jstring mmprojPath, jint nCtx, jint threads) {
    std::call_once(g_backend, []() { llama_backend_init(); });

    const std::string model_path = to_std(env, modelPath);
    const std::string mmproj_path = to_std(env, mmprojPath);
    auto * session = new Session();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    session->model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (session->model == nullptr) {
        LOGE("load model failed: %s", model_path.c_str());
        delete session;
        return 0;
    }
    session->vocab = llama_model_get_vocab(session->model);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(nCtx);
    ctx_params.n_batch = 512;
    ctx_params.n_threads = threads;
    ctx_params.n_threads_batch = threads;
    session->ctx = llama_init_from_model(session->model, ctx_params);
    if (session->ctx == nullptr) {
        LOGE("create context failed");
        free_session(session);
        return 0;
    }

    mtmd_context_params mtmd_params = mtmd_context_params_default();
    mtmd_params.use_gpu = false;
    mtmd_params.n_threads = threads;
    mtmd_params.print_timings = false;
    mtmd_params.media_marker = mtmd_default_marker();
    mtmd_params.image_max_tokens = 1280;
    session->mctx = mtmd_init_from_file(mmproj_path.c_str(), session->model, mtmd_params);
    if (session->mctx == nullptr) {
        LOGE("load mmproj failed: %s", mmproj_path.c_str());
        free_session(session);
        return 0;
    }
    if (!mtmd_support_vision(session->mctx)) {
        LOGE("mmproj does not support vision");
        free_session(session);
        return 0;
    }
    LOGI("loaded model=%s mmproj=%s ctx=%u marker=%s", model_path.c_str(), mmproj_path.c_str(),
         llama_n_ctx(session->ctx), mtmd_default_marker());
    return reinterpret_cast<jlong>(session);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_mobileclaw_llm_LlamaBridge_nativeGenerate(
        JNIEnv * env, jobject, jlong handle, jstring prompt, jobjectArray images, jint maxTokens,
        jfloat temperature, jfloat topP, jint topK, jint seed, jobject listener) {
    auto * session = reinterpret_cast<Session *>(handle);
    if (session == nullptr || session->ctx == nullptr || session->mctx == nullptr) {
        return bytes_to_jstring(env, "");
    }
    std::lock_guard<std::mutex> guard(session->mu);
    session->cancel = false;

    Callback callback;
    if (listener != nullptr) {
        callback.env = env;
        callback.object = listener;
        jclass cls = env->GetObjectClass(listener);
        callback.method = env->GetMethodID(cls, "onText", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(cls);
        if (callback.method == nullptr || env->ExceptionCheck()) {
            env->ExceptionClear();
            callback.object = nullptr;
        }
    }

    std::vector<mtmd_bitmap *> bitmaps;
    const int image_count = images == nullptr ? 0 : env->GetArrayLength(images);
    for (int i = 0; i < image_count; ++i) {
        auto * bytes = static_cast<jbyteArray>(env->GetObjectArrayElement(images, i));
        if (bytes == nullptr) continue;
        const jsize len = env->GetArrayLength(bytes);
        jbyte * data = env->GetByteArrayElements(bytes, nullptr);
        if (data != nullptr) {
            mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
            mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_buf(
                session->mctx, reinterpret_cast<const unsigned char *>(data),
                static_cast<size_t>(len), false, opt);
            if (wrapper.bitmap != nullptr) {
                bitmaps.push_back(wrapper.bitmap);
            }
            env->ReleaseByteArrayElements(bytes, data, JNI_ABORT);
        }
        env->DeleteLocalRef(bytes);
    }

    const std::string prompt_text = to_std(env, prompt);
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    std::vector<const mtmd_bitmap *> bitmap_ptrs;
    bitmap_ptrs.reserve(bitmaps.size());
    for (auto * bitmap : bitmaps) bitmap_ptrs.push_back(bitmap);

    mtmd_input_text input_text;
    input_text.text = prompt_text.c_str();
    input_text.text_len = prompt_text.size();
    input_text.add_special = false;
    input_text.parse_special = true;
    int32_t rc = mtmd_tokenize(session->mctx, chunks, &input_text,
                               bitmap_ptrs.empty() ? nullptr : bitmap_ptrs.data(),
                               bitmap_ptrs.size());
    if (rc != 0) {
        LOGE("mtmd_tokenize failed: %d", rc);
        mtmd_input_chunks_free(chunks);
        for (auto * bitmap : bitmaps) mtmd_bitmap_free(bitmap);
        return bytes_to_jstring(env, "");
    }

    llama_memory_clear(llama_get_memory(session->ctx), true);
    llama_pos n_past = 0;
    rc = mtmd_helper_eval_chunks(session->mctx, session->ctx, chunks, 0, 0, 512, true, &n_past);
    mtmd_input_chunks_free(chunks);
    for (auto * bitmap : bitmaps) mtmd_bitmap_free(bitmap);
    if (rc != 0) {
        LOGE("mtmd eval failed: %d", rc);
        return bytes_to_jstring(env, "");
    }

    llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
    llama_sampler * sampler = llama_sampler_chain_init(sampler_params);
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(topK));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(topP, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(static_cast<uint32_t>(seed)));

    std::string output;
    std::string last_notified;
    for (int i = 0; i < maxTokens; ++i) {
        if (session->cancel.load()) break;
        const llama_token token = llama_sampler_sample(sampler, session->ctx, -1);
        if (llama_vocab_is_eog(session->vocab, token)) break;
        char piece[256];
        const int32_t piece_len = llama_token_to_piece(session->vocab, token, piece,
                                                       static_cast<int32_t>(sizeof(piece)), 0, false);
        if (piece_len > 0) output.append(piece, piece_len);
        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(&token), 1);
        if (llama_decode(session->ctx, batch) != 0) break;
        if ((i % 2) == 0 || output.find('\n') != std::string::npos) {
            if (output != last_notified) {
                notify(callback, output);
                last_notified = output;
            }
        }
    }
    llama_sampler_free(sampler);
    if (output != last_notified) notify(callback, output);
    LOGI("generated %zu bytes", output.size());
    return bytes_to_jstring(env, output);
}

extern "C" JNIEXPORT void JNICALL
Java_com_mobileclaw_llm_LlamaBridge_nativeCancel(JNIEnv *, jobject, jlong handle) {
    auto * session = reinterpret_cast<Session *>(handle);
    if (session != nullptr) session->cancel.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_mobileclaw_llm_LlamaBridge_nativeFree(JNIEnv *, jobject, jlong handle) {
    auto * session = reinterpret_cast<Session *>(handle);
    if (session == nullptr) return;
    std::lock_guard<std::mutex> guard(session->mu);
    free_session(session);
}
