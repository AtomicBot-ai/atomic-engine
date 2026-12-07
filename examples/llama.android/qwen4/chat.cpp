#include "session.h"
#include <jni.h>
#include <android/log.h>
#ifdef QWEN_DOTPROD
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

extern "C" void kmp_set_blocktime(int milliseconds);
extern "C" int kmp_get_blocktime();

namespace {
// The Activity serializes load, generation and release on a single executor.
std::unique_ptr<qwen::session> current;
std::atomic<bool> stopped{false};

std::string bytes(JNIEnv * env, jbyteArray data) {
    std::string result(env->GetArrayLength(data), '\0');
    env->GetByteArrayRegion(data, 0, result.size(), reinterpret_cast<jbyte *>(result.data()));
    return result;
}
template<class F> jstring checked(JNIEnv * env, F fn) {
    try { return env->NewStringUTF(fn().c_str()); }
    catch (const std::exception & e) {
        current.reset();
        if (!env->ExceptionCheck()) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what()); }
        return nullptr;
    }
}
}
extern "C" JNIEXPORT jstring JNICALL Java_com_atomicengine_qwen4_MainActivity_load(
        JNIEnv * env, jobject, jbyteArray path, jint budget, jbyteArray mode, jint blockMs, jint threads, jint promptThreads) {
    return checked(env, [&] {
#ifdef QWEN_DOTPROD
        if (!(getauxval(AT_HWCAP) & HWCAP_ASIMDDP)) {
            throw std::runtime_error("This phone needs the baseline ARM64 APK");
        }
#endif
        static const bool initialized = [] {
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                if (level >= GGML_LOG_LEVEL_INFO) { __android_log_write(ANDROID_LOG_INFO, "QwenEngine", text); }
            }, nullptr);
            llama_backend_init();
            return true;
        }();
        (void) initialized;
        current.reset();
        // One serial session owns all graph pools in this app process.
        static const int original_block_ms = kmp_get_blocktime();
        kmp_set_blocktime(blockMs < 0 ? original_block_ms : blockMs);
        current = std::make_unique<qwen::session>(bytes(env, path).c_str(), budget, bytes(env, mode), threads, promptThreads);
        current->status += " | OMP wait " + std::to_string(kmp_get_blocktime()) + " ms";
        return current->status;
    });
}
extern "C" JNIEXPORT jstring JNICALL Java_com_atomicengine_qwen4_MainActivity_reply(
        JNIEnv * env, jobject self, jbyteArray prompt, jboolean compare, jint limit) {
    return checked(env, [&] {
        if (!current) { throw std::runtime_error("Load a model first"); }
        auto callback = env->GetMethodID(env->GetObjectClass(self), "output", "([BZLjava/lang/String;)V");
        if (!callback) { throw std::runtime_error("Output callback unavailable"); }
        return current->reply(bytes(env, prompt), stopped, [&](const std::string & data, bool logits, const char * metrics) {
            auto value = env->NewByteArray(data.size());
            if (!value) { throw std::bad_alloc(); }
            env->SetByteArrayRegion(value, 0, data.size(), reinterpret_cast<const jbyte *>(data.data()));
            auto live = env->NewStringUTF(metrics);
            if (!live) { throw std::bad_alloc(); }
            env->CallVoidMethod(self, callback, value, jboolean(logits), live);
            env->DeleteLocalRef(live);
            env->DeleteLocalRef(value);
            if (env->ExceptionCheck()) { throw std::runtime_error("Output callback failed"); }
        }, compare, limit);
    });
}
extern "C" JNIEXPORT void JNICALL Java_com_atomicengine_qwen4_MainActivity_cancel(JNIEnv *, jobject, jboolean value) {
    stopped = value;
}
extern "C" JNIEXPORT void JNICALL Java_com_atomicengine_qwen4_MainActivity_release(JNIEnv *, jobject) {
    current.reset();
}
