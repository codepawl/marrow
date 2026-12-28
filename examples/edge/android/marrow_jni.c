#include <jni.h>
#include "../predict.h"

JNIEXPORT jint JNICALL Java_com_codepawl_marrow_MarrowEdge_inputCount(JNIEnv *env, jclass type) {
    (void)env;
    (void)type;
    return (jint)marrow_input_count();
}

JNIEXPORT jint JNICALL Java_com_codepawl_marrow_MarrowEdge_outputCount(JNIEnv *env, jclass type) {
    (void)env;
    (void)type;
    return (jint)marrow_output_count();
}

JNIEXPORT jint JNICALL Java_com_codepawl_marrow_MarrowEdge_scratchCount(JNIEnv *env, jclass type) {
    (void)env;
    (void)type;
    return (jint)marrow_scratch_count();
}

static float *checked(JNIEnv *env, jobject buffer, unsigned count) {
    if (!buffer || (*env)->GetDirectBufferCapacity(env, buffer) != (jlong)count) return NULL;
    return (float *)(*env)->GetDirectBufferAddress(env, buffer);
}

JNIEXPORT jint JNICALL Java_com_codepawl_marrow_MarrowEdge_run(
    JNIEnv *env, jclass type, jobject input, jobject output, jobject scratch) {
    (void)type;
    unsigned ni = marrow_input_count();
    unsigned no = marrow_output_count();
    unsigned na = marrow_scratch_count();
    float *x = checked(env, input, ni);
    float *y = checked(env, output, no);
    float *a = checked(env, scratch, na);
    return (jint)marrow_predict(x, ni, y, no, a, na);
}
