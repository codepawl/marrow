#ifndef MARROW_EDGE_PREDICT_H
#define MARROW_EDGE_PREDICT_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define MARROW_EDGE_API __declspec(dllexport)
#else
#define MARROW_EDGE_API __attribute__((visibility("default")))
#endif

MARROW_EDGE_API unsigned marrow_input_count(void);
MARROW_EDGE_API unsigned marrow_output_count(void);
MARROW_EDGE_API unsigned marrow_scratch_count(void);
MARROW_EDGE_API int marrow_predict(const float *input, unsigned input_count,
                                   float *output, unsigned output_count,
                                   float *scratch, unsigned scratch_count);

#ifdef __cplusplus
}
#endif
#endif
