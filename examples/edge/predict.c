#include "predict.h"
#include "marrow_edge.h"

unsigned marrow_input_count(void) {
    return MARROW_EDGE_INPUT;
}

unsigned marrow_output_count(void) {
    return MARROW_EDGE_OUTPUT;
}

unsigned marrow_scratch_count(void) {
    return MARROW_EDGE_SCRATCH;
}

int marrow_predict(const float *input, unsigned input_count,
                   float *output, unsigned output_count,
                   float *scratch, unsigned scratch_count) {
    return marrow_edge_predict(input, input_count, output, output_count, scratch, scratch_count);
}
