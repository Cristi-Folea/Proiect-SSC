//
// Created by crist on 11/17/2026.
//

#ifndef TENSORRT_INFERENCE_POSTPROCESS_CUH
#define TENSORRT_INFERENCE_POSTPROCESS_CUH
#include <opencv2/core/mat.hpp>

#include "Preprocess.h"
#include "Postprocess.h"
#include <vector>

struct RawDetection {
    int x1,y1,x2,y2;
    float score;
    int classId;
    int index;
};

class Postprocess {

public:
    Postprocess() {}
    ~Postprocess() { release();}

    void init(int maxDetections);
    void release();

    std::vector<Detection> run(const float *d_output, const float *d_proto, const LetterBox &info, float confTreshold, int maxDetections, cudaStream_t stream);


private:

    RawDetection *d_detections = nullptr;
    RawDetection *d_detectionsNMS = nullptr;
    bool *d_overlap = nullptr;
    int* d_count = nullptr;
    float *d_masks = nullptr;
    int maskCapacity = 0;
    int maxDetections = 0;

};

#endif //TENSORRT_INFERENCE_POSTPROCESS_CUH
