#include "TensorEngine.h"
#include "Preprocess.h"
#include "Postprocess.h"

#include "Preprocess.cuh"
#include "Postprocess.cuh"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>

#include "YoloClasses.h"


void drawDetection(cv::Mat& img, const std::vector<Detection>&detections) {

    cv::Mat overlay = img.clone();

    for (const auto& detection : detections) {
        const auto& [name,color] = yolo::classes[detection.classId];

        if (!detection.mask.empty()) {
            overlay.setTo(color, detection.mask);
        }
    }

    cv::addWeighted(overlay,0.5,img,0.5,0,img);
    for ( auto& detection : detections) {
        const auto& [name,color] = yolo::classes[detection.classId];
        cv::rectangle(img, detection.box, color,2);
        cv::putText(img,name, cv::Point(detection.box.x, std::max(20,detection.box.y - 5)),cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);

    }


}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << "<CUDA/CPU> <engine_path> [runs]\n";
        return 1;
    }

    const std::string enginePath = argv[2];
    const std::string engineMode = argv[1];

    std::cout << "=== Loading engine: " << enginePath << " ===\n";
    TensorEngine engine(enginePath);

    //----------------Input-----------
    cv::Mat img = cv::imread("bus.jpg", cv::IMREAD_COLOR);
    LetterBox b;

    // de facut : yoloseg pentru masca
    // CUDA pre si post, pot face numai una.
    // Iar YoloSeg trebuie pus in plus pe langa yolo normal ?
    // iar la benchmark trebuie sa fac speedup pentru post si pre procesare
    // as face cu CSV pentru benchmarking
    // sa pun la punct scriptul de build si asa mai departe ca sa mearga
    // 

    if (engineMode == "CPU") {

        auto input = preprocess(img, 640, 640, b);

        std::vector<float> output;
        std::vector<float> proto;

        // Warm-up (primul apel are overhead de lazy init CUDA/TRT)
        if (!engine.inference(input, output, proto)) {
            std::cerr << "Warm-up inference FAILED\n";
            return 1;
        }

        std::cout << "\n=== Warm-up OK ===\n";

        auto detections = postprocess(output,proto,b);

        drawDetection(img,detections);

        cv::imwrite("resultCPUSeg.jpg", img);

    } else if (engineMode == "CUDA") {

        Preprocess cudaPreprocess;
        Postprocess cudaPostprocess;

        auto* input = static_cast<float *>(engine.getInputBuffer());
        cudaPreprocess.run(img,640,640,b,input,engine.getStream());

        if (!engine.inferenceDevice()) {
            return 1;
        }

        auto* output = (float*)engine.getOutputBuffer();
        auto* proto = (float*)engine.getOutputProtoBuffer();

        auto detections = cudaPostprocess.run(output,proto,b,0.6f,1024,engine.getStream());
        drawDetection(img, detections);

        cv::imwrite("resultSegCUDA.jpg", img);


    } else {
        std::cerr << "Usage: " << argv[0] << "<CUDA/CPU> <engine_path> [runs]\n";
    }

    return 0;
}