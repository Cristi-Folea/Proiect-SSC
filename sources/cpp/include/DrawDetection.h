#pragma once

#include "Postprocess.h"
#include "YoloClasses.h"

inline void drawDetection(cv::Mat& img, const std::vector<Detection>& detections) {
    cv::Mat overlay = img.clone();

    for (const auto& detection : detections) {
        const auto& cls = yolo::classes[detection.classId];
        if (!detection.mask.empty()) {
            overlay.setTo(cls.color, detection.mask);
        }
    }

    cv::addWeighted(overlay, 0.5, img, 0.5, 0, img);
    for (const auto& detection : detections) {
        const auto& cls = yolo::classes[detection.classId];
        cv::rectangle(img, detection.box, cls.color, 2);
        cv::Point position(detection.box.x, std::max(20, detection.box.y - 5));
        cv::putText(img, cls.name, position, cv::FONT_HERSHEY_SIMPLEX, 0.7, cls.color, 2);
    }
}
