#include "TensorEngine.h"
#include "Preprocess.h"
#include "Postprocess.h"
#include "Preprocess.cuh"
#include "Postprocess.cuh"
#include "DrawDetection.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

struct BenchStats {
    std::vector<double> preprocesare;
    std::vector<double> inference;
    std::vector<double> transfers;
    std::vector<double> postprocesare;
    std::vector<double> citire;
    std::vector<double> desenare;
    std::vector<double> salvare;
    std::vector<double> total;

    double avgPre = 0;
    double avgInf = 0;
    double avgTransfer = 0;
    double avgPost = 0;
    double avgRead = 0;
    double avgDraw = 0;
    double avgSave = 0;
    double avgTotal = 0;
    double minTotal = 0;
    double maxTotal = 0;

    double average(const std::vector<double>& values) {
        double sum = 0;
        for (double value : values) {
            sum += value;
        }
        return sum / values.size();
    }

    void calculate() {
        avgPre = average(preprocesare);
        avgInf = average(inference);
        avgTransfer = average(transfers);
        avgPost = average(postprocesare);
        avgRead = average(citire);
        avgDraw = average(desenare);
        avgSave = average(salvare);
        avgTotal = average(total);

        minTotal = maxTotal = total[0];
        for (double time : total) {
            if (time < minTotal) minTotal = time;
            if (time > maxTotal) maxTotal = time;
        }
    }

    void print(const std::string& mode) const {
        std::cout << "\n=== BENCHMARK (" << mode << " - " << total.size() << " runs) ===\n";
        std::cout << "Read        (avg): " << avgRead << " ms\n";
        std::cout << "Preprocess  (avg): " << avgPre << " ms\n";
        std::cout << "Inference   (avg): " << avgInf << " ms\n";
        std::cout << "Transfers   (avg): " << avgTransfer << " ms\n";
        std::cout << "Postprocess (avg): " << avgPost << " ms\n";
        std::cout << "Draw        (avg): " << avgDraw << " ms\n";
        std::cout << "Save        (avg): " << avgSave << " ms\n";
        std::cout << "Total       (avg): " << avgTotal << " ms (" << 1000 / avgTotal << " FPS)\n";
        std::cout << "Total       (min): " << minTotal << " ms\n";
        std::cout << "Total       (max): " << maxTotal << " ms\n";
    }
};

void writeColumnNames(std::ofstream& file) {
    file << "engine,image,mode,runs,read_ms,pre_ms,inference_ms,transfer_ms,post_ms,draw_ms,save_ms,total_ms,min_ms,max_ms,fps,"
            "speedup_pre,speedup_post,speedup_total\n";
}

void writeColumnValues(std::ofstream& file, const std::string& enginePath, const std::string& imageName,
                       const std::string& mode, const BenchStats& stats,
                       double speedupPre, double speedupPost, double speedupTotal) {
    file << '"' << enginePath << "\",\"" << imageName << "\"," << mode << ',' << stats.total.size() << ','
         << stats.avgRead << ','
         << stats.avgPre << ',' << stats.avgInf << ',' << stats.avgTransfer << ',' << stats.avgPost << ','
         << stats.avgDraw << ',' << stats.avgSave << ','
         << stats.avgTotal << ',' << stats.minTotal << ',' << stats.maxTotal << ','
         << 1000 / stats.avgTotal << ',';

    if (speedupTotal > 0) {
        file << speedupPre << ',' << speedupPost << ',' << speedupTotal;
    } else {
        file << ",,";
    }
    file << '\n';
}

void benchmarkImage(TensorEngine& engine, const std::string& enginePath,
                    const std::string& engineMode,
                    const std::string& imageName, int runs, std::ofstream& file) {
    const int warmupRuns = 10;
    std::cout << "\nImage: " << imageName << " | Engine: " << enginePath << '\n';
    std::string image = std::filesystem::path(imageName).stem().string();
    std::string model = std::filesystem::path(enginePath).stem().string();
    std::string prefix = "benchmark_output/" + image + "_" + model;
    LetterBox b;
    BenchStats cpu, cuda;
    using Clock = std::chrono::steady_clock;
    cudaStream_t stream = engine.getStream();
    auto* d_input = static_cast<float*>(engine.getInputBuffer());
    auto* d_output = static_cast<float*>(engine.getOutputBuffer());
    auto* d_proto = static_cast<float*>(engine.getOutputProtoBuffer());

    if (engineMode == "CPU" || engineMode == "BOTH") {
        std::vector<float> output, proto;
        std::vector<Detection> detections;

        std::string path = prefix + "_CPU.jpg";
        // Warm-up
        for (int i = 0; i < warmupRuns; i++) {
            cv::Mat img = cv::imread(imageName, cv::IMREAD_COLOR);
            auto input = preprocess(img, 640, 640, b);
            engine.inference(input, output, proto);
            detections = postprocess(output, proto, b);
            drawDetection(img, detections);
            cv::imwrite(path, img);
        }

        // Benchmark CPU
        for (int i = 0; i < runs; i++) {
            auto start = Clock::now();
            cv::Mat img = cv::imread(imageName, cv::IMREAD_COLOR);
            auto t0 = Clock::now();
            auto input = preprocess(img, 640, 640, b);
            auto t1 = Clock::now();

            // CPU -> GPU
            cudaMemcpyAsync(d_input, input.data(), input.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
            auto t2 = Clock::now();

            engine.inferenceDevice();
            cudaStreamSynchronize(stream);
            auto t3 = Clock::now();

            // Transfer GPU -> CPU pentru detectii si prototipuri
            cudaMemcpyAsync(output.data(), d_output, output.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(proto.data(), d_proto, proto.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            auto t4 = Clock::now();

            detections = postprocess(output, proto, b);
            auto t5 = Clock::now();

            drawDetection(img, detections);
            auto drawn = Clock::now();
            if (!cv::imwrite(path, img)) {
                std::cerr << "Cannot save " << path << '\n';
                return;
            }
            auto end = Clock::now();

            cpu.citire.push_back(std::chrono::duration<double, std::milli>(t0 - start).count());
            cpu.desenare.push_back(std::chrono::duration<double, std::milli>(drawn - t5).count());
            cpu.salvare.push_back(std::chrono::duration<double, std::milli>(end - drawn).count());

            double h2d = std::chrono::duration<double, std::milli>(t2 - t1).count();
            double d2h = std::chrono::duration<double, std::milli>(t4 - t3).count();
            cpu.preprocesare.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            cpu.inference.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
            cpu.transfers.push_back(h2d + d2h);
            cpu.postprocesare.push_back(std::chrono::duration<double, std::milli>(t5 - t4).count());
            cpu.total.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }

        cpu.calculate();
        cpu.print("CPU");
        std::cout << "Output: " << path << '\n';
    }

    if (engineMode == "CUDA" || engineMode == "BOTH") {
        Preprocess cudaPreprocess;
        Postprocess cudaPostprocess;
        std::vector<Detection> detections;

        std::string path = prefix + "_CUDA.jpg";
        // Warm-up
        for (int i = 0; i < warmupRuns; i++) {
            cv::Mat img = cv::imread(imageName, cv::IMREAD_COLOR);
            cudaPreprocess.run(img, 640, 640, b, d_input, stream);
            engine.inferenceDevice();
            detections = cudaPostprocess.run(d_output, d_proto, b, 0.6f, 1024, stream);
            cudaStreamSynchronize(stream);
            drawDetection(img, detections);
            cv::imwrite(path, img);
        }

        // Benchmark CUDA
        for (int i = 0; i < runs; i++) {
            auto start = Clock::now();
            cv::Mat img = cv::imread(imageName, cv::IMREAD_COLOR);
            auto t0 = Clock::now();
            cudaPreprocess.run(img, 640, 640, b, d_input, stream);
            cudaStreamSynchronize(stream);
            auto t1 = Clock::now();

            engine.inferenceDevice();
            cudaStreamSynchronize(stream);
            auto t2 = Clock::now();

            detections = cudaPostprocess.run(d_output, d_proto, b, 0.6f, 1024, stream);
            cudaStreamSynchronize(stream);
            auto t3 = Clock::now();

            drawDetection(img, detections);
            auto drawn = Clock::now();
            if (!cv::imwrite(path, img)) {
                std::cerr << "Cannot save " << path << '\n';
                return;
            }
            auto end = Clock::now();

            cuda.citire.push_back(std::chrono::duration<double, std::milli>(t0 - start).count());
            cuda.desenare.push_back(std::chrono::duration<double, std::milli>(drawn - t3).count());
            cuda.salvare.push_back(std::chrono::duration<double, std::milli>(end - drawn).count());

            cuda.preprocesare.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            cuda.inference.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());

            cuda.transfers.push_back(0);
            cuda.postprocesare.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
            cuda.total.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }

        cuda.calculate();
        cuda.print("CUDA");
        std::cout << "Output: " << path << '\n';
    }

    double speedupPre = 0, speedupPost = 0, speedupTotal = 0;
    if (engineMode == "BOTH") {
        speedupPre = cpu.avgPre / cuda.avgPre;
        speedupPost = cpu.avgPost / cuda.avgPost;
        speedupTotal = cpu.avgTotal / cuda.avgTotal;

        std::cout << "\n=== SPEEDUP ===\n";
        std::cout << "Preprocess:  " << speedupPre << "x\n";
        std::cout << "Postprocess: " << speedupPost << "x\n";
        std::cout << "Total:       " << speedupTotal << "x\n";
    }

    if (engineMode == "CPU" || engineMode == "BOTH") {
        writeColumnValues(file, enginePath, imageName, "CPU", cpu, 0, 0, 0);
    }
    if (engineMode == "CUDA" || engineMode == "BOTH") {
        writeColumnValues(file, enginePath, imageName, "CUDA", cuda, speedupPre, speedupPost, speedupTotal);
    }
}

int main(int argc, char** argv) {

    const std::vector<std::string> images = {
        "../data/bus.jpg",
        "../data/city.jpg",
        "../data/cats.jpg"
    };

    std::filesystem::create_directory("benchmark_output");
    std::ofstream file("benchmark.csv", std::ios::app);
    file.seekp(0, std::ios::end);
    if (file.tellp() == 0) {
        writeColumnNames(file);
    }

    // Varianta veche: benchmark BOTH <engine_path> [runs]
    if (argc >= 3) {
        const std::string engineMode = argv[1];
        const std::string enginePath = argv[2];
        const int runs = (argc == 4) ? std::atoi(argv[3]) : 100;
        TensorEngine engine(enginePath);

        for (const std::string& imageName : images) {
            benchmarkImage(engine, enginePath, engineMode, imageName, runs, file);
        }
    } else {
        // Fara argumente: ambele precizii si ambele moduri pentru fiecare imagine.
        const int runs = (argc == 2) ? std::atoi(argv[1]) : 100;
        std::string folder = "../engines/";
        if (!std::ifstream(folder + "yolov8n-seg_fp32.engine")) {
            folder = "../../engines/";
        }

        const std::string path32 = folder + "yolov8n-seg_fp32.engine";
        const std::string path16 = folder + "yolov8n-seg_fp16.engine";
        TensorEngine fp32(path32);
        TensorEngine fp16(path16);

        for (const std::string& imageName : images) {
            benchmarkImage(fp32, path32, "BOTH", imageName, runs, file);
            benchmarkImage(fp16, path16, "BOTH", imageName, runs, file);
        }
    }

    file.close();
    return 0;
}
