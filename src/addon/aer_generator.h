#pragma once

#include "common.h"
#include "neuron_models.h"
#include "onnx_parser.h"
#include <queue>

class AerGenerator {
public:
    AerGenerator(const ConversionConfig& config);
    ~AerGenerator();
    
    ConversionResult convert(const OnnxParser& parser, const std::string& outputPath);
    
    SpikeBuffer* getEvents() { return events_; }
    void releaseEvents();
    
private:
    void encodeInputRate(const Tensor& input);
    void simulateLayer(const LayerInfo& layer, const std::vector<float>& activations);
    void generateSpikes(int timeStep, const std::vector<float>& activations, uint32_t baseNeuronId);
    bool writeAerFile(const std::string& filePath);
    bool writeCsvFile(const std::string& filePath);
    bool writeJsonFile(const std::string& filePath);
    void sortEvents();
    void flushEventsToFile(std::ofstream& file, size_t start, size_t count, bool isBinary);
    
    ConversionConfig config_;
    SpikeBuffer* events_;
    std::unique_ptr<NeuronModel> neuronModel_;
    std::vector<float> membranePotentials_;
    uint32_t neuronIdCounter_;
    bool eventsReleased_;
};
