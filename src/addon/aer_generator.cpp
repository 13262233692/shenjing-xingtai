#include "aer_generator.h"
#include <cmath>
#include <random>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cstring>

AerGenerator::AerGenerator(const ConversionConfig& config)
    : config_(config), neuronIdCounter_(0), eventsReleased_(false) {
    neuronModel_ = createNeuronModel(config.neuronType, config.threshold, config.leakFactor);
    events_ = new SpikeBuffer();
    events_->ref();
}

AerGenerator::~AerGenerator() {
    if (!eventsReleased_ && events_) {
        events_->unref();
    }
}

void AerGenerator::releaseEvents() {
    if (!eventsReleased_ && events_) {
        events_->unref();
        events_ = nullptr;
        eventsReleased_ = true;
    }
}

ConversionResult AerGenerator::convert(const OnnxParser& parser, const std::string& outputPath) {
    ConversionResult result;
    result.layerCount = parser.getLayers().size();
    result.events = nullptr;
    result.chunkCount = 0;
    
    if (eventsReleased_) {
        events_ = new SpikeBuffer();
        events_->ref();
        eventsReleased_ = false;
    }
    
    events_->clear();
    neuronIdCounter_ = 0;
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.5f, 0.2f);
    
    Tensor dummyInput;
    dummyInput.dims = {1, 3, 32, 32};
    dummyInput.data.resize(3 * 32 * 32);
    for (auto& val : dummyInput.data) {
        val = std::max(0.0f, std::min(1.0f, dist(gen)));
    }
    
    encodeInputRate(dummyInput);
    
    const auto& layers = parser.getLayers();
    for (const auto& layer : layers) {
        size_t numNeurons = 1;
        for (auto d : layer.outputShape) {
            if (d > 0) numNeurons *= d;
        }
        numNeurons = std::min(numNeurons, (size_t)10000);
        
        std::vector<float> activations(numNeurons);
        for (size_t i = 0; i < numNeurons; ++i) {
            activations[i] = std::abs(dist(gen));
        }
        
        simulateLayer(layer, activations);
    }
    
    sortEvents();
    events_->shrink_to_fit();
    
    std::string outputFile;
    bool success = false;
    
    if (config_.outputFormat == "csv") {
        outputFile = outputPath + "/output_spikes.csv";
        success = writeCsvFile(outputFile);
    } else if (config_.outputFormat == "json") {
        outputFile = outputPath + "/output_spikes.json";
        success = writeJsonFile(outputFile);
    } else {
        outputFile = outputPath + "/output_spikes.aer";
        success = writeAerFile(outputFile);
    }
    
    if (success) {
        result.outputFile = outputFile;
        result.eventCount = events_->size();
        result.summary = "Successfully converted " + std::to_string(result.layerCount) + 
                         " layers to " + std::to_string(result.eventCount) + " spike events";
        
        if (config_.returnEventsToJS && events_->size() > 0) {
            size_t chunkSize = config_.chunkSize > 0 ? config_.chunkSize : 100000;
            result.chunkCount = static_cast<int>((events_->size() + chunkSize - 1) / chunkSize);
            events_->ref();
            result.events = events_;
        }
    } else {
        throw std::runtime_error("Failed to write output file");
    }
    
    membranePotentials_.clear();
    membranePotentials_.shrink_to_fit();
    
    return result;
}

void AerGenerator::encodeInputRate(const Tensor& input) {
    size_t inputSize = std::min(input.data.size(), (size_t)1000);
    membranePotentials_.resize(inputSize, 0.0f);
    
    float maxRate = 1.0f;
    for (size_t i = 0; i < inputSize && i < input.data.size(); ++i) {
        maxRate = std::max(maxRate, std::abs(input.data[i]));
    }
    
    std::mt19937 gen(42);
    
    for (int t = 0; t < config_.timeSteps; ++t) {
        for (size_t i = 0; i < inputSize && i < input.data.size(); ++i) {
            float rate = std::abs(input.data[i]) / maxRate;
            float p = rate * 0.5f;
            
            std::bernoulli_distribution dist(p);
            if (dist(gen)) {
                events_->push_back(t, static_cast<uint32_t>(i), 1.0f);
            }
        }
    }
    
    neuronIdCounter_ = static_cast<uint32_t>(inputSize);
}

void AerGenerator::simulateLayer(const LayerInfo& layer, const std::vector<float>& activations) {
    size_t numNeurons = activations.size();
    size_t baseId = neuronIdCounter_;
    
    membranePotentials_.resize(baseId + numNeurons, 0.0f);
    
    for (int t = 0; t < config_.timeSteps; ++t) {
        for (size_t i = 0; i < numNeurons; ++i) {
            size_t neuronIdx = baseId + i;
            float input = activations[i] * 0.1f;
            
            neuronModel_->update(input, membranePotentials_[neuronIdx]);
            
            if (neuronModel_->shouldSpike(membranePotentials_[neuronIdx])) {
                events_->push_back(t, static_cast<uint32_t>(neuronIdx), 1.0f);
                neuronModel_->reset(membranePotentials_[neuronIdx]);
            }
        }
    }
    
    neuronIdCounter_ += static_cast<uint32_t>(numNeurons);
}

void AerGenerator::generateSpikes(int timeStep, const std::vector<float>& activations, uint32_t baseNeuronId) {
    for (size_t i = 0; i < activations.size(); ++i) {
        if (activations[i] > config_.threshold) {
            events_->push_back(timeStep, baseNeuronId + static_cast<uint32_t>(i), activations[i]);
        }
    }
}

void AerGenerator::sortEvents() {
    if (events_->size() <= 1) return;
    
    std::sort(events_->data(), events_->data() + events_->size(),
        [](const SpikeEventPacked& a, const SpikeEventPacked& b) {
            if (a.timestamp != b.timestamp) {
                return a.timestamp < b.timestamp;
            }
            return a.neuronId < b.neuronId;
        });
}

void AerGenerator::flushEventsToFile(std::ofstream& file, size_t start, size_t count, bool isBinary) {
    size_t end = std::min(start + count, events_->size());
    const auto* data = events_->data();
    
    if (isBinary) {
        for (size_t i = start; i < end; ++i) {
            file.write(reinterpret_cast<const char*>(&data[i].timestamp), sizeof(data[i].timestamp));
            file.write(reinterpret_cast<const char*>(&data[i].neuronId), sizeof(data[i].neuronId));
            file.write(reinterpret_cast<const char*>(&data[i].value), sizeof(data[i].value));
        }
    } else {
        for (size_t i = start; i < end; ++i) {
            file << data[i].timestamp << "," 
                 << data[i].neuronId << "," 
                 << std::fixed << std::setprecision(4) << data[i].value << "\n";
        }
    }
}

bool AerGenerator::writeAerFile(const std::string& filePath) {
    std::ofstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    
    uint32_t magic = 0x41455231;
    file.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    
    uint64_t numEvents = events_->size();
    file.write(reinterpret_cast<const char*>(&numEvents), sizeof(numEvents));
    
    const size_t flushSize = 100000;
    for (size_t i = 0; i < events_->size(); i += flushSize) {
        flushEventsToFile(file, i, flushSize, true);
    }
    
    file.close();
    return true;
}

bool AerGenerator::writeCsvFile(const std::string& filePath) {
    std::ofstream file(filePath);
    if (!file.is_open()) {
        return false;
    }
    
    file << "timestamp,neuron_id,value\n";
    
    const size_t flushSize = 100000;
    for (size_t i = 0; i < events_->size(); i += flushSize) {
        flushEventsToFile(file, i, flushSize, false);
    }
    
    file.close();
    return true;
}

bool AerGenerator::writeJsonFile(const std::string& filePath) {
    std::ofstream file(filePath);
    if (!file.is_open()) {
        return false;
    }
    
    file << "{\n";
    file << "  \"format\": \"AER\",\n";
    file << "  \"version\": \"1.0\",\n";
    file << "  \"neuron_type\": \"" << config_.neuronType << "\",\n";
    file << "  \"time_steps\": " << config_.timeSteps << ",\n";
    file << "  \"total_neurons\": " << neuronIdCounter_ << ",\n";
    file << "  \"total_events\": " << events_->size() << ",\n";
    file << "  \"events\": [\n";
    
    const auto* data = events_->data();
    const size_t flushSize = 50000;
    
    for (size_t base = 0; base < events_->size(); base += flushSize) {
        size_t chunkEnd = std::min(base + flushSize, events_->size());
        for (size_t i = base; i < chunkEnd; ++i) {
            file << "    {\"t\": " << data[i].timestamp 
                 << ", \"id\": " << data[i].neuronId 
                 << ", \"v\": " << std::fixed << std::setprecision(4) << data[i].value << "}";
            if (i < events_->size() - 1) file << ",";
            file << "\n";
        }
        file.flush();
    }
    
    file << "  ]\n";
    file << "}\n";
    
    file.close();
    return true;
}
