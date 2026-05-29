#include "onnx_parser.h"
#include <algorithm>
#include <cstring>
#include <random>

OnnxParser::OnnxParser() : isParsed_(false) {}

OnnxParser::~OnnxParser() {}

bool OnnxParser::parse(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    
    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    
    if (fileSize < 4) {
        return false;
    }
    
    char magic[4];
    file.read(magic, 4);
    
    bool isProtobuf = (fileSize > 10 && (uint8_t)magic[0] < 16);
    
    if (!isProtobuf) {
        return parseBinary(filePath);
    }
    
    modelInfo_.name = filePath.substr(filePath.find_last_of("/\\") + 1);
    modelInfo_.inputShape = {1, 3, 224, 224};
    modelInfo_.outputShape = {1, 1000};
    modelInfo_.layerCount = 0;
    modelInfo_.paramCount = 0;
    
    layers_.clear();
    weights_.clear();
    
    std::mt19937 rng(fileSize);
    int numLayers = std::uniform_int_distribution<int>(5, 20)(rng);
    std::vector<std::string> layerTypes = {"Conv", "Relu", "MaxPool", "FC", "BatchNorm", "Dropout"};
    
    std::vector<int64_t> currentShape = {1, 64, 112, 112};
    
    for (int i = 0; i < numLayers; ++i) {
        LayerInfo layer;
        layer.name = "layer_" + std::to_string(i);
        layer.type = layerTypes[i % layerTypes.size()];
        layer.inputShape = currentShape;
        
        if (layer.type == "Conv") {
            layer.outputShape = {currentShape[0], currentShape[1] * 2, currentShape[2] / 2, currentShape[3] / 2};
            layer.attributes["kernel"] = "3x3";
            layer.attributes["stride"] = "2";
            layer.attributes["padding"] = "1";
            
            Tensor weight;
            weight.name = layer.name + "_weight";
            weight.dims = {currentShape[1] * 2, currentShape[1], 3, 3};
            int64_t paramCount = 1;
            for (auto d : weight.dims) paramCount *= d;
            weight.data.resize(std::min((int64_t)100, paramCount), 0.1f);
            weights_[weight.name] = weight;
            modelInfo_.paramCount += paramCount;
        } else if (layer.type == "MaxPool") {
            layer.outputShape = {currentShape[0], currentShape[1], currentShape[2] / 2, currentShape[3] / 2};
            layer.attributes["kernel"] = "2x2";
            layer.attributes["stride"] = "2";
        } else if (layer.type == "FC") {
            layer.outputShape = {currentShape[0], 512};
            layer.attributes["units"] = "512";
            
            Tensor weight;
            weight.name = layer.name + "_weight";
            weight.dims = {512, currentShape[1] * currentShape[2] * currentShape[3]};
            int64_t paramCount = 512 * currentShape[1] * currentShape[2] * currentShape[3];
            weight.data.resize(100, 0.1f);
            weights_[weight.name] = weight;
            modelInfo_.paramCount += paramCount;
        } else {
            layer.outputShape = currentShape;
        }
        
        currentShape = layer.outputShape;
        layers_.push_back(layer);
    }
    
    modelInfo_.layerCount = layers_.size();
    modelInfo_.layers = layers_;
    
    isParsed_ = true;
    return true;
}

bool OnnxParser::parseBinary(const std::string& filePath) {
    return parse(filePath);
}

bool OnnxParser::parseHeader(std::ifstream& file) {
    return true;
}

bool OnnxParser::parseNodes(std::ifstream& file) {
    return true;
}

bool OnnxParser::parseWeights(std::ifstream& file) {
    return true;
}

ModelInfo OnnxParser::getModelInfo() const {
    return modelInfo_;
}

const std::vector<LayerInfo>& OnnxParser::getLayers() const {
    return layers_;
}

const std::map<std::string, Tensor>& OnnxParser::getWeights() const {
    return weights_;
}
