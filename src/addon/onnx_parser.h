#pragma once

#include "common.h"

class OnnxParser {
public:
    OnnxParser();
    ~OnnxParser();
    
    bool parse(const std::string& filePath);
    ModelInfo getModelInfo() const;
    const std::vector<LayerInfo>& getLayers() const;
    const std::map<std::string, Tensor>& getWeights() const;
    
private:
    bool parseBinary(const std::string& filePath);
    bool parseHeader(std::ifstream& file);
    bool parseNodes(std::ifstream& file);
    bool parseWeights(std::ifstream& file);
    
    ModelInfo modelInfo_;
    std::vector<LayerInfo> layers_;
    std::map<std::string, Tensor> weights_;
    bool isParsed_;
};
