#pragma once

#include "common.h"

class NeuronModel {
public:
    virtual ~NeuronModel() = default;
    virtual float update(float input, float& membranePotential) = 0;
    virtual bool shouldSpike(float membranePotential) = 0;
    virtual void reset(float& membranePotential) = 0;
};

class LIFNeuron : public NeuronModel {
public:
    LIFNeuron(float threshold, float leakFactor);
    float update(float input, float& membranePotential) override;
    bool shouldSpike(float membranePotential) override;
    void reset(float& membranePotential) override;

private:
    float threshold_;
    float leakFactor_;
};

class IFNeuron : public NeuronModel {
public:
    IFNeuron(float threshold);
    float update(float input, float& membranePotential) override;
    bool shouldSpike(float membranePotential) override;
    void reset(float& membranePotential) override;

private:
    float threshold_;
};

class HHNeuron : public NeuronModel {
public:
    HHNeuron(float threshold);
    float update(float input, float& membranePotential) override;
    bool shouldSpike(float membranePotential) override;
    void reset(float& membranePotential) override;

private:
    float threshold_;
    float n_, m_, h_;
};

std::unique_ptr<NeuronModel> createNeuronModel(const std::string& type, float threshold, float leakFactor);
