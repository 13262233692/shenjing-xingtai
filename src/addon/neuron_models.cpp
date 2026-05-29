#include "neuron_models.h"
#include <cmath>

LIFNeuron::LIFNeuron(float threshold, float leakFactor)
    : threshold_(threshold), leakFactor_(leakFactor) {}

float LIFNeuron::update(float input, float& membranePotential) {
    membranePotential = membranePotential * leakFactor_ + input;
    return membranePotential;
}

bool LIFNeuron::shouldSpike(float membranePotential) {
    return membranePotential >= threshold_;
}

void LIFNeuron::reset(float& membranePotential) {
    membranePotential = 0.0f;
}

IFNeuron::IFNeuron(float threshold) : threshold_(threshold) {}

float IFNeuron::update(float input, float& membranePotential) {
    membranePotential += input;
    return membranePotential;
}

bool IFNeuron::shouldSpike(float membranePotential) {
    return membranePotential >= threshold_;
}

void IFNeuron::reset(float& membranePotential) {
    membranePotential = 0.0f;
}

HHNeuron::HHNeuron(float threshold) : threshold_(threshold), n_(0.3177f), m_(0.0529f), h_(0.5961f) {}

float HHNeuron::update(float input, float& membranePotential) {
    const float dt = 0.01f;
    const float V_rest = -70.0f;
    const float C_m = 1.0f;
    
    float alpha_n = 0.01f * (10.0f - membranePotential) / (exp((10.0f - membranePotential) / 10.0f) - 1.0f);
    float beta_n = 0.125f * exp(-membranePotential / 80.0f);
    float alpha_m = 0.1f * (25.0f - membranePotential) / (exp((25.0f - membranePotential) / 10.0f) - 1.0f);
    float beta_m = 4.0f * exp(-membranePotential / 18.0f);
    float alpha_h = 0.07f * exp(-membranePotential / 20.0f);
    float beta_h = 1.0f / (exp((30.0f - membranePotential) / 10.0f) + 1.0f);
    
    n_ += dt * (alpha_n * (1.0f - n_) - beta_n * n_);
    m_ += dt * (alpha_m * (1.0f - m_) - beta_m * m_);
    h_ += dt * (alpha_h * (1.0f - h_) - beta_h * h_);
    
    const float g_Na = 120.0f;
    const float g_K = 36.0f;
    const float g_L = 0.3f;
    const float E_Na = 50.0f;
    const float E_K = -77.0f;
    const float E_L = -54.4f;
    
    float I_Na = g_Na * pow(m_, 3) * h_ * (membranePotential - E_Na);
    float I_K = g_K * pow(n_, 4) * (membranePotential - E_K);
    float I_L = g_L * (membranePotential - E_L);
    
    float dVdt = (input - I_Na - I_K - I_L) / C_m;
    membranePotential += dt * dVdt;
    
    return membranePotential;
}

bool HHNeuron::shouldSpike(float membranePotential) {
    return membranePotential >= 0.0f;
}

void HHNeuron::reset(float& membranePotential) {
    membranePotential = -70.0f;
}

std::unique_ptr<NeuronModel> createNeuronModel(const std::string& type, float threshold, float leakFactor) {
    if (type == "LIF") {
        return std::make_unique<LIFNeuron>(threshold, leakFactor);
    } else if (type == "IF") {
        return std::make_unique<IFNeuron>(threshold);
    } else if (type == "HH") {
        return std::make_unique<HHNeuron>(threshold);
    }
    return std::make_unique<LIFNeuron>(threshold, leakFactor);
}
