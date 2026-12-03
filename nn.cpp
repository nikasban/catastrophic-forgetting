#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <sstream>
#include <fstream>
#include <string>
#include <iomanip>
#include <algorithm>

const int INPUT_SIZE = 784;
const int HIDDEN_SIZE = 128;
const int OUTPUT_SIZE = 10;
const int TRAIN_ITERS = 2;             
const int MAX_REPLAY_PER_CLASS = 20;   
const int REPLAY_PER_CLASS = 20;   

struct Sample {
    std::vector<double> input;
    int label;
};

struct NN {
    std::vector<std::vector<double>> w1, w2;
    std::vector<double> b1, b2;
    std::mt19937 rng;

    double lr = 0.01;
    bool use_replay = false;
    bool freeze_first_layer = false;

    std::vector<std::vector<Sample>> replay_buffer;

    NN() : rng(12345) {
        replay_buffer.resize(OUTPUT_SIZE);

        w1.assign(HIDDEN_SIZE, std::vector<double>(INPUT_SIZE));
        b1.assign(HIDDEN_SIZE, 0.0);
        w2.assign(OUTPUT_SIZE, std::vector<double>(HIDDEN_SIZE));
        b2.assign(OUTPUT_SIZE, 0.0);

        std::normal_distribution<double> d1(0.0, std::sqrt(2.0 / INPUT_SIZE));
        std::normal_distribution<double> d2(0.0, std::sqrt(1.0 / HIDDEN_SIZE));
        for (auto& r : w1) for (auto& v : r) v = d1(rng);
        for (auto& r : w2) for (auto& v : r) v = d2(rng);
    }

    static double relu(double x) { return x > 0.0 ? x : 0.0; }

    std::vector<double> forward(const std::vector<double>& in, std::vector<double>& hid) {
        hid.assign(HIDDEN_SIZE, 0.0);
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            double s = b1[i];
            for (int j = 0; j < INPUT_SIZE; ++j) s += w1[i][j] * in[j];
            hid[i] = relu(s);
        }
        std::vector<double> logits(OUTPUT_SIZE);
        for (int i = 0; i < OUTPUT_SIZE; ++i) {
            double s = b2[i];
            for (int j = 0; j < HIDDEN_SIZE; ++j) s += w2[i][j] * hid[j];
            logits[i] = s;
        }
        return logits;
    }

    static std::vector<double> softmax(const std::vector<double>& logits) {
        double mx = *std::max_element(logits.begin(), logits.end());
        std::vector<double> out(logits.size());
        double sum = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            out[i] = std::exp(logits[i] - mx);
            sum += out[i];
        }
        for (auto& v : out) v /= sum;
        return out;
    }

    void train_one(const std::vector<double>& in, int label) {
        std::vector<double> hid;
        auto logits = forward(in, hid);
        auto probs = softmax(logits);

        std::vector<double> dOut(OUTPUT_SIZE);
        for (int i = 0; i < OUTPUT_SIZE; ++i)
            dOut[i] = probs[i] - (i == label ? 1.0 : 0.0);

        std::vector<double> dHid(HIDDEN_SIZE, 0.0);
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            double s = 0.0;
            for (int k = 0; k < OUTPUT_SIZE; ++k) s += dOut[k] * w2[k][i];
            dHid[i] = s * (hid[i] > 0.0 ? 1.0 : 0.0);
        }

        for (int i = 0; i < OUTPUT_SIZE; ++i) {
            for (int j = 0; j < HIDDEN_SIZE; ++j) w2[i][j] -= lr * dOut[i] * hid[j];
            b2[i] -= lr * dOut[i];
        }

        if (!freeze_first_layer) {
            for (int i = 0; i < HIDDEN_SIZE; ++i) {
                for (int j = 0; j < INPUT_SIZE; ++j) w1[i][j] -= lr * dHid[i] * in[j];
                b1[i] -= lr * dHid[i];
            }
        }
    }

    void add_to_buffer(const std::vector<double>& in, int label) {
        if ((int)replay_buffer[label].size() < MAX_REPLAY_PER_CLASS)
            replay_buffer[label].push_back({ in, label });
    }

    void train_with_replay(const std::vector<double>& in, int label, int iters) {
        std::vector<Sample> batch;
        batch.push_back({ in, label });

        if (use_replay) {
            for (int c = 0; c < OUTPUT_SIZE; ++c) {
                if (c == label || replay_buffer[c].empty()) continue;
                std::uniform_int_distribution<int> idx_dist(0, (int)replay_buffer[c].size() - 1);
                for (int k = 0; k < REPLAY_PER_CLASS; ++k)
                    batch.push_back(replay_buffer[c][idx_dist(rng)]);
            }
        }

        std::shuffle(batch.begin(), batch.end(), rng);
        for (int e = 0; e < iters; ++e)
            for (const auto& s : batch) train_one(s.input, s.label);
    }

    void save(const std::string& fn) {
        std::ofstream f(fn); if (!f) return;
        f << "V2 " << INPUT_SIZE << " " << HIDDEN_SIZE << " " << OUTPUT_SIZE << "\n";
        f << std::setprecision(10);
        for (auto& r : w1) { for (double v : r) f << v << " "; f << "\n"; }
        for (double v : b1) f << v << " "; f << "\n";
        for (auto& r : w2) { for (double v : r) f << v << " "; f << "\n"; }
        for (double v : b2) f << v << " "; f << "\n";
    }

    bool load(const std::string& fn) {
        std::ifstream f(fn); if (!f) return false;
        std::string tag;
        if (!(f >> tag) || tag != "V2") return false;
        int a, b, c;
        if (!(f >> a >> b >> c)) return false;
        if (a != INPUT_SIZE || b != HIDDEN_SIZE || c != OUTPUT_SIZE) return false;
        for (auto& r : w1) for (double& v : r) f >> v;
        for (double& v : b1) f >> v;
        for (auto& r : w2) for (double& v : r) f >> v;
        for (double& v : b2) f >> v;
        return true;
    }
};

int main() {
    NN nn;
    if (!nn.load("weights.txt"))
        std::cout << "Новая модель (weights.txt отсутствует или несовместим)\n";
    std::cout.flush();

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd; iss >> cmd;
        if (cmd.empty()) continue;

        if (cmd == "QUIT") { nn.save("weights.txt"); break; }
        if (cmd == "SAVE") { nn.save("weights.txt"); std::cout << "OK\n"; std::cout.flush(); continue; }

        if (cmd == "SET_REPLAY") {
            int v; iss >> v; nn.use_replay = (v != 0);
            std::cout << "replay=" << (nn.use_replay ? "on" : "off") << "\n"; std::cout.flush(); continue;
        }
        if (cmd == "SET_FREEZE") {
            int v; iss >> v; nn.freeze_first_layer = (v != 0);
            std::cout << "freeze=" << (nn.freeze_first_layer ? "on" : "off") << "\n"; std::cout.flush(); continue;
        }
        if (cmd == "SET_LR") {
            double v; iss >> v; if (v > 0) nn.lr = v;
            std::cout << "lr=" << nn.lr << "\n"; std::cout.flush(); continue;
        }
        if (cmd == "CLEAR_BUFFER") {
            for (auto& b : nn.replay_buffer) b.clear();
            std::cout << "buffer cleared\n"; std::cout.flush(); continue;
        }
        if (cmd == "RESET") {
            nn = NN();
            std::cout << "model reset\n"; std::cout.flush(); continue;
        }

        if (cmd == "PREDICT" || cmd == "TRAIN") {
            int label = -1;
            if (cmd == "TRAIN") iss >> label;

            std::vector<double> input(INPUT_SIZE, 0.0);
            for (int i = 0; i < INPUT_SIZE; ++i) { double v = 0; iss >> v; input[i] = v; }

            if (cmd == "TRAIN" && label >= 0 && label < 10) {
                nn.add_to_buffer(input, label);
                nn.train_with_replay(input, label, TRAIN_ITERS);
                nn.save("weights.txt");
                std::cout << "=== Обучено с меткой " << label
                    << " (replay=" << (nn.use_replay ? "on" : "off")
                    << ", freeze=" << (nn.freeze_first_layer ? "on" : "off")
                    << ", lr=" << nn.lr << ") ===\n";
            }
        if (cmd == "RELOAD") {
                NN fresh;
                if (fresh.load("weights.txt")) {
                    fresh.lr = nn.lr;
                    fresh.use_replay = nn.use_replay;
                    fresh.freeze_first_layer = nn.freeze_first_layer;
                    nn = fresh;
                    std::cout << "RELOAD OK (buffer cleared)\n";
                }
                else {
                    std::cout << "RELOAD FAILED (weights.txt missing or incompatible)\n";
                }
                std::cout.flush();
                continue;
            }
            std::vector<double> hid;
            auto logits = nn.forward(input, hid);
            auto probs = nn.softmax(logits);

            for (int i = 0; i < OUTPUT_SIZE; ++i)
                std::cout << i << ": " << std::fixed << std::setprecision(4) << probs[i] << "\n";

            int best = 0;
            for (int i = 1; i < OUTPUT_SIZE; ++i) if (probs[i] > probs[best]) best = i;
            std::cout << "Ответ: " << best << "\n";
            std::cout << "Скрытый слой (первые 8):";
            for (int i = 0; i < std::min(8, HIDDEN_SIZE); ++i)
                std::cout << " " << std::setprecision(2) << hid[i];
            std::cout << "\n";
            std::cout.flush();
        }
    }
    return 0;
}