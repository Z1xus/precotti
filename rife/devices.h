#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

struct GpuKey {
    enum Kind { NONE, UUID, PCI, RANK } kind = NONE;
    uint8_t uuid[16] = {};
    uint32_t pci[4] = {};
    int rank = -1;
};

inline int hex_digit(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

inline bool parse_pci_text(const char* text, uint32_t (&pci)[4])
{
    if (!text)
        return false;
    unsigned d = 0, b = 0, dev = 0, fn = 0;
    int end = 0;
    if (std::sscanf(text, "%x:%x:%x.%x%n", &d, &b, &dev, &fn, &end) != 4 || text[end] != '\0')
        return false;
    pci[0] = d;
    pci[1] = b;
    pci[2] = dev;
    pci[3] = fn;
    return true;
}

inline GpuKey parse_gpu_key(const char* text)
{
    GpuKey key;
    if (!text || text[0] == '\0')
        return key;
    if (std::strncmp(text, "uuid:", 5) == 0) {
        const char* hex = text + 5;
        if (std::strlen(hex) != 32)
            return key;
        bool nonzero = false;
        for (int i = 0; i < 16; i++) {
            const int hi = hex_digit(hex[i * 2]);
            const int lo = hex_digit(hex[i * 2 + 1]);
            if (hi < 0 || lo < 0)
                return GpuKey {};
            key.uuid[i] = (uint8_t)((hi << 4) | lo);
            nonzero |= key.uuid[i] != 0;
        }
        if (nonzero)
            key.kind = GpuKey::UUID;
        return key;
    }
    if (std::strncmp(text, "pci:", 4) == 0) {
        if (parse_pci_text(text + 4, key.pci))
            key.kind = GpuKey::PCI;
        return key;
    }
    if (text[0] == '#') {
        int rank = -1, end = 0;
        if (std::sscanf(text + 1, "%d%n", &rank, &end) == 1 && rank >= 0 && text[1 + end] == '\0') {
            key.kind = GpuKey::RANK;
            key.rank = rank;
        }
    }
    return key;
}

template <class Engine> class Devices {
    struct Device {
        std::unique_ptr<Engine> engine;
        int limit = 0;
    };

    std::vector<Device> devices;

public:
    void add(std::unique_ptr<Engine> engine) { devices.push_back({ std::move(engine), 0 }); }

    void clear() { devices.clear(); }

    int count() const { return (int)devices.size(); }

    int capacity() const
    {
        int slots = 0;
        for (const auto& device : devices)
            slots += device.limit;
        return slots;
    }

    template <class Prepare> int prepare(Prepare init)
    {
        for (auto& device : devices) {
            device.limit = init(*device.engine);
            if (!device.limit)
                return 1;
        }
        return devices.empty() ? 1 : 0;
    }

    template <class Run> int process(int pair, Run run)
    {
        if (devices.empty())
            return 1;
        if (devices.size() == 1)
            return run(*devices.front().engine);
        const size_t index = (size_t)(pair >= 0 ? pair : 0) % devices.size();
        return run(*devices[index].engine);
    }
};

}
